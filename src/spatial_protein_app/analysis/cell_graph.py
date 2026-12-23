"""Sample-isolated 2D spatial graphs, incrementally adapted from our graph PoC.

No existing nearest/radius/Region analysis imports this backend yet (M2 only).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from threading import Event
from typing import Any

import numpy as np
import pandas as pd
import scipy
import shapely
from scipy.sparse import csr_matrix
from scipy.spatial import Delaunay, QhullError, cKDTree
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry

from spatial_protein_app.models.cell_graph_results import (
    CellGraphConfig,
    CellGraphResult,
    GraphCancelled,
    GraphSafetyLimit,
)
from spatial_protein_app.models.dataset import SpatialDataset

ALGORITHM_VERSION = "spatial-cell-graph-2d-v1"
Progress = Callable[[int, str], None]
CancelCheck = Callable[[], bool]


def check_cancel(cancel_event: Event | None, cancel_check: CancelCheck | None) -> None:
    if (cancel_event is not None and cancel_event.is_set()) or (cancel_check is not None and cancel_check()):
        raise GraphCancelled("Cancelled; no partial graph/hop result is valid.")


def require_positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


def _hash_frame(frame: pd.DataFrame) -> bytes:
    return pd.util.hash_pandas_object(frame, index=False).to_numpy(dtype="<u8").tobytes()


def graph_fingerprint(nodes: pd.DataFrame, edges: pd.DataFrame, adjacency: csr_matrix, parameters: dict[str, Any]) -> str:
    """Content key, including actual topology; detects mutated shared snapshots."""
    digest = hashlib.sha256(json.dumps(parameters, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8"))
    for payload in (_hash_frame(nodes), _hash_frame(edges), adjacency.indptr.tobytes(), adjacency.indices.tobytes(),
                    adjacency.data.tobytes()):
        digest.update(payload)
    return digest.hexdigest()


def _validate_config(config: CellGraphConfig) -> None:
    if config.dimensions != "2d":
        raise ValueError("M2 supports explicit 2D XY Delaunay/KNN-union only, not 3D.")
    if config.method not in {"delaunay", "knn"}:
        raise ValueError("Method must be delaunay or knn (union undirected).")
    require_positive_integer(config.k, "k")
    if config.k > 64:
        raise ValueError("k must be in 1..64.")
    if not np.isfinite(config.min_length) or config.min_length < 0:
        raise ValueError("min_length must be finite and nonnegative.")
    if config.max_length is not None and (not np.isfinite(config.max_length) or config.max_length < config.min_length):
        raise ValueError("max_length must be finite and >= min_length (inclusive bounds).")
    if config.duplicate_policy not in {"reject", "isolate", "allow_knn"}:
        raise ValueError("Unknown duplicate-coordinate policy.")
    if config.method == "delaunay" and config.duplicate_policy == "allow_knn":
        raise ValueError("allow_knn is only valid for KNN; Delaunay cannot silently accept duplicate XY.")
    for name in ("max_nodes", "max_edges", "max_candidate_entries"):
        require_positive_integer(getattr(config, name), name)
    for values, name in ((config.sample_ids, "sample_ids"), (config.participating_types, "participating_types")):
        if values is not None and (not isinstance(values, tuple) or not values or
                                   any(not isinstance(v, str) or not v for v in values) or len(set(values)) != len(values)):
            raise ValueError(f"{name} must be None or a nonempty tuple of unique strings.")


def _dataset_nodes(dataset: SpatialDataset, config: CellGraphConfig) -> tuple[pd.DataFrame, dict[str, str]]:
    mapping = dict(dataset.field_mapping)
    for role in ("x", "y", "sample_id", "cell_id"):
        if role not in mapping and role in dataset.frame:
            mapping[role] = role
    for role in ("x", "y"):
        if mapping.get(role) not in dataset.frame:
            raise ValueError("Mapped X and Y columns are required.")
    for role in ("sample_id", "cell_id"):
        if role in mapping and mapping[role] not in dataset.frame:
            raise ValueError(f"Mapped {role} column is missing.")
    if config.cell_type_column not in dataset.frame:
        raise ValueError(f"CellType column is missing: {config.cell_type_column}")
    n = len(dataset.frame)
    # Copy only graph columns, preserving original positional identity, not the
    # external DataFrame index and not a regenerated post-ROI row number.
    frame = pd.DataFrame({"row_key": np.arange(n, dtype=np.int64),
                          "x": pd.to_numeric(dataset.frame[mapping["x"]], errors="coerce").to_numpy(dtype=float),
                          "y": pd.to_numeric(dataset.frame[mapping["y"]], errors="coerce").to_numpy(dtype=float),
                          "cell_type": dataset.frame[config.cell_type_column].to_numpy(copy=True)})
    for role in ("sample_id", "cell_id"):
        frame[role] = (dataset.frame[mapping[role]].to_numpy(copy=True) if role in mapping else
                       np.full(n, "sample_001", dtype=object) if role == "sample_id" else frame.row_key.to_numpy(copy=True))
    if frame[["sample_id", "cell_id"]].isna().any().any():
        raise ValueError("Missing Sample/CellID; resolve before shared graph construction.")
    # Match established string Sample/CellType vocabulary; reject ambiguous IDs
    # instead of joining numeric 1 and textual '1' as if they were distinct.
    sample_identity = frame.sample_id.map(lambda value: (type(value).__name__, str(value)))
    if sample_identity.groupby(frame.sample_id.astype(str)).nunique().gt(1).any():
        raise ValueError("Ambiguous Sample IDs stringify to the same label; normalize them explicitly before graph construction.")
    frame["sample_id"] = frame.sample_id.astype(str)
    frame["cell_type"] = frame.cell_type.astype(str).where(frame.cell_type.notna())
    if frame.assign(_id=frame.cell_id.astype(str)).duplicated(["sample_id", "_id"]).any():
        raise ValueError("CellID must be unique within Sample; row identity is never guessed by a duplicate ID.")
    return frame, mapping


def _covered_edges(roi: BaseGeometry, endpoints: np.ndarray) -> np.ndarray:
    # One Polygon must cover the full segment. This also prevents linking two
    # MultiPolygon islands which only happen to touch at one boundary point.
    parts = list(roi.geoms) if isinstance(roi, MultiPolygon) else [roi]
    lines = shapely.linestrings(endpoints)
    mask = np.zeros(len(endpoints), dtype=bool)
    for part in parts:
        mask |= shapely.covers(part, lines)
    return mask


def build_cell_graph(
    dataset: SpatialDataset, config: CellGraphConfig, *, cancel_event: Event | None = None,
    cancel_check: CancelCheck | None = None, progress: Progress | None = None,
) -> CellGraphResult:
    """ROI-center rebuild -> inclusive length filter -> full covered segments.

    No automatic Tissue selection, no induced-subgraph substitution, no jitter,
    no mutual/directed graph mode, no all-pairs dense matrix, no global cache.
    """
    check_cancel(cancel_event, cancel_check)
    _validate_config(config)
    if len(dataset.frame) > config.max_nodes:
        raise GraphSafetyLimit("Input node budget exceeded before graph allocation.")
    frame, mapping = _dataset_nodes(dataset, config)
    source_hash = hashlib.sha256(_hash_frame(frame) + str(dataset.coordinate_unit).encode("utf-8")).hexdigest()
    warnings: list[str] = []
    samples = frame.sample_id.unique().tolist()
    excluded_missing_type = int(frame.cell_type.isna().sum())
    if excluded_missing_type:
        warnings.append(f"Excluded {excluded_missing_type} unclassified cells (missing CellType); original row identities retained.")
        frame = frame.loc[frame.cell_type.notna()].copy()
    if config.sample_ids is not None:
        if not set(config.sample_ids) <= set(samples):
            raise ValueError("Requested Sample is absent from the dataset.")
        samples = list(config.sample_ids)
        frame = frame.loc[frame.sample_id.isin(samples)].copy()
    if config.participating_types is not None:
        if not set(config.participating_types) <= set(frame.cell_type):
            raise ValueError("Requested participating CellType is absent from selected samples.")
        frame = frame.loc[frame.cell_type.isin(config.participating_types)].copy()
    if not np.isfinite(frame[["x", "y"]].to_numpy()).all():
        raise ValueError("Selected graph coordinates must all be finite; no silent dropping or imputation.")
    rois = dict(config.roi_by_sample) if config.roi_by_sample is not None else None
    if rois is not None:
        if set(rois) != set(samples):
            raise ValueError("Explicit ROI mapping must match all selected Sample IDs; no fallback ROI is guessed.")
        for sample, roi in rois.items():
            check_cancel(cancel_event, cancel_check)
            if not isinstance(roi, Polygon | MultiPolygon) or roi.is_empty or not roi.is_valid or not 0 < roi.area < np.inf:
                raise ValueError(f"Sample {sample}: ROI must be a valid nonempty positive-area Polygon/MultiPolygon.")
        keep = np.zeros(len(frame), dtype=bool)
        for sample_key, positions in frame.groupby("sample_id", sort=False).indices.items():
            for start in range(0, len(positions), 8192):
                check_cancel(cancel_event, cancel_check)
                pos = positions[start:start + 8192]
                keep[pos] = shapely.covers(rois[str(sample_key)], shapely.points(frame.iloc[pos][["x", "y"]].to_numpy()))
        frame = frame.loc[keep].copy()
    frame.reset_index(drop=True, inplace=True)
    frame.insert(0, "node_id", np.arange(len(frame), dtype=np.int64))
    points = frame[["x", "y"]].to_numpy(dtype=float)
    all_edges: list[np.ndarray] = []
    candidate_count, removed_length, removed_roi, retained_edges = 0, 0, 0, 0
    effective_k: dict[str, int] = {}
    groups = frame.groupby("sample_id", sort=False).indices
    for number, sample in enumerate(samples):
        check_cancel(cancel_event, cancel_check)
        if progress:
            progress(int(5 + 85 * number / max(1, len(samples))), f"Building {config.method} graph: {sample}")
        positions = np.asarray(groups.get(sample, []), dtype=np.int64)
        local = points[positions]
        duplicate = pd.DataFrame(local).duplicated(keep=False).to_numpy()
        if duplicate.any():
            if config.duplicate_policy == "reject":
                raise ValueError(f"Sample {sample}: {duplicate.sum()} cells share XY; duplicate policy rejects them.")
            if config.duplicate_policy == "isolate":
                warnings.append(f"{sample}: {duplicate.sum()} duplicate-XY cells retained as isolated vertices. "
                                f"重复坐标的 {duplicate.sum()} 个细胞保留为孤立节点；未抖动、未合并、未改原坐标。")
                positions, local = positions[~duplicate], local[~duplicate]
        n = len(local)
        if n < 2 or (config.method == "delaunay" and (n < 3 or np.linalg.matrix_rank(local - local[0]) < 2)):
            warnings.append(f"{sample}: insufficient/non-2D points; retained vertices isolated, no fallback algorithm.")
            continue
        if config.method == "delaunay":
            # Planar triangles yield <=6*n raw candidate entries. Guard before Qhull.
            if candidate_count + 6 * n > config.max_candidate_entries:
                raise GraphSafetyLimit("Delaunay candidate budget exceeded before triangulation.")
            try:
                tri = Delaunay(local)
            except QhullError as error:
                raise ValueError(f"Sample {sample}: Delaunay failed; no jitter or KNN fallback applied.") from error
            check_cancel(cancel_event, cancel_check)
            if len(np.unique(tri.simplices)) != n:
                raise ValueError(f"Sample {sample}: Qhull omitted input vertices; refusing an incomplete graph.")
            triangles = tri.simplices
            candidates = np.vstack((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [0, 2]]))
        else:
            k = min(config.k, n - 1)
            effective_k[sample] = k
            if k != config.k:
                warnings.append(f"{sample}: KNN k={config.k} limited to n-1={k} before length/ROI edge filters.")
            if candidate_count + n * k > config.max_candidate_entries:
                raise GraphSafetyLimit("KNN candidate budget exceeded before allocation.")
            tree = cKDTree(local)
            chunks = []
            for start in range(0, n, 8192):
                check_cancel(cancel_event, cancel_check)
                rows = np.arange(start, min(start + 8192, n))
                distances, neighbors = tree.query(local[rows], k=k + 1, workers=1)
                if not np.isfinite(distances).all() or (neighbors >= n).any():
                    raise ValueError("KNN distances exceed numeric range; no invalid/sentinel endpoint is retained.")
                valid = neighbors != rows[:, None]
                valid &= np.cumsum(valid, axis=1) <= k
                chunks.append(np.column_stack((np.broadcast_to(rows[:, None], neighbors.shape)[valid], neighbors[valid])))
            candidates = np.vstack(chunks)
        candidate_count += len(candidates)
        candidates = np.unique(np.sort(candidates, axis=1), axis=0)
        delta = local[candidates[:, 0]] - local[candidates[:, 1]]
        lengths = np.hypot(delta[:, 0], delta[:, 1])
        if not np.isfinite(lengths).all():
            raise ValueError("Euclidean edge lengths exceed numeric range; no invalid lengths retained.")
        keep = lengths >= config.min_length
        if config.max_length is not None:
            keep &= lengths <= config.max_length
        removed_length += int((~keep).sum())
        edges = positions[candidates[keep]]
        if rois is not None:
            masks = []
            for start in range(0, len(edges), 8192):
                check_cancel(cancel_event, cancel_check)
                masks.append(_covered_edges(rois[sample], points[edges[start:start + 8192]]))
            covered = np.concatenate(masks) if masks else np.zeros(0, dtype=bool)
            removed_roi += int((~covered).sum())
            edges = edges[covered]
        retained_edges += len(edges)
        if retained_edges > config.max_edges:
            raise GraphSafetyLimit("Retained graph edge budget exceeded; no partial result is valid.")
        all_edges.append(edges)
    check_cancel(cancel_event, cancel_check)
    pairs = np.unique(np.sort(np.vstack(all_edges), axis=1), axis=0) if all_edges else np.empty((0, 2), dtype=np.int64)
    arcs = np.vstack((pairs, pairs[:, ::-1]))
    adjacency = csr_matrix((np.ones(len(arcs), dtype=bool), (arcs[:, 0], arcs[:, 1])), shape=(len(frame), len(frame)))
    adjacency.sort_indices()
    frame["degree"] = np.diff(adjacency.indptr).astype(np.int64)
    delta = points[pairs[:, 0]] - points[pairs[:, 1]]
    edges_table = pd.DataFrame({"source": pairs[:, 0], "target": pairs[:, 1],
        "source_row_key": frame.row_key.to_numpy()[pairs[:, 0]], "target_row_key": frame.row_key.to_numpy()[pairs[:, 1]],
        "sample_id": frame.sample_id.to_numpy()[pairs[:, 0]], "length": np.hypot(delta[:, 0], delta[:, 1])})
    isolated = int(frame.degree.eq(0).sum())
    if isolated or frame.empty:
        warnings.append(f"Graph has {isolated} isolated vertices / {len(frame)} retained nodes; "
                        "empty hop layers are undefined proportions.")
    if str(dataset.coordinate_unit).casefold() in {"", "unknown", "pixel", "pixels", "px"}:
        warnings.append("Coordinates are uncalibrated/unknown or pixels; lengths are NOT silently labelled micrometres.")
    parameters: dict[str, Any] = {
        "algorithm_version": ALGORITHM_VERSION, "method": config.method, "knn_mode": "union", "dimensions": "2d",
        "k": config.k, "effective_k_by_sample": effective_k, "min_length": config.min_length, "max_length": config.max_length,
        "cell_type_column": config.cell_type_column, "sample_ids": list(config.sample_ids) if config.sample_ids is not None else None,
        "participating_types": list(config.participating_types) if config.participating_types is not None else None,
        "duplicate_policy": config.duplicate_policy, "coordinate_unit": str(dataset.coordinate_unit), "coordinate_columns": mapping,
        "source_fingerprint": source_hash, "roi_wkb": {s: g.wkb_hex for s, g in sorted((rois or {}).items())},
        "roi_policy": "explicit ROI centers covers then rebuild; entire edge covered by one Polygon; no induced subgraph",
        "self_edges": False, "length_bounds": "inclusive; after nearest-k choice, no neighbor replacement",
        "tie_policy": "fixed input order, SciPy cKDTree workers=1; tied subsets/cocircular triangulations may differ across versions",
        "input_nodes": len(dataset.frame), "retained_nodes": len(frame), "edges": len(pairs), "isolated_nodes": isolated,
        "excluded_missing_type": excluded_missing_type,
        "candidate_entries": candidate_count, "removed_length_edges": removed_length, "removed_roi_edges": removed_roi,
        "max_nodes": config.max_nodes, "max_edges": config.max_edges, "max_candidate_entries": config.max_candidate_entries,
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "shapely": shapely.__version__},
    }
    fingerprint = graph_fingerprint(frame, edges_table, adjacency, parameters)
    for array in (adjacency.data, adjacency.indices, adjacency.indptr):
        array.setflags(write=False)
    if progress:
        progress(100, "Shared spatial cell graph complete")
    check_cancel(cancel_event, cancel_check)
    return CellGraphResult(frame, edges_table, adjacency, source_hash, fingerprint, parameters, warnings)
