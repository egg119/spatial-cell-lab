"""Reproducible, GUI-independent CytoMAP-aligned K-means analysis."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from threading import Event
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score

from spatial_protein_app.analysis.common import SpatialInput, filter_frame, source_frame
from spatial_protein_app.models.dataset import SpatialDataset

_SKLEARN_KMEANS_ALGORITHM = "lloyd"
_NORMALIZATIONS = {"raw", "max", "mean", "binary", "standardize", "subtract_mean"}
_NORMALIZATION_SCOPES = {"sample", "dataset"}


@dataclass(frozen=True, slots=True)
class KMeansConfig:
    """Explicit marker, optional spatial, normalization, and reproducibility settings."""

    feature_columns: list[str]
    n_clusters: int = 6
    coordinate_columns: tuple[str, ...] = ("x", "y")
    coordinate_weight: float = 0.0
    expression_weight: float = 1.0
    normalization: str = "standardize"
    normalization_scope: str = "sample"
    normalization_sample_column: str | None = None
    random_state: int = 42
    n_init: int = 1
    max_iter: int = 100
    tol: float = 1e-4
    auto_select_k: bool = False


@dataclass(slots=True)
class PreparedKMeansFeatures:
    """Clean feature rows, weighted model matrix, and preprocessing metadata."""

    analysis_index: pd.Index[Any]
    valid_index: pd.Index[Any]
    raw_features: pd.DataFrame
    matrix: np.ndarray
    feature_weights: np.ndarray
    feature_means: np.ndarray
    feature_scales: np.ndarray
    dropped_rows: int
    parameters: dict[str, object]


@dataclass(slots=True)
class ClusterSummary:
    """Counts plus original-scale feature summaries and cluster-expression matrix."""

    summary: pd.DataFrame
    feature_matrix: pd.DataFrame
    centers: pd.DataFrame


@dataclass(slots=True)
class KMeansResult:
    """K-means labels, non-destructive result column, model, and metadata."""

    result_column: str
    labeled_frame: pd.DataFrame
    labels: pd.Series
    model: KMeans
    prepared: PreparedKMeansFeatures
    summary: ClusterSummary
    parameters: dict[str, object]


def prepare_kmeans_features(
    data: SpatialInput,
    config: KMeansConfig,
    *,
    sample_ids: list[str] | None = None,
    cell_types: list[str] | None = None,
    roi_ids: list[str] | None = None,
) -> PreparedKMeansFeatures:
    """Build a CytoMAP-style normalized and weighted marker/spatial matrix."""

    _validate_config(config)
    frame = filter_frame(data, sample_ids=sample_ids, cell_types=cell_types, roi_ids=roi_ids)
    resolved_coordinates = _resolved_coordinate_columns(data, frame, config.coordinate_columns)
    marker_columns = _marker_feature_columns(config.feature_columns, resolved_coordinates)
    spatial_columns = resolved_coordinates if config.coordinate_weight > 0 else []
    actual_columns = [*marker_columns, *spatial_columns]
    absent = [column for column in actual_columns if column not in frame.columns]
    if absent:
        raise ValueError(f"Selected feature column(s) do not exist: {', '.join(absent)}")

    raw = frame.loc[:, actual_columns].apply(pd.to_numeric, errors="coerce")
    finite = np.isfinite(raw.to_numpy(dtype=np.float64)).all(axis=1)
    valid = raw.loc[finite].copy()
    if config.auto_select_k and len(valid) < 3:
        raise ValueError("Automatic Davies-Bouldin selection requires at least 3 complete rows.")
    if not config.auto_select_k and len(valid) < config.n_clusters:
        raise ValueError(f"K={config.n_clusters} requires at least {config.n_clusters} complete rows; only {len(valid)} are available.")

    sample_column = _resolve_normalization_sample_column(data, frame, config.normalization_sample_column)
    group_keys, effective_scope = _normalization_groups(frame, finite, config.normalization_scope, sample_column)
    normalized, normalization_details = _normalize_by_group(
        valid.to_numpy(dtype=np.float64), group_keys, config.normalization, actual_columns
    )
    weights = np.array(
        [config.expression_weight] * len(marker_columns) + [config.coordinate_weight] * len(spatial_columns),
        dtype=np.float64,
    )
    matrix = normalized * weights
    raw_values = valid.to_numpy(dtype=np.float64)
    feature_means = raw_values.mean(axis=0)
    feature_scales = raw_values.std(axis=0, ddof=1) if len(valid) > 1 else np.ones(len(actual_columns))
    feature_scales = np.where(np.isfinite(feature_scales) & (feature_scales != 0), feature_scales, 1.0)
    parameters: dict[str, object] = {
        **asdict(config),
        "coordinate_columns": spatial_columns,
        "available_coordinate_columns": resolved_coordinates,
        "feature_columns": actual_columns,
        "marker_feature_columns": marker_columns,
        "sample_ids": sample_ids or [],
        "cell_types": cell_types or [],
        "roi_ids": roi_ids or [],
        "input_rows": len(frame),
        "valid_rows": len(valid),
        "dropped_rows": int((~finite).sum()),
        "normalization_scope_effective": effective_scope,
        "normalization_sample_column": sample_column,
        "normalization_parameters": normalization_details,
        "weight_application_order": "normalize_then_weight",
        "sklearn_algorithm": _SKLEARN_KMEANS_ALGORITHM,
        "sklearn_init": "k-means++",
        "cell_id_column": _mapped_role_column(data, frame, "cell_id"),
        "export_spatial_columns": [
            column
            for role in ("x", "y", "z")
            if (column := _mapped_role_column(data, frame, role)) is not None
        ],
    }
    return PreparedKMeansFeatures(
        frame.index, valid.index, valid, matrix, weights, feature_means, feature_scales, int((~finite).sum()), parameters
    )


def run_kmeans(
    data: SpatialInput,
    config: KMeansConfig,
    *,
    sample_ids: list[str] | None = None,
    cell_types: list[str] | None = None,
    roi_ids: list[str] | None = None,
    result_column: str | None = None,
    cancel_event: Event | None = None,
    progress: Callable[[int, str], None] | None = None,
) -> KMeansResult:
    """Use manual or DB-selected K with CytoMAP labels 1..K and reserved label 0."""

    prepared = prepare_kmeans_features(data, config, sample_ids=sample_ids, cell_types=cell_types, roi_ids=roi_ids)
    evaluation: list[dict[str, object]] = []
    selected_k = config.n_clusters
    if config.auto_select_k:
        evaluation, selected_k = _select_davies_bouldin_k(prepared.matrix, config, cancel_event, progress)
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("K-means cancelled.")
    model = _new_kmeans(replace(config, n_clusters=selected_k))
    raw_labels = model.fit_predict(prepared.matrix)
    labels_array, center_order = _reorder_clusters_cytomap_style(model, raw_labels, prepared.raw_features)
    labels = pd.Series(labels_array, index=prepared.valid_index, name="cluster")
    original_frame, _ = source_frame(data)
    column = _unique_result_column(original_frame, result_column or _default_result_column(selected_k))
    labeled = original_frame.copy()
    labeled[column] = pd.Series(pd.NA, index=labeled.index, dtype="Int64")
    labeled.loc[prepared.analysis_index, column] = 0
    labeled.loc[prepared.valid_index, column] = labels_array
    cluster_summary = summarize_clusters(prepared, labels, model)
    parameters = dict(prepared.parameters)
    parameters.update(
        {
            "algorithm": "kmeans",
            "result_column": column,
            "inertia": float(model.inertia_),
            "n_clusters": selected_k,
            "cluster_count": selected_k,
            "k_selection_mode": "davies_bouldin_automatic" if config.auto_select_k else "manual",
            "cluster_center_order_old_labels": center_order.tolist(),
            "cluster_reorder_rule": "CytoMAP-style first occurrence after ascending raw selected-feature sum",
            "cluster_numbering": "cytomap_one_based_1_to_k_zero_reserved_unassigned",
            "model_centers_preprocessed_weighted_display_order": np.asarray(model.cluster_centers_)[center_order].tolist(),
            "sklearn_model_labels_remain_zero_based": True,
            "random_state": config.random_state,
            "created_at_utc": datetime.now(UTC).isoformat(),
        }
    )
    if config.auto_select_k:
        parameters.update({
            "candidate_k_range": [1, 24],
            "effective_candidate_k_range": [1, min(24, len(prepared.matrix) - 1)],
            "davies_bouldin_evaluation": evaluation,
            "candidate_random_state_policy": "same configured seed independently for every fit and final fit",
        })
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("K-means cancelled.")
    if isinstance(data, SpatialDataset):
        data.frame = labeled
    return KMeansResult(column, labeled, labels, model, prepared, cluster_summary, parameters)


def _select_davies_bouldin_k(
    matrix: np.ndarray,
    config: KMeansConfig,
    cancel_event: Event | None,
    progress: Callable[[int, str], None] | None,
) -> tuple[list[dict[str, object]], int]:
    """Score the unchanged prepared matrix; retain K=1 as undefined metadata."""

    max_k = min(24, len(matrix) - 1)
    rows: list[dict[str, object]] = [{"k": 1, "score": None, "status": "single_cluster_not_defined"}]
    best_k: int | None = None
    best_score = np.inf
    for k in range(2, max_k + 1):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("K-means automatic selection cancelled.")
        model = _new_kmeans(replace(config, n_clusters=k))
        labels = model.fit_predict(matrix)
        populated = len(np.unique(labels))
        score = float(davies_bouldin_score(matrix, labels)) if 1 < populated < len(matrix) else np.nan
        rows.append({
            "k": k, "score": score if np.isfinite(score) else None,
            "status": "ok" if np.isfinite(score) else "criterion_not_defined",
            "populated_clusters": populated,
        })
        if np.isfinite(score) and score < best_score:
            best_k, best_score = k, score
        if progress is not None:
            progress(10 + int(60 * (k - 1) / (max_k - 1)), f"Davies–Bouldin: K={k}/{max_k}")
    if best_k is None:
        raise ValueError("No valid Davies-Bouldin score is available; check whether the selected features are constant.")
    return rows, best_k


def summarize_clusters(
    prepared: PreparedKMeansFeatures,
    labels: pd.Series,
    model: KMeans,
) -> ClusterSummary:
    """Calculate counts and empirical original-scale cluster summaries."""

    labeled = prepared.raw_features.copy()
    labeled["cluster"] = labels.astype(int)
    counts = labeled.groupby("cluster", observed=True).size().rename("count")
    summary = counts.to_frame()
    summary["percentage"] = summary["count"] / len(labeled) * 100.0
    feature_columns = prepared.raw_features.columns.tolist()
    for statistic in ("mean", "median", "std"):
        table = labeled.groupby("cluster", observed=True)[feature_columns].agg(statistic)
        table.columns = [f"{column}__{statistic}" for column in table.columns]
        summary = summary.join(table)
    summary = summary.reset_index()
    feature_matrix = labeled.groupby("cluster", observed=True)[feature_columns].mean().sort_index()
    centers = feature_matrix.rename(columns={column: f"{column}__raw_mean" for column in feature_columns}).reset_index()
    _ = model
    return ClusterSummary(summary, feature_matrix, centers)


def _normalize_by_group(
    values: np.ndarray,
    groups: np.ndarray,
    method: str,
    columns: list[str],
) -> tuple[np.ndarray, dict[str, object]]:
    """Apply CytoMAP-style column normalization independently to each group."""

    output = np.empty_like(values, dtype=np.float64)
    details: dict[str, object] = {}
    for group in pd.unique(groups):
        positions = np.flatnonzero(groups == group)
        block = values[positions]
        means = block.mean(axis=0)
        scales = np.ones(block.shape[1], dtype=np.float64)
        if method == "raw":
            transformed = block.copy()
        elif method == "subtract_mean":
            transformed = block - means
        elif method == "standardize":
            if len(block) == 1:
                transformed = np.zeros_like(block)
            else:
                scales = block.std(axis=0, ddof=1)
                scales = np.where(np.isfinite(scales) & (scales != 0), scales, 1.0)
                transformed = (block - means) / scales
        elif method == "max":
            scales = block.max(axis=0)
            scales = np.where(scales != 0, scales, 1.0)
            transformed = block / scales
        elif method == "mean":
            scales = means.copy()
            scales = np.where(scales != 0, scales, 1.0)
            transformed = block / scales
        else:
            transformed = (block > 1).astype(np.float64)
        output[positions] = transformed
        details[str(group)] = {
            "rows": int(len(block)),
            "means": dict(zip(columns, means.tolist(), strict=True)),
            "scales": dict(zip(columns, scales.tolist(), strict=True)),
        }
    return output, details


def _normalization_groups(
    frame: pd.DataFrame,
    finite: np.ndarray,
    requested_scope: str,
    sample_column: str | None,
) -> tuple[np.ndarray, str]:
    """Return normalization group labels aligned to complete feature rows."""

    if requested_scope == "sample" and sample_column and sample_column in frame.columns:
        values = frame.loc[finite, sample_column].astype("string").fillna("<missing sample>").to_numpy(dtype=str)
        return values, "sample"
    return np.repeat("<selected dataset>", int(finite.sum())), "dataset"


def _resolve_normalization_sample_column(
    data: SpatialInput,
    frame: pd.DataFrame,
    requested: str | None,
) -> str | None:
    if requested and requested in frame.columns:
        return requested
    if isinstance(data, SpatialDataset):
        mapped = data.field_mapping.get("sample_id")
        if mapped in frame.columns:
            return mapped
    return None


def _mapped_role_column(data: SpatialInput, frame: pd.DataFrame, role: str) -> str | None:
    """Return an available standardized-role column for reproducible exports."""

    if isinstance(data, SpatialDataset):
        mapped = data.field_mapping.get(role)
        return mapped if mapped in frame.columns else None
    return role if role in frame.columns else None


def _marker_feature_columns(feature_columns: list[str], coordinate_columns: list[str]) -> list[str]:
    """Return selected markers, excluding spatial role columns."""

    coordinate_set = set(coordinate_columns)
    return [column for column in feature_columns if column not in coordinate_set]


def _resolved_coordinate_columns(
    data: SpatialInput,
    frame: pd.DataFrame,
    requested: tuple[str, ...],
) -> list[str]:
    """Resolve selected x/y/z role names through a SpatialDataset mapping."""

    resolved: list[str] = []
    roles = ("x", "y", "z")
    for position, column in enumerate(requested):
        candidate = column
        if candidate not in frame.columns and isinstance(data, SpatialDataset) and position < len(roles):
            candidate = data.field_mapping.get(roles[position], candidate)
        if candidate not in resolved:
            resolved.append(candidate)
    return resolved


def _new_kmeans(config: KMeansConfig) -> KMeans:
    return KMeans(
        n_clusters=config.n_clusters,
        init="k-means++",
        random_state=config.random_state,
        n_init=config.n_init,
        max_iter=config.max_iter,
        tol=config.tol,
        algorithm=_SKLEARN_KMEANS_ALGORITHM,
    )


def _reorder_clusters_cytomap_style(
    model: KMeans,
    labels: np.ndarray,
    raw_features: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Renumber by first cluster occurrence after sorting raw feature sums."""

    raw_labels = np.asarray(labels, dtype=np.int64)
    scores = raw_features.to_numpy(dtype=np.float64).sum(axis=1)
    row_order = np.argsort(scores, kind="stable")
    seen: list[int] = []
    for position in row_order:
        label = int(raw_labels[position])
        if label not in seen:
            seen.append(label)
    seen.extend(label for label in range(model.n_clusters) if label not in seen)
    center_order = np.asarray(seen, dtype=np.int64)
    old_to_new = np.empty(model.n_clusters, dtype=np.int64)
    old_to_new[center_order] = np.arange(1, model.n_clusters + 1, dtype=np.int64)
    reordered_labels = old_to_new[raw_labels]
    return reordered_labels, center_order


def _validate_config(config: KMeansConfig) -> None:
    """Raise clear errors before allocating a potentially expensive model run."""

    if len(set(config.feature_columns)) != len(config.feature_columns):
        raise ValueError("K-means feature columns must be unique.")
    if not config.feature_columns:
        raise ValueError("Select at least one marker MFI feature for K-means.")
    if config.n_clusters < 2:
        raise ValueError("K-means requires K to be at least 2.")
    if config.coordinate_weight < 0 or config.expression_weight < 0:
        raise ValueError("Feature weights cannot be negative.")
    if config.coordinate_weight > 0 and not config.coordinate_columns:
        raise ValueError("Select at least one spatial coordinate or set spatial weight to zero.")
    if config.coordinate_weight == 0 and config.expression_weight == 0:
        raise ValueError("At least one feature weight must be greater than zero.")
    if config.normalization not in _NORMALIZATIONS:
        raise ValueError(f"Unsupported K-means normalization: {config.normalization}")
    if config.normalization_scope not in _NORMALIZATION_SCOPES:
        raise ValueError("K-means normalization scope must be 'sample' or 'dataset'.")
    if config.n_init < 1 or config.max_iter < 1 or config.tol <= 0:
        raise ValueError("K-means n_init, max_iter, and tolerance must be positive.")


def _default_result_column(k: int) -> str:
    """Return a timestamped result-column base name that avoids historical overwrite."""

    return f"cluster_kmeans_k{k}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}"


def _unique_result_column(frame: pd.DataFrame, requested: str) -> str:
    """Return an unused column name by adding a numeric suffix if needed."""

    if requested not in frame.columns:
        return requested
    suffix = 2
    while f"{requested}_{suffix}" in frame.columns:
        suffix += 1
    return f"{requested}_{suffix}"
