"""Small GeoJSON Polygon/MultiPolygon loader for region annotations."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from shapely import unary_union
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry

from spatial_protein_app.io.base import ImportDataError
from spatial_protein_app.io.validation import IssueSeverity
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.regions import RegionAnnotation, RegionRole, RegionSource

SUPPORTED_GEOMETRIES = {"Polygon", "MultiPolygon"}


def enrich_spatial_dataset(dataset: SpatialDataset, sources: tuple[RegionSource, ...]) -> SpatialDataset:
    """Attach parsed regions and adjacent spatial metadata to a tabular dataset."""

    spatial_metadata = _load_adjacent_metadata(dataset.source_path)
    if spatial_metadata:
        dataset.metadata["spatial_metadata"] = spatial_metadata
        pixel_size = spatial_metadata.get("pixel_size_um")
        if isinstance(pixel_size, int | float) and not isinstance(pixel_size, bool):
            dataset.metadata["pixel_size_um"] = float(pixel_size)
        coordinate_units = spatial_metadata.get("coordinate_units")
        if isinstance(coordinate_units, str):
            dataset.metadata["source_coordinate_units"] = coordinate_units

    if not sources:
        return dataset

    dataset.regions = load_region_annotations(sources)
    cell_bounds = _cell_bounds(dataset)
    summaries: dict[str, dict[str, Any]] = {}
    for role, annotation in dataset.regions.items():
        overlaps = bounds_overlap(cell_bounds, annotation.bounds)
        annotation.metadata["overlaps_cell_bounds"] = overlaps
        summaries[role] = {
            "role": role,
            "source_files": [path.name for path in annotation.source_paths],
            "feature_count": annotation.feature_count,
            "bounds": list(annotation.bounds),
            "overlaps_cell_bounds": overlaps,
        }
        if not overlaps:
            dataset.validation_report.add(
                IssueSeverity.WARNING,
                "region_coordinate_no_overlap",
                (
                    f"Region coordinates for {annotation.role.display_name} do not overlap the imported cell coordinates. "
                    "Please check coordinate units or alignment."
                ),
            )
    dataset.metadata["regions"] = summaries
    dataset.metadata["cell_coordinate_bounds"] = list(cell_bounds)
    return dataset


def load_region_annotations(sources: tuple[RegionSource, ...]) -> dict[str, RegionAnnotation]:
    """Load and merge all files assigned to each stable region role."""

    grouped: dict[RegionRole, list[RegionAnnotation]] = defaultdict(list)
    for source in sources:
        grouped[source.role].append(load_geojson_region(source.path, source.role))

    result: dict[str, RegionAnnotation] = {}
    for role, layers in grouped.items():
        geometry = unary_union([layer.geometry for layer in layers])
        if geometry.is_empty:
            raise ImportDataError(f"Region geometry for {role.display_name} is empty after merging.")
        bounds = _validated_bounds(geometry, role.display_name)
        result[role.value] = RegionAnnotation(
            role=role,
            geometry=geometry,
            source_paths=tuple(path for layer in layers for path in layer.source_paths),
            feature_count=sum(layer.feature_count for layer in layers),
            bounds=bounds,
            metadata={"source_format": "geojson"},
        )
    return result


def load_geojson_region(path: Path, role: RegionRole) -> RegionAnnotation:
    """Parse one GeoJSON Feature/FeatureCollection into validated polygon geometry."""

    if path.suffix.lower() != ".geojson":
        raise ImportDataError("Region annotation must be a .geojson file.")
    if not path.is_file():
        raise ImportDataError(f"Region annotation does not exist: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ImportDataError(f"Could not parse GeoJSON '{path.name}': {error}") from error
    if not isinstance(payload, dict):
        raise ImportDataError(f"GeoJSON '{path.name}' must contain a Feature or FeatureCollection object.")

    object_type = payload.get("type")
    if object_type == "FeatureCollection":
        features = payload.get("features")
        if not isinstance(features, list) or not features:
            raise ImportDataError(f"GeoJSON '{path.name}' contains no features.")
    elif object_type == "Feature":
        features = [payload]
    else:
        raise ImportDataError(f"GeoJSON '{path.name}' must be a Feature or FeatureCollection.")

    geometries: list[BaseGeometry] = []
    for index, feature in enumerate(features, start=1):
        if not isinstance(feature, dict) or feature.get("type") != "Feature":
            raise ImportDataError(f"GeoJSON '{path.name}' feature {index} is not a valid Feature.")
        geometry_data = feature.get("geometry")
        if not isinstance(geometry_data, dict):
            raise ImportDataError(f"GeoJSON '{path.name}' feature {index} has empty geometry.")
        geometry_type = geometry_data.get("type")
        if geometry_type not in SUPPORTED_GEOMETRIES:
            raise ImportDataError(
                f"GeoJSON '{path.name}' feature {index} uses unsupported geometry '{geometry_type}'. "
                "Only Polygon and MultiPolygon are supported."
            )
        try:
            geometry = shape(geometry_data)
        except (TypeError, ValueError) as error:
            raise ImportDataError(f"GeoJSON '{path.name}' feature {index} has invalid geometry: {error}") from error
        if geometry.is_empty:
            raise ImportDataError(f"GeoJSON '{path.name}' feature {index} has empty geometry.")
        if not geometry.is_valid:
            raise ImportDataError(f"GeoJSON '{path.name}' feature {index} has invalid polygon geometry.")
        _validated_bounds(geometry, f"{path.name} feature {index}")
        geometries.append(geometry)

    combined = unary_union(geometries)
    if combined.geom_type not in SUPPORTED_GEOMETRIES:
        raise ImportDataError(f"GeoJSON '{path.name}' did not produce Polygon/MultiPolygon geometry after merging.")
    return RegionAnnotation(
        role=role,
        geometry=combined,
        source_paths=(path,),
        feature_count=len(geometries),
        bounds=_validated_bounds(combined, path.name),
        metadata={"source_format": "geojson", "geojson_type": object_type},
    )


def bounds_overlap(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> bool:
    """Return whether two inclusive XY bounding boxes overlap."""

    return not (first[2] < second[0] or second[2] < first[0] or first[3] < second[1] or second[3] < first[1])


def _cell_bounds(dataset: SpatialDataset) -> tuple[float, float, float, float]:
    x = np.asarray(dataset.frame[dataset.x_column], dtype=float)
    y = np.asarray(dataset.frame[dataset.y_column], dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    if not np.any(valid):
        raise ImportDataError("Cannot validate region overlap because the dataset has no finite X/Y coordinates.")
    return float(x[valid].min()), float(y[valid].min()), float(x[valid].max()), float(y[valid].max())


def _validated_bounds(geometry: BaseGeometry, label: str) -> tuple[float, float, float, float]:
    bounds = tuple(float(value) for value in geometry.bounds)
    if len(bounds) != 4 or not all(math.isfinite(value) for value in bounds):
        raise ImportDataError(f"Region geometry '{label}' has invalid coordinate bounds.")
    if bounds[0] > bounds[2] or bounds[1] > bounds[3]:
        raise ImportDataError(f"Region geometry '{label}' has invalid coordinate bounds.")
    return bounds


def _load_adjacent_metadata(table_path: Path) -> dict[str, Any]:
    metadata_path = table_path.parent / "metadata.json"
    if not metadata_path.is_file():
        return {}
    try:
        payload = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ImportDataError(f"Could not parse adjacent metadata.json: {error}") from error
    if not isinstance(payload, dict):
        raise ImportDataError("Adjacent metadata.json must contain a JSON object.")
    return {**payload, "source_file": metadata_path.name}
