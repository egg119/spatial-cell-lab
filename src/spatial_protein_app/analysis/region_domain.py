"""Explicit annotation or tumor-buffer domains; never infer tissue from cell bounds."""

from __future__ import annotations

from typing import Any

import numpy as np
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

from spatial_protein_app.models.dataset import SpatialDataset


def observation_domain(dataset: SpatialDataset, tissue_role: str = "tissue") -> tuple[BaseGeometry | None, str]:
    """Prefer Tissue, otherwise use an explicitly calibrated top-left image extent."""
    tissue = dataset.get_region(tissue_role)
    if tissue is not None:
        return tissue.geometry, "tissue"
    metadata = dataset.metadata.get("spatial_metadata", {})
    if (isinstance(metadata, dict) and metadata.get("coordinate_origin") == "top-left"
            and metadata.get("y_axis_direction") == "down"):
        size = metadata.get("image_size_px", {})
        try:
            scale = float(metadata["pixel_size_um"])
            width, height = float(size["width"]) * scale, float(size["height"]) * scale
            if np.isfinite([scale, width, height]).all() and min(scale, width, height) > 0:
                return box(0, 0, width, height), "image_extent"
        except (KeyError, TypeError, ValueError):
            pass
    return None, "unclipped_geometry"


def enrichment_region(
    dataset: SpatialDataset, role: str, expansion_um: float,
) -> tuple[BaseGeometry, dict[str, Any], list[str]]:
    """Resolve the same region for counting and plotting without inventing ECM."""
    if role in {"ecm", "stroma"}:
        annotation = dataset.get_region(role)
        if annotation is None:
            raise ValueError(f"Selected analysis region is not available: {role}")
        return annotation.geometry, {
            "analysis_region_source": annotation.source_filename,
            "region_interpretation": "annotated ECM" if role == "ecm" else "manually annotated Stroma",
            "domain_source": "selected_annotation",
        }, []
    if role != "tumor_buffer":
        raise ValueError("Analysis region must be ECM, Stroma, or tumor_buffer.")
    if not np.isfinite(expansion_um) or expansion_um <= 0:
        raise ValueError("Tumor outward distance must be positive and finite.")
    tumor = dataset.get_region("tumor")
    if tumor is None:
        raise ValueError("Tumor region is required to construct an outward region.")
    region = tumor.geometry.buffer(expansion_um).difference(tumor.geometry)
    domain, source = observation_domain(dataset)
    if domain is not None:
        region = region.intersection(domain)
    if region.is_empty or region.area <= 0:
        raise ValueError("The tumor outward region has no positive area within the observation domain.")
    warnings = ["Tumor outward region is a geometric stromal proxy, not measured ECM."]
    if domain is None:
        warnings.append("No Tissue or calibrated image extent: the geometric region may extend beyond observed tissue.")
    return region, {
        "analysis_region_source": tumor.source_filename,
        "region_interpretation": "tumor outward geometric region (not measured ECM)",
        "tumor_expansion_um": expansion_um,
        "domain_source": source,
        "region_definition": "(buffer(tumor, distance) - tumor) intersect available observation domain",
        "tumor_cell_policy": "exclude tumor interior and boundary",
    }, warnings
