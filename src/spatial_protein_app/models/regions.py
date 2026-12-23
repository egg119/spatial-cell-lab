"""Region-annotation contracts stored alongside the cell table."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from shapely.geometry.base import BaseGeometry


class RegionRole(StrEnum):
    """Stable region roles used by import and future spatial analyses."""

    TUMOR = "tumor"
    STROMA = "stroma"
    ECM = "ecm"
    TISSUE = "tissue"
    OTHER = "other"

    @property
    def display_name(self) -> str:
        """Return the concise label shown in the import UI."""

        return {
            RegionRole.TUMOR: "Tumor",
            RegionRole.STROMA: "Stroma",
            RegionRole.ECM: "ECM",
            RegionRole.TISSUE: "Tissue",
            RegionRole.OTHER: "Other",
        }[self]


@dataclass(frozen=True, slots=True)
class RegionSource:
    """One user-selected GeoJSON source and its semantic role."""

    path: Path
    role: RegionRole


@dataclass(slots=True)
class RegionAnnotation:
    """Parsed geometry and provenance for one logical region role."""

    role: RegionRole
    geometry: BaseGeometry
    source_paths: tuple[Path, ...]
    feature_count: int
    bounds: tuple[float, float, float, float]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def source_filename(self) -> str:
        """Return a readable source-name summary for previews."""

        return ", ".join(path.name for path in self.source_paths)
