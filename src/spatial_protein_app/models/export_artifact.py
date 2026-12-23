"""Descriptors and outcomes for selective result export."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path


class ExportCategory(StrEnum):
    """Stable categories shown by the shared Export Results dialog."""

    DATA = "Data"
    FIGURES = "Figures"
    VECTOR_FIGURES = "Vector figures"
    METADATA = "Metadata"


@dataclass(frozen=True, slots=True)
class ExportArtifact:
    """One independently selectable output file and its exact-path producer."""

    id: str
    display_name: str
    category: ExportCategory
    extension: str
    filename_suffix: str
    producer: Callable[[Path], None]
    default_selected: bool = False
    description: str = ""
    group_name: str = ""
    subdirectory: str = ""


@dataclass(slots=True)
class ExportBatchResult:
    """Successful and failed artifacts from one non-transactional export run."""

    succeeded: dict[str, Path] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)
