"""Minimal application state contract for the future GUI and project persistence."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from spatial_protein_app.models.dataset import SpatialDataset


@dataclass(slots=True)
class ProjectState:
    """Current dataset, non-destructive UI filters, and named analysis results."""

    dataset: SpatialDataset | None = None
    active_sample_ids: list[str] = field(default_factory=list)
    active_filter_description: str = "No filter"
    analysis_results: dict[str, Any] = field(default_factory=dict)
    ui_state: dict[str, Any] = field(default_factory=dict)

    def set_dataset(self, dataset: SpatialDataset) -> None:
        """Set the active dataset and initialize its selected sample scope."""

        self.dataset = dataset
        self.active_sample_ids = dataset.sample_values()
        self.active_filter_description = "No filter"
        self.analysis_results.clear()
