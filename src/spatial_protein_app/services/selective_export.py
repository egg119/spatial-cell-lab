"""Shared selection, path-conflict, and partial-failure export orchestration."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

from spatial_protein_app.models.export_artifact import ExportArtifact, ExportBatchResult, ExportCategory
from spatial_protein_app.services.export_service import safe_filename_component

LOGGER = logging.getLogger("spatial_protein_app.export")
ExportPreset = Literal["recommended", "figures", "data", "all", "clear"]


def artifact_ids_for_preset(artifacts: list[ExportArtifact], preset: ExportPreset) -> set[str]:
    """Return artifact IDs selected by one shared dialog preset."""

    if preset == "recommended":
        return {artifact.id for artifact in artifacts if artifact.default_selected}
    if preset == "figures":
        return {artifact.id for artifact in artifacts if artifact.category == ExportCategory.FIGURES}
    if preset == "data":
        return {
            artifact.id
            for artifact in artifacts
            if artifact.category in {ExportCategory.DATA, ExportCategory.METADATA}
        }
    if preset == "all":
        return {artifact.id for artifact in artifacts}
    if preset == "clear":
        return set()
    raise ValueError(f"Unsupported export preset: {preset}")


def resolve_export_path(output_dir: Path, filename: str) -> Path:
    """Return a non-existing path, appending ``_2``, ``_3`` and so on on conflict."""

    output_dir.mkdir(parents=True, exist_ok=True)
    requested = output_dir / filename
    if not requested.exists():
        return requested
    number = 2
    while True:
        candidate = requested.with_name(f"{requested.stem}_{number}{requested.suffix}")
        if not candidate.exists():
            return candidate
        number += 1


def export_selected_artifacts(
    artifacts: list[ExportArtifact],
    selected_ids: set[str],
    output_dir: Path,
    filename_prefix: str,
) -> ExportBatchResult:
    """Export only selected artifacts and continue after individual failures."""

    if not selected_ids:
        raise ValueError("Please select at least one file to export.")
    available = {artifact.id for artifact in artifacts}
    unknown = selected_ids - available
    if unknown:
        raise ValueError(f"Unknown export artifact(s): {', '.join(sorted(unknown))}")
    prefix = safe_filename_component(filename_prefix)
    outcome = ExportBatchResult()
    for artifact in artifacts:
        if artifact.id not in selected_ids:
            continue
        filename = f"{prefix}{artifact.filename_suffix}{artifact.extension}"
        destination: Path | None = None
        try:
            destination = resolve_export_path(output_dir / artifact.subdirectory, filename)
            artifact.producer(destination)
            outcome.succeeded[artifact.id] = destination
        except Exception as error:  # each requested artifact is an independent best-effort write
            LOGGER.exception("Failed to export %s to %s", artifact.id, destination)
            if destination is not None:
                try:
                    destination.unlink(missing_ok=True)
                except OSError:
                    LOGGER.exception("Could not remove incomplete export %s", destination)
            outcome.failed[artifact.id] = str(error)
    return outcome
