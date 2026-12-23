"""Collision-free export names for independently computed UI selections."""

from __future__ import annotations

from dataclasses import replace

from spatial_protein_app.models.export_artifact import ExportArtifact


def namespace_artifacts(artifacts: list[ExportArtifact], key: str, label: str) -> list[ExportArtifact]:
    """Preserve every formal producer/extension; only namespace its identity."""
    return [replace(artifact, id=f"{key}__{artifact.id}", group_name=label,
                    subdirectory=key, display_name=f"{label} · {artifact.display_name}") for artifact in artifacts]
