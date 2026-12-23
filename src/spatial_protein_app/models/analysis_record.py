"""Reproducibility record contract for later analyses."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any


@dataclass(frozen=True, slots=True)
class AnalysisRecord:
    """Immutable parameter snapshot accompanying every future analysis output."""

    algorithm_name: str
    input_columns: list[str]
    parameters: dict[str, Any]
    random_seed: int | None
    sample_scope: list[str]
    software_version: str
    executed_at_utc: datetime = field(default_factory=datetime.utcnow)
    filter_description: str = "No filter"
    units: str = "unknown"

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable record."""

        record = asdict(self)
        executed_at = self.executed_at_utc
        if executed_at.tzinfo is None:
            executed_at = executed_at.replace(tzinfo=UTC)
        else:
            executed_at = executed_at.astimezone(UTC)
        record["executed_at_utc"] = executed_at.isoformat().replace("+00:00", "Z")
        return record
