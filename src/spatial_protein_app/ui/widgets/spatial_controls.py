"""Small reusable population, sample, and coordinate controls for spatial pages."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QListWidget, QListWidgetItem

from spatial_protein_app.analysis.populations import PopulationDefinition, phenotype_columns, population_values
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.ui.widgets.population_multiselect import PopulationMultiSelect


def populate_samples(widget: QListWidget, dataset: SpatialDataset) -> None:
    """Fill a checkable list with every sample selected by default."""

    widget.clear()
    for sample in dataset.sample_values():
        item = QListWidgetItem(sample)
        item.setData(Qt.ItemDataRole.UserRole, sample)
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(Qt.CheckState.Checked)
        widget.addItem(item)


def selected_samples(widget: QListWidget) -> list[str]:
    """Return the checked sample identifiers in visible order."""

    return [
        str(widget.item(index).data(Qt.ItemDataRole.UserRole))
        for index in range(widget.count())
        if widget.item(index).checkState() == Qt.CheckState.Checked
    ]


def populate_phenotype_sources(widget: QComboBox, dataset: SpatialDataset) -> None:
    """Default each imported dataset to its authoritative classification field."""

    widget.blockSignals(True)
    widget.clear()
    for column in phenotype_columns(dataset):
        widget.addItem(column, column)
    widget.setCurrentIndex(0 if widget.count() else -1)
    widget.blockSignals(False)


def populate_population_combo(
    widget: QComboBox,
    dataset: SpatialDataset,
    phenotype_column: str | None,
    *,
    include_all: bool = True,
) -> None:
    """Fill a population combo from one categorical field."""

    previous = widget.currentData()
    widget.clear()
    if include_all:
        widget.addItem("All cells", None)
    if phenotype_column:
        for value in population_values(dataset.frame, phenotype_column):
            widget.addItem(str(value), value)
    if previous is not None:
        index = widget.findData(previous)
        if index >= 0:
            widget.setCurrentIndex(index)


def selected_population(phenotype_column: str | None, widget: QComboBox) -> PopulationDefinition:
    """Build a population definition from a field and value combo."""

    if widget.currentIndex() < 0:
        raise ValueError("请选择一个细胞类型；清空选择不等于 All cells。")
    value = widget.currentData()
    if value is None or not phenotype_column:
        return PopulationDefinition()
    return PopulationDefinition(phenotype_column, value)


def populate_population_list(
    widget: QListWidget,
    dataset: SpatialDataset,
    phenotype_column: str | None,
    *,
    checked_values: set[Any] | None = None,
) -> None:
    """Fill a checkable list of populations, selecting requested or first two values."""

    if isinstance(widget, PopulationMultiSelect):
        widget.begin_update()
    widget.clear()
    if not phenotype_column:
        if isinstance(widget, PopulationMultiSelect):
            widget.end_update()
        return
    values = population_values(dataset.frame, phenotype_column)
    selected = checked_values if checked_values is not None else set(values[: min(2, len(values))])
    for value in values:
        item = QListWidgetItem(str(value))
        item.setData(Qt.ItemDataRole.UserRole, value)
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(Qt.CheckState.Checked if value in selected else Qt.CheckState.Unchecked)
        widget.addItem(item)
    if isinstance(widget, PopulationMultiSelect):
        widget.end_update()


def selected_populations(widget: QListWidget, phenotype_column: str | None) -> tuple[PopulationDefinition, ...]:
    """Return checked categorical populations in visible order."""

    if not phenotype_column:
        return ()
    return tuple(
        PopulationDefinition(phenotype_column, widget.item(index).data(Qt.ItemDataRole.UserRole))
        for index in range(widget.count())
        if widget.item(index).checkState() == Qt.CheckState.Checked
    )


def coordinate_unit_label(unit: str) -> str:
    """Return a truthful user-facing coordinate unit label."""

    return "coordinate units" if unit.casefold() == "unknown" else unit


def make_combo_layout_compact(widget: QComboBox, *, minimum_characters: int = 6) -> None:
    """Prevent long biological labels from forcing a page wider than its window."""

    widget.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    widget.setMinimumContentsLength(minimum_characters)
