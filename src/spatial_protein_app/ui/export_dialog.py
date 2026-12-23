"""Shared dynamic Export Results dialog and background coordinator."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from threading import Event

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from spatial_protein_app.models.export_artifact import ExportArtifact, ExportBatchResult
from spatial_protein_app.services.selective_export import (
    ExportPreset,
    artifact_ids_for_preset,
    export_selected_artifacts,
)
from spatial_protein_app.services.task_runner import CancellableTask, TaskRunner

LOGGER = logging.getLogger("spatial_protein_app.ui.export")


class ExportResultsDialog(QDialog):
    """Display checkboxes generated directly from available export artifacts."""

    _last_output_folder: Path | None = None

    def __init__(
        self,
        artifacts: list[ExportArtifact],
        *,
        default_prefix: str,
        default_folder: Path,
        parent: QWidget | None = None,
        chinese_batch: bool = False,
    ) -> None:
        super().__init__(parent)
        if not artifacts:
            raise ValueError("Export Results requires at least one available artifact.")
        self.artifacts = artifacts
        self.chinese_batch = chinese_batch
        self.checkboxes: dict[str, QCheckBox] = {}
        self.setWindowTitle("统一导出分析结果" if chinese_batch else "Export Results")
        self.resize(620, 650)
        root = QVBoxLayout(self)
        presets = QHBoxLayout()
        presets.addWidget(QLabel("选择：" if chinese_batch else "Preset:"))
        for label, preset in (
            ("Recommended", "recommended"),
            ("Figures only", "figures"),
            ("Data only", "data"),
            ("Select all", "all"),
            ("Clear", "clear"),
        ):
            if chinese_batch:
                label = {"recommended": "推荐", "figures": "仅图片", "data": "仅数据", "all": "全部选择", "clear": "全部取消"}[preset]
            button = QPushButton(label)
            button.clicked.connect(lambda _checked=False, value=preset: self.apply_preset(value))
            presets.addWidget(button)
        root.addLayout(presets)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        artifact_layout = QVBoxLayout(container)
        groups = list(dict.fromkeys(artifact.group_name or artifact.category.value for artifact in artifacts))
        for group_name in groups:
            members = [artifact for artifact in artifacts if (artifact.group_name or artifact.category.value) == group_name]
            if not members:
                continue
            group = QGroupBox(group_name)
            group_layout = QVBoxLayout(group)
            for artifact in members:
                checkbox = QCheckBox(artifact.display_name)
                checkbox.setChecked(artifact.default_selected)
                if artifact.description:
                    checkbox.setToolTip(artifact.description)
                checkbox.toggled.connect(self._update_export_enabled)
                self.checkboxes[artifact.id] = checkbox
                group_layout.addWidget(checkbox)
            artifact_layout.addWidget(group)
        artifact_layout.addStretch(1)
        scroll.setWidget(container)
        root.addWidget(scroll, 1)

        form = QFormLayout()
        folder_row = QHBoxLayout()
        initial_folder = default_folder if chinese_batch else self._last_output_folder or default_folder
        self.output_folder = QLineEdit(str(initial_folder))
        browse = QPushButton("浏览" if chinese_batch else "Browse")
        browse.clicked.connect(self._browse)
        folder_row.addWidget(self.output_folder, 1)
        folder_row.addWidget(browse)
        form.addRow("导出目录" if chinese_batch else "Output folder", folder_row)
        self.filename_prefix = QLineEdit(default_prefix)
        form.addRow("文件名前缀" if chinese_batch else "Filename prefix", self.filename_prefix)
        root.addLayout(form)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Cancel | QDialogButtonBox.Save)
        self.export_button = self.buttons.button(QDialogButtonBox.Save)
        self.export_button.setText("导出选中结果" if chinese_batch else "Export selected")
        if chinese_batch:
            self.buttons.button(QDialogButtonBox.Cancel).setText("取消")
        self.buttons.rejected.connect(self.reject)
        self.buttons.accepted.connect(self._validate_and_accept)
        self.output_folder.textChanged.connect(self._update_export_enabled)
        self.filename_prefix.textChanged.connect(self._update_export_enabled)
        root.addWidget(self.buttons)
        self._update_export_enabled()

    def selected_artifact_ids(self) -> set[str]:
        """Return only currently checked artifact IDs."""

        return {artifact_id for artifact_id, checkbox in self.checkboxes.items() if checkbox.isChecked()}

    def apply_preset(self, preset: ExportPreset) -> None:
        """Update checkboxes without starting an export."""

        selected = artifact_ids_for_preset(self.artifacts, preset)
        for artifact_id, checkbox in self.checkboxes.items():
            checkbox.setChecked(artifact_id in selected)
        self._update_export_enabled()

    def selected_output_folder(self) -> Path:
        """Return the user-selected output folder."""

        return Path(self.output_folder.text().strip())

    def selected_prefix(self) -> str:
        """Return the shared filename prefix entered by the user."""

        return self.filename_prefix.text().strip()

    def _browse(self) -> None:
        directory = QFileDialog.getExistingDirectory(
            self, "选择导出目录" if self.chinese_batch else "Select export folder", self.output_folder.text()
        )
        if directory:
            self.output_folder.setText(directory)

    def _update_export_enabled(self) -> None:
        enabled = bool(self.selected_artifact_ids() and self.output_folder.text().strip() and self.selected_prefix())
        self.export_button.setEnabled(enabled)

    def _validate_and_accept(self) -> None:
        if not self.selected_artifact_ids():
            QMessageBox.warning(
                self, self.windowTitle(),
                "请至少选择一个导出文件。" if self.chinese_batch else "Please select at least one file to export.",
            )
            return
        if not self.output_folder.text().strip() or not self.selected_prefix():
            QMessageBox.warning(
                self, self.windowTitle(),
                "请填写导出目录和文件名前缀。" if self.chinese_batch else "Output folder and filename prefix are required.",
            )
            return
        type(self)._last_output_folder = self.selected_output_folder()
        self.accept()


class ExportCoordinator(QObject):
    """Open the shared dialog and write selected artifacts on the existing worker pool."""

    busy_changed = Signal(bool)
    status_changed = Signal(str)
    completed = Signal(object)

    def __init__(self, task_runner: TaskRunner, parent: QWidget) -> None:
        super().__init__(parent)
        self.task_runner = task_runner
        self.parent_widget = parent
        self.task: CancellableTask | None = None
        self._chinese_batch = False
        self._artifact_capture: list[ExportArtifact] | None = None

    def collect(self, prepare: Callable[[], None]) -> list[ExportArtifact]:
        """Reuse a panel's validated export preparation without opening a dialog.

        Used by the start-page CSV aggregation. No producer is executed here;
        the same panel guards and formal artifact providers still apply.
        """
        if self._artifact_capture is not None:
            raise RuntimeError("Nested export preparation is not supported.")
        artifacts: list[ExportArtifact] = []
        self._artifact_capture = artifacts
        try:
            prepare()
        finally:
            self._artifact_capture = None
        return artifacts

    def open(
        self,
        artifacts: list[ExportArtifact],
        *,
        default_prefix: str,
        default_folder: Path,
        chinese_batch: bool = False,
        post_export: Callable[[ExportBatchResult, Path, str], None] | None = None,
    ) -> bool:
        """Open the dialog; return whether an export task was submitted."""

        if self._artifact_capture is not None:
            self._artifact_capture.extend(artifacts)
            return False

        dialog = ExportResultsDialog(
            artifacts,
            default_prefix=default_prefix,
            default_folder=default_folder,
            parent=self.parent_widget,
            chinese_batch=chinese_batch,
        )
        if dialog.exec() != QDialog.Accepted:
            return False
        selected = dialog.selected_artifact_ids()
        folder = dialog.selected_output_folder()
        prefix = dialog.selected_prefix()
        self._chinese_batch = chinese_batch

        def work(_cancel: Event, progress: Callable[[int, str], None]) -> tuple[ExportBatchResult, Path]:
            progress(5, "准备导出文件" if chinese_batch else "Preparing selected export files")
            outcome = export_selected_artifacts(artifacts, selected, folder, prefix)
            if post_export is not None:
                post_export(outcome, folder, prefix)
            progress(100, "导出完成" if chinese_batch else "Export complete")
            return outcome, folder

        self.busy_changed.emit(True)
        self.status_changed.emit("正在导出选中结果…" if chinese_batch else "Exporting selected files…")
        self.task = self.task_runner.submit(work)
        self.task.signals.result.connect(self._finished_successfully)
        self.task.signals.error.connect(self._failed_task)
        self.task.signals.finished.connect(self._finished)
        return True

    def _finished_successfully(self, value: object) -> None:
        if getattr(self, "_ui_disposed", False):
            return
        outcome, folder = value
        success_count = len(outcome.succeeded)
        failure_count = len(outcome.failed)
        if failure_count:
            details = "\n".join(f"{artifact}: {message}" for artifact, message in outcome.failed.items())
            QMessageBox.warning(
                self.parent_widget,
                "部分导出失败" if self._chinese_batch else "Export complete with errors",
                (f"成功导出 {success_count} 个文件，失败 {failure_count} 个。\n\n{details}"
                 if self._chinese_batch else
                 f"{success_count} files exported successfully.\n{failure_count} file(s) failed.\n\nFailed:\n{details}"),
            )
        else:
            QMessageBox.information(
                self.parent_widget,
                "导出完成" if self._chinese_batch else "Export complete",
                f"已导出 {success_count} 个文件至：\n{folder}" if self._chinese_batch else f"Exported {success_count} files to:\n{folder}",
            )
        message = (
            f"已导出 {success_count} 个文件至 {folder}；失败 {failure_count} 个。"
            if self._chinese_batch else
            f"Exported {success_count} file(s) to {folder}"
            + (f"; {failure_count} failed." if failure_count else ".")
        )
        self.status_changed.emit(message)
        self.completed.emit(outcome)

    def _failed_task(self, message: str, traceback: str) -> None:
        if getattr(self, "_ui_disposed", False):
            return
        LOGGER.error("Export task failed: %s\n%s", message, traceback)
        QMessageBox.critical(self.parent_widget, "导出失败" if self._chinese_batch else "Export failed", message)
        self.status_changed.emit(f"导出失败：{message}" if self._chinese_batch else f"Export failed: {message}")

    def _finished(self) -> None:
        if getattr(self, "_ui_disposed", False):
            return
        self.task = None
        self.busy_changed.emit(False)
