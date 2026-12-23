"""Chinese batch-analysis page using the formal module controls and backends."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from spatial_protein_app import __version__
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.export_artifact import ExportArtifact, ExportBatchResult
from spatial_protein_app.services.batch_adapters import capture_method_spec
from spatial_protein_app.services.batch_analysis import (
    MODULE_NAMES,
    BatchAnalysisRunner,
    BatchSession,
)
from spatial_protein_app.services.batch_methods import METHODS, TASK_NAMES, WORKFLOW_DESCRIPTIONS, WORKFLOW_PRESETS
from spatial_protein_app.services.export_service import safe_filename_component
from spatial_protein_app.services.selective_export import resolve_export_path
from spatial_protein_app.services.task_runner import TaskRunner
from spatial_protein_app.ui.export_dialog import ExportCoordinator
from spatial_protein_app.ui.neighborhood_interaction_panel import input_token


def _jsonable(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def write_batch_sidecars(session: BatchSession, outcome: ExportBatchResult, folder: Path, _prefix: str) -> None:
    """Write an accurate manifest after selected artifact producers have finished."""

    exported = {key: str(path.relative_to(folder)) for key, path in outcome.succeeded.items()}
    modules = []
    summary_rows = []
    for module_id in session.selected_modules:
        run = session.runs[module_id]
        files = {key: path for key, path in exported.items() if key.startswith(f"{module_id}:")}
        modules.append({
            "id": module_id, "batch_task_id": module_id, "module_id": run.module_id or module_id,
            "method_id": run.method_id, "dependency": run.dependency,
            "name": TASK_NAMES.get(module_id, MODULE_NAMES.get(module_id, module_id)), "status": run.status,
            "config": _jsonable(run.config), "error_type": run.error_type,
            "error": run.error, "exported_files": files,
        })
        elapsed = (
            round((datetime.fromisoformat(run.ended_at) - datetime.fromisoformat(run.started_at)).total_seconds(), 3)
            if run.started_at and run.ended_at else ""
        )
        summary_rows.append({
            "模块": TASK_NAMES.get(module_id, MODULE_NAMES.get(module_id, module_id)), "状态": run.status, "开始时间": run.started_at or "",
            "结束时间": run.ended_at or "", "耗时（秒）": elapsed,
            "输出文件数": len(files), "错误类型": run.error_type, "错误信息": run.error,
        })
    manifest: dict[str, Any] = {
        "software_version": __version__, "batch_id": session.batch_id,
        "schema_version": "2.2.8", "input_fingerprint": input_token(session.dataset),
        "source_commit": session.source_commit,
        "failure_policy": "continue independent tasks; skip failed dependencies",
        "dataset": {"source_path": str(session.dataset.source_path), "rows": len(session.dataset.frame),
                    "samples": session.dataset.sample_values()},
        "sample_id": session.sample_id,
        "started_at": session.started_at, "ended_at": session.ended_at, "preset": session.preset,
        "selected_modules": list(session.selected_modules), "modules": modules,
        "export_failures": outcome.failed,
    }
    # Keep the existing automatic sidecars, but do not overwrite an earlier
    # export or discard already successful module files if a sidecar fails.
    for artifact_id, filename in (
        ("batch_manifest", "批量分析清单.json"), ("batch_summary", "批量分析摘要.csv"),
    ):
        destination = None
        try:
            destination = resolve_export_path(folder, filename)
            if artifact_id == "batch_manifest":
                destination.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            else:
                pd.DataFrame(summary_rows).to_csv(destination, index=False, encoding="utf-8-sig")
            outcome.succeeded[artifact_id] = destination
        except OSError as error:
            outcome.failed[artifact_id] = str(error)
            if destination is not None:
                try:
                    destination.unlink(missing_ok=True)
                except OSError:
                    pass  # keep the original export error and any successful files


class BatchAnalysisPanel(QWidget):
    """Preset selection, preflight, serial run state, and grouped selective export."""

    configure_requested = Signal(str)
    running_changed = Signal(bool)

    def __init__(self, task_runner: TaskRunner, main_window: Any, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.main_window = main_window
        self.dataset: SpatialDataset | None = None
        self.batch_runner = BatchAnalysisRunner(task_runner, self)
        self.export_coordinator = ExportCoordinator(task_runner, self)
        self.configured: set[str] = set()
        self.cell_mode = True
        self.protein_mode = False
        self._generation = 0
        self._active_generation = -1
        self.result_windows = []
        self._build_ui()
        self.batch_runner.updated.connect(self._update_status)
        self.batch_runner.finished.connect(self._finished)
        self.export_coordinator.status_changed.connect(self.message.setText)
        self.export_coordinator.busy_changed.connect(
            lambda busy: self.export_button.setEnabled(not busy and self._has_completed())
        )

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("分析套餐"))
        self.preset = QComboBox()
        self.preset.addItems(list(WORKFLOW_PRESETS))
        self.preset.currentTextChanged.connect(self._apply_preset)
        preset_row.addWidget(self.preset, 1)
        preset_row.addWidget(QLabel("样本"))
        self.sample = QComboBox()
        preset_row.addWidget(self.sample)
        self.unit = QLabel("坐标单位：—")
        preset_row.addWidget(self.unit)
        root.addLayout(preset_row)

        self.preset_description = QLabel()
        self.preset_description.setWordWrap(True)
        root.addWidget(self.preset_description)
        selection_row = QHBoxLayout()
        for title, checked in (("选择全部", True), ("取消全部", False)):
            button = QPushButton(title)
            button.clicked.connect(lambda _=False, value=checked: [c.setChecked(value) for c in self.checks.values()])
            selection_row.addWidget(button)
        reapply = QPushButton("重新应用套餐")
        reapply.clicked.connect(lambda: self._apply_preset(self.preset.currentText()))
        selection_row.addWidget(reapply)
        self.selection_actions = (selection_row.itemAt(0).widget(), selection_row.itemAt(1).widget(), reapply)
        self.plan_summary = QLabel()
        selection_row.addWidget(self.plan_summary, 1)
        root.addLayout(selection_row)
        group = QGroupBox("独立分析任务（Method）")
        grid = QGridLayout(group)
        grid.setAlignment(Qt.AlignmentFlag.AlignTop)
        grid.addWidget(QLabel("选择"), 0, 0)
        grid.addWidget(QLabel("任务（Method）"), 0, 1)
        grid.addWidget(QLabel("参数"), 0, 2)
        grid.addWidget(QLabel("执行状态 / 分析前检查"), 0, 3)
        self.checks: dict[str, QCheckBox] = {}
        self.config_buttons: dict[str, QPushButton] = {}
        self.parameter_labels: dict[str, QLabel] = {}
        self.status_labels: dict[str, QLabel] = {}
        self.view_buttons: dict[str, QPushButton] = {}
        for row, method in enumerate(METHODS, start=1):
            module_id, name = method.task_id, method.name
            check = QCheckBox()
            check.toggled.connect(self._selection_changed)
            self.checks[module_id] = check
            button = QPushButton("参数设置...")
            button.clicked.connect(lambda _checked=False, key=module_id: self._configure(key))
            self.config_buttons[module_id] = button
            parameter = QLabel("使用本 Method 独立参数")
            parameter.setWordWrap(True)
            self.parameter_labels[module_id] = parameter
            status = QLabel("等待中")
            status.setWordWrap(True)
            self.status_labels[module_id] = status
            grid.addWidget(check, row, 0)
            grid.addWidget(QLabel(name), row, 1)
            parameter_row = QHBoxLayout()
            parameter_row.addWidget(button)
            parameter_row.addWidget(parameter)
            grid.addLayout(parameter_row, row, 2)
            grid.addWidget(status, row, 3)
            view = QPushButton("查看结果")
            view.setEnabled(False)
            view.clicked.connect(lambda _=False, key=module_id: self.view_result(key))
            self.view_buttons[module_id] = view
            grid.addWidget(view, row, 4)
        grid.setColumnStretch(2, 1)
        grid.setColumnStretch(3, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(group)
        root.addWidget(scroll, 1)

        controls = QHBoxLayout()
        self.run_button = QPushButton("运行选中分析")
        self.cancel_button = QPushButton("取消批量分析")
        self.cancel_button.setEnabled(False)
        self.export_button = QPushButton("统一导出...")
        self.export_button.setEnabled(False)
        controls.addWidget(self.run_button)
        controls.addWidget(self.cancel_button)
        controls.addWidget(self.export_button)
        self.progress = QProgressBar()
        controls.addWidget(self.progress, 1)
        root.addLayout(controls)
        self.message = QLabel("请先导入数据。")
        self.message.setWordWrap(True)
        root.addWidget(self.message)
        self.run_button.clicked.connect(self.run_selected)
        self.cancel_button.clicked.connect(self.batch_runner.cancel)
        self.export_button.clicked.connect(self.export_results)
        self._apply_preset(self.preset.currentText())

    def set_dataset(self, dataset: SpatialDataset) -> None:
        self._generation += 1
        if self.batch_runner.task is not None:
            self.batch_runner.cancel()
        self.dataset = dataset
        for dialog in self.result_windows:
            dialog.close()
        self.result_windows.clear()
        for button in self.view_buttons.values():
            button.setEnabled(False)
        self.sample.clear()
        for sample_id in dataset.sample_values():
            self.sample.addItem(sample_id, sample_id)
        self.unit.setText(f"坐标单位：{dataset.coordinate_unit}")
        self.message.setText("选择任务；参数设置定位对应 Method，运行前统一冻结参数。")
        self.export_button.setEnabled(False)
        self.configured.clear()
        for module_id in self.status_labels:
            self.status_labels[module_id].setText("等待中")
            self.parameter_labels[module_id].setText("使用正式模块当前参数")

    def _apply_preset(self, preset: str) -> None:
        self.preset_description.setText(WORKFLOW_DESCRIPTIONS[preset])
        if preset == "自定义分析":
            self._update_plan()
            return
        selected = set(WORKFLOW_PRESETS[preset])
        for module_id, check in self.checks.items():
            check.blockSignals(True)
            check.setChecked(module_id in selected)
            check.blockSignals(False)
        self._update_plan()

    def _selection_changed(self) -> None:
        selected = {module_id for module_id, check in self.checks.items() if check.isChecked()}
        if selected != set(WORKFLOW_PRESETS.get(self.preset.currentText(), ())):
            self.preset.blockSignals(True)
            self.preset.setCurrentText("自定义分析")
            self.preset.blockSignals(False)
            self.preset_description.setText(WORKFLOW_DESCRIPTIONS["自定义分析"])
        self._update_plan()

    def _update_plan(self) -> None:
        selected = self.selected_modules()
        dependency = "interaction_network" in selected and "kmeans" not in selected
        reused = False
        if dependency and self.dataset is not None:
            source = self.main_window.kmeans_panel
            try:
                reused = (source.current_result() is not None
                    and source.analysis_config(sample_id=str(self.sample.currentData())) == source.analysis_config())
            except (ValueError, KeyError, TypeError):
                reused = False
            dependency = not reused
        self.plan_summary.setText(f"将运行 {len(selected) + int(dependency)} 个任务" +
            ("（自动依赖任务：5.2 空间聚类分析）" if dependency else
                "（6.4 复用当前有效的 5.2 Result，不重新拟合）" if reused else ""))

    def _configure(self, module_id: str) -> None:
        if module_id == "spatial_colocalization":
            dialog = QDialog(self)
            dialog.setWindowTitle("空间共定位指数：运行内容")
            layout = QFormLayout(dialog)
            cell = QCheckBox("细胞邻域富集")
            protein = QCheckBox("蛋白邻域共富集（含多蛋白空间图）")
            cell.setChecked(self.cell_mode)
            protein.setChecked(self.protein_mode)
            layout.addRow(cell)
            layout.addRow(protein)
            buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
            buttons.button(QDialogButtonBox.StandardButton.Ok).setText("确定")
            buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
            buttons.accepted.connect(dialog.accept)
            buttons.rejected.connect(dialog.reject)
            layout.addRow(buttons)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            self.cell_mode, self.protein_mode = cell.isChecked(), protein.isChecked()
        self.configured.add(module_id)
        self.parameter_labels[module_id].setText("已配置；使用正式模块参数")
        self.configure_requested.emit(module_id)

    def selected_modules(self) -> tuple[str, ...]:
        return tuple(method.task_id for method in METHODS if self.checks[method.task_id].isChecked())

    def run_selected(self) -> None:
        if self.dataset is None:
            self.message.setText("请先导入数据。")
            return
        selected = self.selected_modules()
        if not selected:
            self.message.setText("请至少选择一个分析模块。")
            return
        sample_id = str(self.sample.currentData())
        frozen_dataset = deepcopy(self.dataset)
        specs = tuple(capture_method_spec(module_id, frozen_dataset, self.main_window, sample_id,
            cell_mode=self.cell_mode, protein_mode=self.protein_mode, reuse_clustering="kmeans" not in selected)
            for module_id in selected)
        if "interaction_network" in selected and "kmeans" not in selected:
            network = next(spec for spec in specs if spec.module_id == "interaction_network")
            if network.prerequisite is not None:
                self.checks["kmeans"].setChecked(True)
                self.status_labels["kmeans"].setText("自动依赖任务：6.4 的前置聚类")
                selected = self.selected_modules()
        self.message.setText("执行计划（含可见前置依赖）：" + "；".join(
            f"{TASK_NAMES[spec.key]}：{'已跳过，' + spec.preflight_error if spec.preflight_error else '数据满足要求'}"
            for spec in specs
        ))
        for spec in specs:
            self.status_labels[spec.key].setText("等待中" if spec.preflight_error is None else f"已跳过：{spec.preflight_error}")
        for module_id in self.status_labels:
            if module_id not in selected:
                self.status_labels[module_id].setText("—")
        self._set_running(True)
        for button in self.view_buttons.values():
            button.setEnabled(False)
        keys = {spec.key for spec in specs}
        dependency_count = len({s.prerequisite.key for s in specs if s.prerequisite is not None} - keys)
        self.plan_summary.setText(f"已冻结 {len(specs) + dependency_count} 个任务")
        self._active_generation = self._generation
        self.export_button.setEnabled(False)
        self.batch_runner.start(frozen_dataset, self.preset.currentText(), specs, sample_id=sample_id)

    def _set_running(self, running: bool) -> None:
        self.preset.setEnabled(not running)
        self.sample.setEnabled(not running)
        for widget in (*self.checks.values(), *self.config_buttons.values(), *self.selection_actions):
            widget.setEnabled(not running)
        self.run_button.setEnabled(not running)
        self.cancel_button.setEnabled(running)
        self.running_changed.emit(running)

    def _update_status(self, module_id: str, status: str) -> None:
        if self._active_generation != self._generation:
            return
        session = self.batch_runner.session
        if session is None:
            return
        run = session.runs[module_id]
        self.status_labels[module_id].setText(f"{status}：{run.error}" if run.error else status)
        total = len(session.selected_modules)
        self.progress.setRange(0, total)
        self.progress.setValue(session.completed_count)
        if status == "运行中":
            self.message.setText(f"当前正在运行：{TASK_NAMES[module_id]}；总进度：{session.completed_count} / {total}")

    def _finished(self, session: BatchSession) -> None:
        if getattr(self, "_ui_disposed", False):
            return
        self._set_running(False)
        if self._active_generation != self._generation:
            self.export_button.setEnabled(False)
            return
        successes = sum(run.status == "已完成" for run in session.runs.values())
        failures = sum(run.status == "失败" for run in session.runs.values())
        skips = sum(run.status == "已跳过" for run in session.runs.values())
        cancelled = sum(run.status == "已取消" for run in session.runs.values())
        self.message.setText(f"批量分析结束：成功 {successes}，失败 {failures}，跳过 {skips}，取消 {cancelled}。")
        self.export_button.setEnabled(successes > 0)
        for key, button in self.view_buttons.items():
            button.setEnabled(key in session.runs and session.runs[key].status == "已完成")

    def view_result(self, task_id: str) -> None:
        if not self._has_completed():
            return
        from spatial_protein_app.ui.batch_result_view import show_batch_result
        session = self.batch_runner.session
        run = session.runs.get(task_id)
        if run is None or run.status != "已完成":
            return
        dialog = show_batch_result(self, task_id, TASK_NAMES[task_id], run.result, session.dataset)
        self.result_windows.append(dialog)
        dialog.destroyed.connect(lambda: self.result_windows.remove(dialog) if dialog in self.result_windows else None)

    def _has_completed(self) -> bool:
        session = self.batch_runner.session
        return (session is not None and self.dataset is not None and self._active_generation == self._generation
            and input_token(session.dataset) == input_token(self.dataset)
            and any(run.status == "已完成" for run in session.runs.values()))

    def export_results(self) -> None:
        session = self.batch_runner.session
        if session is None or not self._has_completed():
            return
        artifacts: list[ExportArtifact] = []
        for module_id in session.selected_modules:
            run = session.runs[module_id]
            if run.status != "已完成":
                continue
            for artifact in run.artifacts:
                artifacts.append(ExportArtifact(
                    f"{module_id}:{artifact.id}", artifact.display_name, artifact.category,
                    artifact.extension, artifact.filename_suffix, artifact.producer,
                    artifact.default_selected, artifact.description,
                    group_name=TASK_NAMES[module_id], subdirectory=TASK_NAMES[module_id],
                ))
        folder = Path(session.dataset.source_path).parent / "exports" / f"批量分析_{session.batch_id}"
        self.export_coordinator.open(
            artifacts, default_prefix=safe_filename_component("结果"), default_folder=folder,
            chinese_batch=True,
            post_export=lambda outcome, target, prefix: write_batch_sidecars(session, outcome, target, prefix),
        )
