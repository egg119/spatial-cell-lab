"""Serial scheduling of existing analyses; scientific work stays in their backends."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from threading import Event
from typing import Literal, cast
from uuid import uuid4

from PySide6.QtCore import QObject, Signal

from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.export_artifact import ExportArtifact
from spatial_protein_app.services.batch_methods import METHOD_BY_ID
from spatial_protein_app.services.task_runner import CancellableTask, TaskRunner

ModuleStatus = Literal["等待中", "校验中", "运行中", "已完成", "失败", "已跳过", "已取消"]
MODULES: tuple[tuple[str, str], ...] = (
    ("protein_expression", "蛋白表达可视化"),
    ("kmeans", "空间聚类分析"),
    ("colocalization", "细胞共定位分析"),
    ("nearest_neighbor", "最近邻距离统计"),
    ("cell_density", "细胞密度热图"),
    ("point_pattern", "空间点模式分析"),
    ("interaction_network", "细胞相互作用网络"),
    ("tumor_immune_boundary", "肿瘤-免疫边界分析"),
    ("spatial_colocalization", "空间共定位指数"),
)
MODULE_NAMES = dict(MODULES)
PRESETS: dict[str, tuple[str, ...]] = {
    "基础空间分析": ("protein_expression", "kmeans", "nearest_neighbor", "cell_density", "point_pattern"),
    "细胞邻域分析": ("colocalization", "interaction_network", "spatial_colocalization"),
    "肿瘤微环境分析": ("tumor_immune_boundary", "spatial_colocalization"),
    "自定义分析": (),
}


@dataclass(frozen=True, slots=True)
class AnalysisTaskSpec:
    """Frozen UI parameters plus a thin call into an existing backend/provider."""

    module_id: str
    config: object
    run: Callable[[Event, Callable[[int, str], None]], tuple[object, list[ExportArtifact]]]
    preflight_error: str | None = None
    prerequisite: AnalysisTaskSpec | None = None
    consume: Callable[[object, Event, Callable[[int, str], None]], tuple[object, list[ExportArtifact]]] | None = None
    method_id: str = ""
    batch_task_id: str = ""

    @property
    def key(self) -> str:
        return self.batch_task_id or self.module_id


@dataclass(slots=True)
class ModuleRun:
    status: ModuleStatus = "等待中"
    config: object | None = None
    result: object | None = None
    artifacts: list[ExportArtifact] = field(default_factory=list)
    error_type: str = ""
    error: str = ""
    started_at: str | None = None
    ended_at: str | None = None
    module_id: str = ""
    method_id: str = ""
    dependency: str | None = None


@dataclass(slots=True)
class BatchSession:
    dataset: SpatialDataset
    preset: str
    selected_modules: tuple[str, ...]
    runs: dict[str, ModuleRun]
    sample_id: str = ""
    batch_id: str = field(default_factory=lambda: uuid4().hex[:12])
    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    ended_at: str | None = None
    source_commit: str = "unavailable"

    @property
    def completed_count(self) -> int:
        return sum(run.status in {"已完成", "失败", "已跳过", "已取消"} for run in self.runs.values())


def _now() -> str:
    return datetime.now(UTC).isoformat()


class BatchAnalysisRunner(QObject):
    """Submit one existing backend at a time; preserve completed results on failure/cancel."""

    updated = Signal(str, str)
    finished = Signal(object)

    def __init__(self, task_runner: TaskRunner, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.task_runner = task_runner
        self.session: BatchSession | None = None
        self.specs: tuple[AnalysisTaskSpec, ...] = ()
        self.task: CancellableTask | None = None
        self._index = 0
        self._cancelling = False

    def start(self, dataset: SpatialDataset, preset: str, specs: tuple[AnalysisTaskSpec, ...],
              *, sample_id: str = "") -> BatchSession:
        if self.task is not None:
            raise RuntimeError("批量分析正在运行。")
        expanded = {spec.key: spec for spec in specs}
        if len(expanded) != len(specs):
            raise ValueError("批量任务 ID 重复。")
        # M4R is a narrow one-upstream dependency, not a second clustering cache.
        for spec in specs:
            if spec.prerequisite is not None:
                prerequisite = spec.prerequisite
                if prerequisite.key in expanded and expanded[prerequisite.key].config != prerequisite.config:
                    raise ValueError("5.2/6.4 Batch configuration snapshots do not match.")
                expanded.setdefault(prerequisite.key, prerequisite)
        # Stable module order retains the established one-upstream dependency;
        # distinct Methods within a module retain the explicit registry order.
        ordered = tuple(sorted(expanded.values(), key=lambda spec: (
            list(MODULE_NAMES).index(spec.module_id),
            list(METHOD_BY_ID).index(spec.key) if spec.key in METHOD_BY_ID else -1)))
        self.specs = ordered
        self._index = 0
        self._cancelling = False
        self.session = BatchSession(
            dataset,
            preset,
            tuple(spec.key for spec in ordered),
            {spec.key: ModuleRun(config=spec.config, module_id=spec.module_id, method_id=spec.method_id,
                dependency=spec.prerequisite.key if spec.prerequisite else None) for spec in ordered},
            sample_id=sample_id,
        )
        try:
            revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[3],
                capture_output=True, text=True, timeout=3, check=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.session.source_commit = revision.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass  # Packaged Windows runtime may not include Git.
        self._advance()
        return self.session

    def cancel(self) -> None:
        self._cancelling = True
        if self.task is not None:
            self.task.cancel()
        else:
            self._advance()

    def _advance(self) -> None:
        session = self.session
        if session is None:
            return
        while self._index < len(self.specs):
            spec = self.specs[self._index]
            self._index += 1
            run = session.runs[spec.key]
            run.status = "校验中"
            self.updated.emit(spec.key, run.status)
            if spec.prerequisite is not None:
                upstream = session.runs[spec.prerequisite.key]
                if upstream.status in {"失败", "已取消", "已跳过"}:
                    run.status, run.error, run.ended_at = "已跳过", "前置空间聚类失败或取消；不重算或使用旧结果。", _now()
                    self.updated.emit(spec.key, run.status)
                    continue
            if self._cancelling:
                run.status, run.error, run.ended_at = "已取消", "用户取消", _now()
                self.updated.emit(spec.key, run.status)
                continue
            if spec.preflight_error:
                run.status, run.error, run.ended_at = "已跳过", spec.preflight_error, _now()
                self.updated.emit(spec.key, run.status)
                continue
            work = spec.run
            if spec.prerequisite is not None:
                upstream = session.runs[spec.prerequisite.key]
                if upstream.status != "已完成" or upstream.result is None or spec.consume is None:
                    run.status, run.error, run.ended_at = "已跳过", "前置空间聚类分析未成功；不重算或使用旧结果。", _now()
                    self.updated.emit(spec.key, run.status)
                    continue
                work = partial(spec.consume, upstream.result)
            run.status, run.started_at = "运行中", _now()
            self.updated.emit(spec.key, run.status)
            task = CancellableTask(work)
            self.task = task
            task.signals.result.connect(lambda value, module=spec.key: self._complete(module, value))
            task.signals.error.connect(lambda message, trace, module=spec.key: self._error(module, message, trace))
            task.signals.cancelled.connect(lambda module=spec.key: self._cancelled(module))
            task.signals.finished.connect(self._task_finished)
            self.task_runner.pool.start(task)
            return
        session.ended_at = _now()
        self.finished.emit(session)

    def _complete(self, module_id: str, value: object) -> None:
        if self.session is None:
            return
        result, artifacts = cast(tuple[object, list[ExportArtifact]], value)
        run = self.session.runs[module_id]
        run.result, run.artifacts = result, artifacts
        run.status, run.ended_at = "已完成", _now()
        self.updated.emit(module_id, run.status)

    def _error(self, module_id: str, message: str, trace: str) -> None:
        if self.session is None:
            return
        run = self.session.runs[module_id]
        run.error_type = trace.splitlines()[-1].split(":", 1)[0] if trace else "Exception"
        run.status, run.error, run.ended_at = "失败", message, _now()
        self.updated.emit(module_id, run.status)

    def _cancelled(self, module_id: str) -> None:
        if self.session is None:
            return
        run = self.session.runs[module_id]
        run.status, run.error, run.ended_at = "已取消", "用户取消", _now()
        self.updated.emit(module_id, run.status)

    def _task_finished(self) -> None:
        self.task = None
        self._advance()
