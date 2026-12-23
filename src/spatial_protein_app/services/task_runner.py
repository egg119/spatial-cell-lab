"""Cancelable QRunnable wrapper that keeps numerical work outside the Qt main thread."""

from __future__ import annotations

from collections.abc import Callable
from threading import Event
from traceback import format_exc
from typing import Any

from PySide6.QtCore import QCoreApplication, QObject, QRunnable, QThreadPool, Signal


class TaskSignals(QObject):
    """Signals emitted by a background analysis task."""

    progress = Signal(int, str)
    result = Signal(object)
    error = Signal(str, str)
    cancelled = Signal()
    finished = Signal()


TaskFunction = Callable[[Event, Callable[[int, str], None]], Any]


class CancellableTask(QRunnable):
    """Run a Python callable in Qt's global thread pool with cooperative cancellation."""

    def __init__(self, function: TaskFunction) -> None:
        super().__init__()
        self.function = function
        self.cancel_event = Event()
        # Callers may drop a cancelled/stale task before QRunnable returns.
        # Keep its GUI-affine signal sender alive independently of that Python
        # wrapper; otherwise AutoDelete can destroy it on the pool thread and
        # discard queued callbacks. Finish cleanup through its own event loop.
        self.signals = TaskSignals(QCoreApplication.instance())
        self.signals.finished.connect(self.signals.deleteLater)
        self.setAutoDelete(True)

    def cancel(self) -> None:
        """Request cancellation; running library calls complete before the task can stop."""

        self.cancel_event.set()

    def run(self) -> None:
        """Execute work and serialize unexpected exceptions to the main-thread UI."""

        try:
            value = self.function(self.cancel_event, self._report_progress)
            if self.cancel_event.is_set():
                self.signals.cancelled.emit()
            else:
                self.signals.result.emit(value)
        except Exception as error:  # Sent to the UI and logged by its owning service.
            if self.cancel_event.is_set():
                self.signals.cancelled.emit()
            else:
                self.signals.error.emit(str(error), format_exc())
        finally:
            self.signals.finished.emit()

    def _report_progress(self, percent: int, message: str) -> None:
        """Emit a bounded progress update for UI presentation."""

        self.signals.progress.emit(max(0, min(100, percent)), message)


class TaskRunner(QObject):
    """Small Qt-thread-pool facade retained by the GUI instead of embedding threads in views."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.pool = QThreadPool.globalInstance()

    def submit(self, function: TaskFunction) -> CancellableTask:
        """Start work immediately and return its cancel handle/signals."""

        task = CancellableTask(function)
        self.pool.start(task)
        return task
