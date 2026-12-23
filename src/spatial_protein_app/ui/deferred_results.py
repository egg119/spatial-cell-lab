"""Presentation retention; never a scientific Result cache or a Qt reparenting layer."""

from PySide6.QtCore import QObject
from PySide6.QtWidgets import QAbstractButton, QAbstractSpinBox, QComboBox, QLabel, QLineEdit, QVBoxLayout, QWidget

from spatial_protein_app.ui.widgets.population_multiselect import PopulationMultiSelect


class DeferredResultDisplay(QObject):
    """Keep the last completed artists while controllers invalidate their data."""

    def __init__(self, owner, flow=None, invalidate=None):
        super().__init__(owner)
        self.owner, self.flow, self.invalidate_callback = owner, flow, invalidate
        if flow is not None:
            flow.deferred_state = self
        self.has_display = self.retaining = False
        self._input = None
        self.flow_allowed = lambda: True
        self.banner = QLabel("参数已修改，当前图为上次运行结果；点击确认后更新。", owner)
        self.banner.setObjectName("pendingResultBanner")
        self.banner.setWordWrap(True)
        self.banner.setStyleSheet("background:#FFF6DF; color:#765100; padding:9px; border-radius:5px;")
        layout = owner.layout()
        if isinstance(layout, QVBoxLayout):
            status_index = layout.indexOf(getattr(owner, "status", None)) if hasattr(owner, "status") else -1
            layout.insertWidget(status_index + 1 if status_index >= 0 else 0, self.banner)
        self.banner.hide()
        owner.deferred_display = self
        owner.result_ready.connect(self.completed)

    def input_key(self):
        dataset = getattr(self.owner, "dataset", None)
        if dataset is None:
            return None
        # Reuse the existing full-input guard (coordinates, IDs, metadata, ROI
        # holes). Identity also distinguishes re-importing identical contents.
        from spatial_protein_app.ui.neighborhood_interaction_panel import input_token
        return id(dataset), input_token(dataset), repr(dataset.expression_columns), repr(dataset.metadata)

    def completed(self, _result):
        if getattr(self.owner, "_ui_disposed", False):
            return
        self.has_display = True
        self.retaining = False
        self._input = self.input_key()
        self.banner.hide()

    def reset(self):
        self.has_display = self.retaining = False
        self._input = None
        self.banner.hide()
        if self.flow is not None:
            self.flow.hide()

    def clear_required(self):
        if self.has_display and self._input == self.input_key():
            self.retaining = True
            self.banner.setVisible(self.flow_allowed())
            return False
        self.reset()
        return True

    def invalidated(self):
        if self.flow is not None:
            if self.retaining and self.flow_allowed():
                self.flow.show()
            else:
                self.flow.hide()

    def parameter_changed(self, *_args):
        if not getattr(self.owner, "_applying_result", False) and self.invalidate_callback is not None:
            self.invalidate_callback()

    def watch(self, *controls):
        for widget in controls:
            if isinstance(widget, PopulationMultiSelect):
                widget.itemChanged.connect(self.parameter_changed)
            elif isinstance(widget, QComboBox):
                widget.currentIndexChanged.connect(self.parameter_changed)
            elif isinstance(widget, QAbstractSpinBox):
                widget.valueChanged.connect(self.parameter_changed)
            elif isinstance(widget, QLineEdit):
                widget.textChanged.connect(self.parameter_changed)
            elif isinstance(widget, QAbstractButton):
                widget.toggled.connect(self.parameter_changed)


def clear_result_display(owner):
    """Called by existing invalidation methods *before* clearing any artists."""
    state = getattr(owner, "deferred_display", None)
    return state.clear_required() if state is not None else True


def reset_result_display(owner):
    """Dataset replacement is a hard boundary, even for identical new data."""
    state = getattr(owner, "deferred_display", None)
    if state is not None:
        state.reset()


def result_input_key(owner):
    state = getattr(owner, "deferred_display", None)
    return state.input_key() if state is not None else None


def validate_result_input(owner, frozen=None):
    """Reject in-place data edits at completion/export, not just re-imports."""
    state = getattr(owner, "deferred_display", None)
    if state is None:
        return True  # Legacy controllers retain their original contracts.
    expected = frozen if frozen is not None else state._input
    if expected is not None and expected == state.input_key():
        return True
    if state.invalidate_callback is not None:
        state.invalidate_callback()
    owner.status.setText("数据内容已改变，旧结果已清除；请重新确认运行。")
    return False


def defer_parameter_redraw(owner):
    """A parameter signal is a draft; internal completion/redraw calls are not."""
    state = getattr(owner, "deferred_display", None)
    sender = owner.sender()
    if getattr(owner, "_applying_result", False):
        return False
    if state is not None and isinstance(sender, (QAbstractButton, QAbstractSpinBox, QComboBox, PopulationMultiSelect)):
        if state.invalidate_callback is not None:
            state.invalidate_callback()
        return True
    return False


class ResultModeFlow(QWidget):
    """Native construction of complete mode pages, with one last-result flow.

    Unlike a stack, changing the draft mode may reveal new parameters without
    hiding the last completed result. No child is extracted from an old panel.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pages, self.parameters, self.flows = [], [], []
        self.current_index, self.display_index = 0, None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

    def addWidget(self, page):
        self.pages.append(page)
        self.layout().addWidget(page)

    def configure(self, parameters, flows):
        self.parameters, self.flows = parameters, flows
        self._apply()

    def setCurrentIndex(self, index):
        self.current_index = index
        self._apply()

    def currentIndex(self):
        return self.current_index

    def accepted(self, index):
        self.display_index = index
        self._apply()

    def reset(self):
        self.display_index = None
        self._apply()

    def _apply(self):
        if not self.flows:
            return
        for index, (page, parameter, flow) in enumerate(zip(self.pages, self.parameters, self.flows, strict=True)):
            page.setVisible(index in (self.current_index, self.display_index))
            parameter.setVisible(index == self.current_index)
            if index == self.display_index:
                flow.show()
            else:
                flow.hide()  # Cancel ResultFlow's owned pending show timer too.
            state = getattr(flow, "deferred_state", None)
            if state is not None:
                state.banner.setVisible(state.retaining and index == self.display_index)
