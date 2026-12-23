"""TR-Spa-style shell composed from the existing formal analysis controllers."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from spatial_protein_app.ui.deferred_results import DeferredResultDisplay
from spatial_protein_app.ui.export_dialog import ExportCoordinator
from spatial_protein_app.ui.lifecycle import retire_task
from spatial_protein_app.ui.widgets.trspa_layout import (
    AnalysisCard,
    ContentScroll,
    ResultFlow,
    expand_nested_scroll,
    hover_figures,
    replace_result_tabs,
)

STYLE = """
QWidget#trspaWorkspace {background:white; color:#262D38; font-size:13px;}
QWidget#sidebar {background:#F0F2F6;}
QWidget#contentBody {background:white;}
QToolButton#sidebarToggle {background:#E5E8EF; border:0; border-radius:6px; padding:6px;}
QFrame#analysisCard {background:white; border:1px solid #E0E4EC; border-radius:8px;}
QToolButton#functionDetails {color:#0674AE; border:0; background:transparent; text-decoration:underline;}
QWidget#trspaWorkspace QGroupBox {border:0; margin:0; padding:0;}
QWidget#trspaWorkspace QComboBox, QWidget#trspaWorkspace QAbstractSpinBox,
QWidget#trspaWorkspace QLineEdit {background:#F0F2F6; border:1px solid #EDF0F4; border-radius:5px; min-height:28px; padding:3px 7px;}
QWidget#trspaWorkspace QPushButton {border:1px solid #D5DAE1; border-radius:5px; background:white; padding:7px 12px;}
QWidget#trspaWorkspace QPushButton#confirmButton {background:#FF4B4B; border-color:#FF4B4B; color:white;}
QWidget#trspaWorkspace QPushButton:disabled {color:#9BA4AF; border-color:#E7E9ED; background:#FAFBFC;}
QWidget#trspaWorkspace QPushButton#navButton {text-align:left; padding:8px 12px; border:0; border-radius:7px; background:transparent;}
QWidget#trspaWorkspace QPushButton#navButton:checked {background:#DDE1E8; font-weight:600;}
QWidget#trspaWorkspace QPushButton#cardHeader {text-align:left; border:0; background:white; font-weight:600; padding:8px 0;}
QLabel#successBanner {background:#E6F8EC; color:#287B50; border-radius:6px; padding:14px;}
QWidget#trspaWorkspace QPushButton#uploadBox {background:#F0F2F6; border:0; border-radius:8px; text-align:left;}
QWidget#trspaWorkspace QPushButton#browseFiles {color:#FF4B4B; border-color:#FF4B4B; background:white;}
QLabel#pageTitle {font-size:30px; font-weight:650;}
QLabel#metricValue {font-size:25px;}
"""




@dataclass
class CardBinding:
    key: str
    card: AnalysisCard
    controller: QWidget
    page: int
    export_button: QPushButton
    export_callback: object
    dirty: bool = False
    bound: bool = False


class CurrentCSVDialog(QDialog):
    """Only current completed results are eligible; never runs missing analyses."""

    def __init__(self, bindings: list[CardBinding], parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("批量导出当前分析结果（数据与结果图）")
        self.resize(540, 580)
        root = QVBoxLayout(self)
        note = QLabel("导出当前已完成且有效的结果图、数据表与参数文件（PNG / SVG / CSV / JSON 等）。"
                      "未运行、已失效或运行中的功能不参与导出。")
        note.setWordWrap(True)
        root.addWidget(note)
        actions = QHBoxLayout()
        self.select_all = QPushButton("全选可导出项")
        self.clear = QPushButton("取消全选")
        actions.addWidget(self.select_all)
        actions.addWidget(self.clear)
        root.addLayout(actions)
        self.choices: dict[str, QCheckBox] = {}
        for binding in bindings:
            active = binding.controller
            if binding.key == "spatial_colocalization" and active.analysis_mode.currentData() == "protein":
                active = active.protein_panel
            available = binding.export_button.isEnabled() and getattr(active, "task", None) is None
            label = binding.card.title + (" · 可导出" if available else " · 未运行或结果已失效")
            choice = QCheckBox(label)
            choice.setEnabled(available)
            choice.setChecked(available)
            self.choices[binding.key] = choice
            root.addWidget(choice)
        self.select_all.clicked.connect(lambda: self._check(True))
        self.clear.clicked.connect(lambda: self._check(False))
        root.addStretch(1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.next_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.next_button.setText("选择导出文件和目录…")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        for choice in self.choices.values():
            choice.toggled.connect(self._update_ok)
        self._update_ok()

    def _update_ok(self) -> None:
        self.next_button.setEnabled(bool(self.selected_keys()))

    def _check(self, checked: bool) -> None:
        for choice in self.choices.values():
            if choice.isEnabled():
                choice.setChecked(checked)

    def selected_keys(self) -> set[str]:
        return {key for key, choice in self.choices.items() if choice.isEnabled() and choice.isChecked()}


class TRSpaWorkspace(QWidget):
    """Three navigation entries and thirteen expandable analysis cards."""

    push_to_slide = Signal(str,object)

    def __init__(self, window) -> None:
        super().__init__(window)
        self.window_controller = window
        self.setObjectName("trspaWorkspace")
        self.setStyleSheet(STYLE)
        self.bindings: list[CardBinding] = []
        self.pending_dataset = None
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self.sidebar = QWidget()
        self.sidebar.setObjectName("sidebar")
        self.sidebar.setFixedWidth(214)
        sidebar_layout = QVBoxLayout(self.sidebar)
        sidebar_layout.setContentsMargins(12, 14, 12, 12)
        collapse = QToolButton()
        collapse.setObjectName("sidebarToggle")
        collapse.setText("<")
        collapse.setToolTip("收起侧边栏")
        sidebar_layout.addWidget(collapse, 0, Qt.AlignmentFlag.AlignRight)
        self.navigation: list[QPushButton] = []
        nav_group = QButtonGroup(self)
        nav_group.setExclusive(True)
        for index, title in enumerate(("开始", "细胞-细胞分析", "邻域分析")):
            button = QPushButton(title)
            button.setObjectName("navButton")
            button.setCheckable(True)
            nav_group.addButton(button, index)
            sidebar_layout.addWidget(button)
            button.clicked.connect(lambda _checked=False, page=index: self.show_page(page))
            self.navigation.append(button)
        sidebar_layout.addStretch(1)
        root.addWidget(self.sidebar)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        self.expand = QToolButton()
        self.expand.setObjectName("sidebarToggle")
        self.expand.setText(">")
        self.expand.setToolTip("展开侧边栏")
        self.expand.hide()
        right_layout.addWidget(self.expand, 0, Qt.AlignmentFlag.AlignLeft)
        self.scope_banner = QWidget(right)
        self.scope_banner.setObjectName("analysisScope")
        self.scope_banner.setStyleSheet(
            "QWidget#analysisScope{background:#fff4bf;border-bottom:1px solid #e5c355;}"
            "QLabel#analysisScopeText{color:#604100;font-weight:600;}"
        )
        scope_row = QHBoxLayout(self.scope_banner)
        scope_row.setContentsMargins(16,8,14,8)
        self.scope_text = QLabel(self.scope_banner)
        self.scope_text.setObjectName("analysisScopeText")
        self.scope_text.setTextFormat(Qt.TextFormat.PlainText)
        self.scope_text.setWordWrap(True)
        self.scope_switch = QPushButton(self.scope_banner)
        self.source_switch = QPushButton(self.scope_banner)
        self.source_switch.hide()
        scope_row.addWidget(self.scope_text,1)
        scope_row.addWidget(self.scope_switch)
        scope_row.addWidget(self.source_switch)
        right_layout.addWidget(self.scope_banner)
        self.scope_banner.hide()
        self.pages = QStackedWidget()
        self.scrolls = [ContentScroll() for _ in range(3)]
        for scroll in self.scrolls:
            self.pages.addWidget(scroll)
        right_layout.addWidget(self.pages)
        root.addWidget(right, 1)
        collapse.clicked.connect(lambda: self.set_sidebar_expanded(False))
        self.expand.clicked.connect(lambda: self.set_sidebar_expanded(True))
        self.collapse = collapse
        self.csv_export = ExportCoordinator(window.runner, self)
        self.csv_export.status_changed.connect(window.statusBar().showMessage)
        self._build_start()
        self.show_page(0)

    def set_sidebar_expanded(self, expanded: bool) -> None:
        self.sidebar.setVisible(expanded)
        self.expand.setVisible(not expanded)

    def show_analysis_scope(self,text="",*,suspended=False,blocked=False,can_switch=True):
        self.scope_banner.setVisible(bool(text))
        self.scope_text.setText(text)
        self.scope_switch.setText("恢复为黄色选中区域" if suspended else "切换为全切片分析")
        self.scope_switch.setVisible(bool(text) and can_switch)
        for scroll in self.scrolls[1:]:
            scroll.setEnabled(not blocked)
        self.csv_button.setEnabled(not blocked)

    def close_result_viewers(self):
        from spatial_protein_app.ui.export_dialog import ExportResultsDialog
        from spatial_protein_app.ui.figure_viewer import OpenFigureButton

        for dialog in self.window_controller.findChildren(QDialog):
            if isinstance(dialog,(CurrentCSVDialog,ExportResultsDialog)) and dialog.isVisible():
                dialog.reject()
        for button in self.findChildren(OpenFigureButton):
            for viewer in tuple(button.open_viewers):
                viewer.close()

    def dispose(self) -> None:
        """Detach presentation callbacks before Qt destroys the widget tree."""
        if getattr(self, "_disposed", False):
            return
        self._disposed = True
        if not self.window_controller._cards_ready:
            return
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

        from spatial_protein_app.ui.figure_viewer import OpenFigureButton

        for button in self.findChildren(OpenFigureButton):
            if hasattr(button, "hover_action"):
                button.hover_action.dispose()
            for viewer in button.open_viewers:
                viewer.close()
        for scroll in self.findChildren(QScrollArea):
            if hasattr(scroll, "minimum_follower") and scroll.widget() is not None:
                scroll.widget().removeEventFilter(scroll.minimum_follower)
        for scroll in self.scrolls:
            for widget in scroll.findChildren(QWidget):
                widget.removeEventFilter(scroll.guard)
        for binding in self.bindings:
            panel = binding.controller
            if hasattr(panel, "card_busy_controls"):
                panel.cancel_button.removeEventFilter(panel.card_busy_controls)
            if hasattr(binding.card, "action_mirror"):
                for source in binding.card.action_mirror.sources:
                    source.removeEventFilter(binding.card.action_mirror)
        for timer in self.window_controller.findChildren(QTimer):
            timer.stop()
        for canvas in self.window_controller.findChildren(FigureCanvasQTAgg):
            canvas._draw_pending = False

    def show_page(self, index: int) -> None:
        if index:
            self.window_controller.ensure_cards()
            if self.window_controller.lazy:
                for binding in self.bindings:
                    if binding.page == index and binding.card.toggle.isChecked():
                        self.bind_dataset(binding)
        self.pages.setCurrentIndex(index)
        self.navigation[index].setChecked(True)

    def show_card(self, key: str) -> None:
        self.window_controller.ensure_cards()
        binding = next(item for item in self.bindings if item.key == key)
        self.show_page(binding.page)
        binding.card.set_expanded(True)
        self.bind_dataset(binding)
        self.scrolls[binding.page].ensureWidgetVisible(binding.card.toggle, 0, 20)

    def _build_start(self) -> None:
        window = self.window_controller
        layout = self.scrolls[0].body.layout()
        title = QLabel("📁 空间分析文件上传")
        title.setObjectName("pageTitle")
        layout.addWidget(title)
        layout.addWidget(QLabel("选择单个文件"))
        upload = QPushButton()
        upload.setObjectName("uploadBox")
        upload.setMinimumHeight(84)
        row = QHBoxLayout(upload)
        icon = QLabel("☁")
        icon.setStyleSheet("font-size:30px; color:#9DA6B3;")
        row.addWidget(icon)
        words = QLabel("Drag and drop file here\nCSV / Excel · 可在导入向导中添加 GeoJSON")
        words.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        row.addWidget(words, 1)
        browse = QPushButton("Browse files")
        browse.setObjectName("browseFiles")
        row.addWidget(browse)
        browse.clicked.connect(window.open_import)
        upload.clicked.connect(window.open_import)
        window.import_page_button = browse
        self.upload_box = upload
        layout.addWidget(upload)
        self.upload_success = QLabel("文件上传成功！")
        self.upload_success.setObjectName("successBanner")
        self.upload_success.hide()
        layout.addWidget(self.upload_success)
        self.extraction_note = QLabel()
        self.extraction_note.setWordWrap(True)
        self.extraction_note.hide()
        layout.addWidget(self.extraction_note)
        self.extraction_progress = QProgressBar()
        self.extraction_progress.setMaximumHeight(9)
        self.extraction_progress.setTextVisible(False)
        self.extraction_progress.hide()
        layout.addWidget(self.extraction_progress)
        precheck = QLabel("数据预检")
        precheck.setStyleSheet("font-size:22px; font-weight:600; margin-top:22px;")
        layout.addWidget(precheck)
        metrics = QHBoxLayout()
        self.metrics: dict[str, QLabel] = {}
        for key, label in (("cells", "细胞数"), ("types", "细胞类型"), ("missing", "坐标空值行")):
            column = QVBoxLayout()
            column.addWidget(QLabel(label))
            value = QLabel("—")
            value.setObjectName("metricValue")
            column.addWidget(value)
            metrics.addLayout(column, 1)
            self.metrics[key] = value
        layout.addLayout(metrics)
        self.precheck_success = QLabel("请先导入数据。")
        self.precheck_success.setObjectName("successBanner")
        self.precheck_success.hide()
        layout.addWidget(self.precheck_success)
        self.csv_button = QPushButton("批量导出当前分析结果（数据与结果图）")
        self.csv_button.clicked.connect(self.export_current_csv)
        layout.addWidget(self.csv_button, 0, Qt.AlignmentFlag.AlignLeft)
        preview = self.preview_toggle = QToolButton()
        preview.setText("查看导入数据与字段预览")
        preview.setCheckable(True)
        layout.addWidget(preview)
        self.preview = QWidget()
        preview_layout = QVBoxLayout(self.preview)
        preview_layout.addWidget(window.data_preview_summary)
        window.data_table.setMinimumHeight(300)
        window.data_table.setMaximumHeight(400)
        preview_layout.addWidget(window.data_table)
        layout.addWidget(self.preview)
        self.preview.hide()
        preview.toggled.connect(self.preview.setVisible)
        preview.toggled.connect(lambda shown:window.populate_preview() if shown else None)

    def update_dataset(self, dataset) -> None:
        if dataset is None:
            self.upload_success.hide()
            self.precheck_success.hide()
            for metric in self.metrics.values():
                metric.setText("—")
            return
        self.upload_success.setText("已自动导入选中区域数据！" if dataset.metadata.get("auto_extracted_from_slide")
                                    else "文件上传成功！")
        self.upload_success.show()
        self.metrics["cells"].setText(f"{len(dataset.frame):,}")
        field = dataset.field_mapping.get("classification_raw")
        types = dataset.frame[field].nunique(dropna=True) if field in dataset.frame else 0
        self.metrics["types"].setText(str(types))
        report = dataset.validation_report
        self.metrics["missing"].setText(str(report.total_rows - report.valid_coordinate_rows))
        self.metrics["missing"].setToolTip("原始导入表中无效或缺失坐标的行数；不把过滤后的行数当作原始行数。")
        self.precheck_success.setText("基础字段检查通过。" if report.is_valid else "基础字段检查未通过，请检查导入报告。")
        self.precheck_success.setVisible(True)

    def show_extraction(self,message="",percent=None):
        self.extraction_note.setText(message)
        self.extraction_note.setVisible(bool(message))
        self.extraction_progress.setVisible(percent is not None)
        if percent is not None:
            self.extraction_progress.setValue(percent)

    def queue_dataset(self,dataset):
        """Revoke old results immediately, populate controls only for open cards."""
        self.pending_dataset = dataset
        for b in self.bindings:
            b.dirty = True
            panel = b.controller
            panel._dataset_dirty = True
            owners = [panel, panel.protein_panel] if b.key == "spatial_colocalization" else [panel]
            for owner in owners:
                task = getattr(owner,"task",None)
                if task is not None:
                    retire_task(task)
                    owner.task = None
                display = getattr(owner,"deferred_display",None)
                if display is not None:
                    display.reset()
                    if b.bound and display.invalidate_callback is not None:
                        display.invalidate_callback()
                owner.dataset = None
            b.bound = False
            b.sync_actions()
        self.image_overlay_panel.registry.set_dataset(dataset)
        for binding in self.bindings:
            if binding.page == self.pages.currentIndex() and binding.card.toggle.isChecked():
                self.bind_dataset(binding)

    def bind_dataset(self,binding):
        if not self.window_controller.lazy or not binding.dirty or self.pending_dataset is None:
            return
        panel = binding.controller
        if binding.key in ("connections","hop","ripley"):
            panel.set_dataset(self.pending_dataset,bind_children=False)
        elif binding.key == "image_overlay":
            panel.set_dataset(self.pending_dataset,reset_registry=False)
        else:
            panel.set_dataset(self.pending_dataset)
        panel._dataset_dirty = binding.dirty = False
        binding.bound = True
        binding.sync_actions()

    def _mount_card(self, key, card, panel, page):
        # The complete Panel is born under its final card. No hidden tab or
        # controller ever owns and subsequently donates its visible children.
        panel.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        card.content.layout().addWidget(panel)
        save = QPushButton("保存数据", card.content)
        run = QPushButton("确认", card.content)
        run.setObjectName("confirmButton")
        card.actions.addWidget(save)
        card.actions.addWidget(run)
        owners = [panel]
        if key == "spatial_colocalization":
            owners.append(panel.protein_panel)
        def active():
            return panel.protein_panel if key == "spatial_colocalization" and panel.analysis_mode.currentData() == "protein" else panel
        def save_source(owner):
            return getattr(owner, "formal_export_button", None) or owner.export_button
        def sync():
            owner = active()
            clean = not getattr(panel,"_dataset_dirty",False)
            run.setEnabled(clean and owner.run_button.isEnabled())
            save.setEnabled(clean and save_source(owner).isEnabled())
            for target in owners:
                if hasattr(target, "cancel_button"):
                    target.cancel_button.setVisible(target.cancel_button.isEnabled())
                    if hasattr(target, "progress"):
                        target.progress.setVisible(target.cancel_button.isEnabled())
        class ActionMirror(QObject):
            def eventFilter(self, watched, event):
                if event.type() in (QEvent.Type.EnabledChange, QEvent.Type.Show):
                    sync()
                return False
        mirror = ActionMirror(card)
        mirror.sources = []
        for owner in owners:
            for source in (owner.run_button, save_source(owner)):
                source.hide()
                source.installEventFilter(mirror)
                mirror.sources.append(source)
            if hasattr(owner, "cancel_button"):
                owner.cancel_button.setText("取消")
                owner.cancel_button.setMaximumWidth(80)
                owner.cancel_button.installEventFilter(mirror)
                mirror.sources.append(owner.cancel_button)
            if hasattr(owner, "progress"):
                owner.progress.setMaximumHeight(5)
                owner.progress.setTextVisible(False)
            # Give compatibility-only controls/models a Qt owner as well.
            for value in vars(owner).values():
                if isinstance(value, QObject) and value.parent() is None:
                    value.setParent(owner)
                    if isinstance(value, QWidget):
                        value.hide()
            flow = getattr(owner, "results_tabs", None) or getattr(owner, "tabs", None)
            if key in {"connections", "hop"}:
                invalidate = owner._invalidate_connections
            elif key == "nearest_neighbor":
                invalidate = owner._invalidate_multi_selection
            elif key == "protein_expression":
                invalidate = owner._invalidate_selection
            else:
                invalidate = getattr(owner, "invalidate_parameters", None) or owner.invalidate
            state = DeferredResultDisplay(owner, flow if isinstance(flow, ResultFlow) else None, invalidate)
            if isinstance(flow, ResultFlow):
                flow.hide()
                owner.result_ready.connect(flow.show_result)
                if hasattr(owner, "result_invalidated"):
                    owner.result_invalidated.connect(state.invalidated)
            if key == "ripley":
                state.watch(owner.sample, owner.phenotype_source, owner.population, owner.target_population,
                    owner.dimensions, owner.maximum_distance, owner.search_step, owner.marker_size,
                    owner.beginning_distance, owner.distance_steps)
            elif key == "tumor_immune_boundary":
                state.watch(owner.sample, owner.phenotype_source, owner.populations, owner.band_edges,
                            owner.tumor_region, owner.ecm_region, owner.tissue_region)
            elif key == "spatial_colocalization":
                if owner is panel:
                    state.watch(owner.analysis_region, owner.phenotype_source, owner.populations, owner.radius, owner.expansion)
                    state.flow_allowed = lambda: panel.mode_pages.display_index == 0
                else:
                    state.watch(owner.analysis_region, owner.features, owner.radius, owner.grid_spacing,
                                owner.spatial_proteins, owner.spatial_threshold)
                    state.flow_allowed = lambda: panel.mode_pages.display_index == 1
        run.clicked.connect(lambda: active().run_button.click())
        save.clicked.connect(lambda: save_source(active()).click())
        if len(owners) > 1:
            panel.analysis_mode.currentIndexChanged.connect(sync)
        card.action_mirror = mirror
        sync()
        export_name = {"nearest_neighbor": "export_result", "protein_expression": "export"}.get(key, "export_results")
        binding = CardBinding(key, card, panel, page, save, lambda: getattr(active(), export_name)())
        binding.sync_actions = sync
        card.toggle.toggled.connect(lambda opened:self.bind_dataset(binding) if opened else None)
        self.bindings.append(binding)
        self.scrolls[page].protect(panel)
        hover_figures(panel)
        return panel

    def _build_cards(self) -> None:
        from spatial_protein_app.ui.cell_density_panel import CellDensityPanel
        from spatial_protein_app.ui.colocalization_panel import ColocalizationPanel
        from spatial_protein_app.ui.cpcf_panel import CPCFPanel
        from spatial_protein_app.ui.grid_cooccurrence_panel import GridCooccurrencePanel
        from spatial_protein_app.ui.heatmap_panel import HeatmapPanel
        from spatial_protein_app.ui.image_overlay_panel import ImageOverlayPanel
        from spatial_protein_app.ui.interaction_network_panel import InteractionNetworkPanel
        from spatial_protein_app.ui.local_association_panel import LocalAssociationPanel
        from spatial_protein_app.ui.neighborhood_interaction_panel import NeighborhoodInteractionPanel
        from spatial_protein_app.ui.point_pattern_panel import PointPatternPanel
        from spatial_protein_app.ui.spatial_analysis_panel import NearestNeighborPanel, SpatialAnalysisRouter
        from spatial_protein_app.ui.spatial_colocalization_panel import SpatialColocalizationIndexPanel
        from spatial_protein_app.ui.tumor_boundary_panel import TumorImmuneBoundaryPanel
        window, runner = self.window_controller, self.window_controller.runner
        # Construct card placeholders in display order; create cross-references
        # afterwards. Panels are never moved between them.
        definitions = [
            ("connections", "细胞连接分析图", 1),
            ("cpcf", "细胞类型之间的交叉对相关函数计算", 1),
            ("nearest_neighbor", "细胞最小距离计算", 1),
            ("local_pair_mixing", "细胞间的拓扑相关性分析图", 1),
            ("protein_expression", "蛋白表达可视化", 1),
            ("cell_density", "细胞密度热图", 1),
            ("grid_cooccurrence", "样方相关性分析", 2),
            ("ripley", "计算Ripley's K 函数", 2),
            ("hop", "k-hop 邻接分析", 2),
            ("kmeans", "邻域聚类", 2),
            ("interaction_network", "邻域邻接分析", 2),
            ("tumor_immune_boundary", "肿瘤-免疫边界分析", 2),
            ("spatial_colocalization", "空间共定位指数", 2),
            ("image_overlay", "图像叠加映射", 2),
        ]
        # Use a stable per-card parent before invoking any Panel constructor.
        cards = {}
        for key, title, page in definitions:
            card = AnalysisCard(title, "", self.scrolls[page].body)
            self.scrolls[page].body.layout().addWidget(card)
            cards[key] = card
        panels = {}
        def build(key, cls, description, **kwargs):
            card = cards[key]
            panel = cls(runner, card.content, **kwargs)
            panels[key] = panel
            card.explanation.setText(description)
            return panel
        grid = build("grid_cooccurrence", GridCooccurrencePanel, "沿用固定位置随机标签零模型及解析矩。", card_native=True)
        local = build("local_pair_mixing", LocalAssociationPanel, "保留原局部关联定义、支持区与红蓝增强开关。", card_native=True)
        cpcf = build("cpcf", CPCFPanel, "完整 Self / 有向 Cross 配对；采用已验证的可见环带校正。", card_native=True)
        connections = build("connections", ColocalizationPanel, "现有 Delaunay / KNN 无向图；图连接不等于膜接触。",
                            card_native=True, grid_panel=grid)
        point = build("ripley", PointPatternPanel, "原二维 Self / Cross-K 与严格距离 <r；保留3D兼容。",
                      method_panels=(local, cpcf))
        build("nearest_neighbor", NearestNeighborPanel, "各来源 A 独立计算到同一 B 的最近距离，样本不混合。", card_native=True)
        build("protein_expression", HeatmapPanel, "每个蛋白独立沿用点图或网格聚合，不合并成新指标。", card_native=True)
        build("cell_density", CellDensityPanel, "真实 Gaussian KDE；网格步长不是带宽，各图独立数值色阶。", card_native=True)
        hop = build("hop", ColocalizationPanel,
            "累计≤h跳的平均邻居数，每中心类型一图；排除类别不建图/统计。KNN为无向union、建图邻居数固定10，"
            "与hop k不同；精确h跳与累计原始数据仍保留CSV。", card_native=True, hop_native=True)
        build("kmeans", NeighborhoodInteractionPanel, "保留七项参数及固定 Delaunay / No ROI；唯一聚类计算入口。", card_native=True)
        network = build("interaction_network", InteractionNetworkPanel, "消费当前有效聚类 Result，不重新拟合。")
        network.prerequisite_text = "分析生成的邻域的邻接情况，需要先进行邻域聚类才能进行。"
        network.layout().itemAt(0).widget().setText(network.prerequisite_text)
        build("tumor_immune_boundary", TumorImmuneBoundaryPanel, "使用真实导入区域及原距离分带定义。", card_native=True)
        build("spatial_colocalization", SpatialColocalizationIndexPanel, "保留细胞与蛋白邻域富集两种模式及其原单位。", card_native=True)
        self.image_overlay_panel = build("image_overlay", ImageOverlayPanel,
            "将已完成的细胞或邻域空间分析结果叠加映射到导入的组织底图上，支持局部区域自动聚焦与独立窗口缩放查看。")
        # Complete each already-owned card without relocating a single widget.
        for key, _title, page in definitions:
            card, panel = cards[key], panels[key]
            # _mount_card adds action proxies; it does not adopt an old Panel.
            self._mount_card(key, card, panel, page)
        connections.export_section, hop.export_section = "connections", "hop"
        connections.results_tabs.setTabVisible(9, False)
        for index in (6, 7, 8):
            hop.results_tabs.setTabVisible(index, False)
        for panel, attribute, order in (
            (panels["nearest_neighbor"], "results_tabs", [3,2,1,0]),
            (point, "results_tabs", [1,2,3,0]),
            (panels["tumor_immune_boundary"], "results_tabs", [1,2,3,4,0]),
            (panels["spatial_colocalization"], "results_tabs", [1,2,3,0]),
            (panels["spatial_colocalization"].protein_panel, "results_tabs", [1,2,3,0]),
        ):
            replace_result_tabs(panel, attribute, order=order)
        for panel in panels.values():
            for attribute in ("results_tabs", "tabs"):
                if isinstance(getattr(panel, attribute, None), ResultFlow):
                    replace_result_tabs(panel, attribute)
        for scroll in (connections.hop_scroll, hop.hop_scroll, cpcf.plot_scroll,
                       panels["cell_density"].plot_scroll, grid.matrix_scroll):
            expand_nested_scroll(scroll)
        window.heatmap_panel = panels["protein_expression"]
        window.kmeans_panel = panels["kmeans"]
        window.hop_panel = hop
        window.spatial_analysis_panel = SpatialAnalysisRouter(window, panels)
        self.image_overlay_panel.registry.connect_panels(panels)
        point.radius_note.hide()
        panels["spatial_colocalization"]._region_changed()

    def enable_slide_push(self) -> None:
        """Mount these actions only when there is a WSI receiver."""
        from spatial_protein_app.ui.overlay_sources import TITLES

        self.slide_push_buttons = {}
        registry = self.image_overlay_panel.registry
        for binding in self.bindings:
            key = binding.key
            if key not in TITLES or key == 'ripley':
                continue
            button = QPushButton('推送到切片热图层',binding.card.content)
            button.setEnabled(bool(registry.entries.get(key)))
            button.setObjectName('pushSlideHeatmap')
            button.clicked.connect(lambda _=False,k=key:self._push_completed_layer(k))
            binding.card.actions.insertWidget(0,button)
            self.slide_push_buttons[key] = button
        registry.changed.connect(self._sync_slide_push)

    def _sync_slide_push(self,changed):
        registry = self.image_overlay_panel.registry
        for key,button in self.slide_push_buttons.items():
            if not changed or key == changed:
                button.setEnabled(bool(registry.entries.get(key)))

    def _push_completed_layer(self,key):
        registry = self.image_overlay_panel.registry
        entries = [layer for layer in registry.entries.get(key,()) if registry.is_current(key,layer)]
        if not entries:
            self.slide_push_buttons[key].setEnabled(False)
            return
        layer = entries[0]
        if len(entries) > 1:
            labels = [f'{i+1}. {entry.title}' for i,entry in enumerate(entries)]
            selected,accepted = QInputDialog.getItem(self,'选择空间图层','仅列当前有效的空间图',labels,0,False)
            if not accepted:
                return
            layer = entries[labels.index(selected)]
        if registry.is_current(key,layer):
            self.push_to_slide.emit(key,layer)

    def export_current_csv(self) -> None:
        dialog = CurrentCSVDialog(self.bindings, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        artifacts = self.current_csv_artifacts(dialog.selected_keys())
        if not artifacts:
            self.window_controller.statusBar().showMessage("没有当前有效的结果可导出。")
            return
        dataset = self.window_controller.analysis_dataset
        folder = Path(dataset.source_path).parent / "exports" if dataset else Path.cwd() / "exports"
        self.csv_export.open(artifacts, default_prefix="current_results", default_folder=folder, chinese_batch=True)

    def current_csv_artifacts(self, keys: set[str]):
        """Legacy API name: collect ALL formal artifacts of current valid results."""
        artifacts = []
        for binding in self.bindings:
            if binding.key not in keys or not binding.export_button.isEnabled():
                continue
            panel = binding.controller
            if binding.key == "spatial_colocalization" and panel.analysis_mode.currentData() == "protein":
                panel = panel.protein_panel
            if getattr(panel, "task", None) is not None:
                continue
            prepared = panel.export_coordinator.collect(binding.export_callback)
            artifacts.extend(replace(artifact, id=f"{binding.key}__{artifact.id}", group_name=binding.card.title,
                subdirectory=f"{binding.key}/{artifact.subdirectory}" if artifact.subdirectory else binding.key,
                display_name=f"{binding.card.title} · {artifact.display_name}")
                for artifact in prepared)
        return artifacts
