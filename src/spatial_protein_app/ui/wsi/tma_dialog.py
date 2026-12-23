"""Interactive TMA preview in slide coordinates; no annotation writes until Create."""

from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from spatial_protein_app.services.task_runner import CancellableTask
from spatial_protein_app.ui.lifecycle import retire_task
from spatial_protein_app.ui.wsi.tma_table_dialog import TMAMeasurementsDialog
from spatial_protein_app.ui.wsi.wheel_guard import install_wheel_guard
from spatial_protein_app.wsi.tma import DIAMETERS, MISS, VALID, detect_tma_grid, export_tma_summary_csv, load_tma_map


class TMADialog(QDialog):
    def __init__(self, main):
        super().__init__(main, Qt.WindowType.Tool)
        self.main = main
        self.plan = self.task = self.gesture = None
        self.table_dialog = None
        self.thumbnail_reader_factory = None
        self.labels = {}
        self.preview = self.syncing = False
        self.setWindowTitle("TMA Function · 芯片分割")
        self.setFixedWidth(372)
        self.setStyleSheet("""
            QDialog { background:#20262f; color:#e9f1fa; }
            QLabel,QCheckBox { color:#e2e8f0; }
            QSpinBox,QDoubleSpinBox,QComboBox,QPushButton {
                background:#303a47; border:1px solid #485567; border-radius:4px; color:#f4f8ff; padding:4px;
            }
            QPushButton:hover { background:#435269; }
            QPushButton:disabled { color:#8190a4; }
            QPushButton#primary:enabled { background:#00735f; border:1px solid #1c9782; font-weight:bold; }
            QLabel#summary { color:#8aefd3; background:#172029; padding:7px; border-radius:4px; }
            QLabel#hint { color:#aebfd2; }
            QProgressBar { background:#151e28; border:none; }
            QProgressBar::chunk { background:#00e5a0; }
        """)
        root = QVBoxLayout(self)
        root.setSpacing(8)
        heading = QLabel("TMA Function · 芯片分割")
        heading.setStyleSheet("font-size:15px;font-weight:600;padding-bottom:3px;")
        root.addWidget(heading)

        def row(*widgets):
            layout = QHBoxLayout()
            for widget in widgets:
                layout.addWidget(widget)
            root.addLayout(layout)

        self.timer = QTimer(self, interval=250, singleShot=True)
        self.timer.timeout.connect(self.detect)
        self.auto = QCheckBox("自动")
        self.auto.setChecked(True)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 255)
        self.threshold = QSpinBox()
        self.threshold.setRange(0, 255)
        self.threshold.setValue(8)
        self.slider.setValue(8)
        self.threshold.valueChanged.connect(self.slider.setValue)
        self.slider.valueChanged.connect(self.threshold.setValue)
        self.threshold.valueChanged.connect(self.manual_threshold)
        self.auto.toggled.connect(self.threshold_changed)
        row(QLabel("组织阈值"), self.slider, self.threshold, self.auto)
        self.run = QPushButton("一键自动检测 TMA 阵列")
        self.run.setObjectName("primary")
        self.run.clicked.connect(self.detect)
        self.stop = QPushButton("取消")
        self.stop.clicked.connect(self.cancel)
        row(self.run, self.stop)
        self.progress = QProgressBar()
        self.progress.setFixedHeight(3)
        self.progress.setTextVisible(False)
        root.addWidget(self.progress)
        self.summary = QLabel("打开已校准切片，检测组织芯阵列。")
        self.summary.setObjectName("summary")
        self.summary.setWordWrap(True)
        self.summary.setMinimumHeight(50)
        root.addWidget(self.summary)
        self.fields = QWidget()
        grid = QGridLayout(self.fields)
        grid.setContentsMargins(0, 0, 0, 0)
        root.addWidget(self.fields)

        def number(title, r, c, low, high, default, precision=0):
            spin = QDoubleSpinBox() if precision else QSpinBox()
            if precision:
                spin.setDecimals(precision)
                spin.setSingleStep(.05 if precision == 3 else .1)
            spin.setRange(low, high)
            spin.setValue(default)
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(self.adjust_plan)
            grid.addWidget(QLabel(title), r, c)
            grid.addWidget(spin, r, c+1)
            return spin

        self.rows = number("行数", 0, 0, 1, 100, 1)
        self.cols = number("列数", 0, 2, 1, 100, 1)
        self.dy = number("行距 mm", 1, 0, .001, 1000, 2, 3)
        self.dx = number("列距 mm", 1, 2, .001, 1000, 2, 3)
        self.diameter = number("芯径 mm", 2, 0, .1, 10, 1.5, 3)
        self.angle = number("旋转 °", 2, 2, -180, 180, 0, 2)
        for column, size in enumerate(DIAMETERS):
            button = QPushButton(f"{size:.1f} mm")
            button.clicked.connect(lambda _=False, d=size: self.diameter.setValue(d))
            grid.addWidget(button, 3, column)
        self.origin = QComboBox()
        for title, code in zip(("左上", "右上", "左下", "右下"), ("TL", "TR", "BL", "BR"), strict=True):
            self.origin.addItem(title, code)
        self.origin.currentIndexChanged.connect(self.adjust_plan)
        self.flip_rows, self.flip_cols = QCheckBox("行翻转"), QCheckBox("列翻转")
        grid.addWidget(QLabel("编号起点"), 4, 0)
        for column, widget in enumerate((self.origin, self.flip_rows, self.flip_cols), 1):
            grid.addWidget(widget, 4, column)
        self.flip_rows.toggled.connect(self.adjust_plan)
        self.flip_cols.toggled.connect(self.adjust_plan)
        self.show_ids = QCheckBox("显示编号标签")
        self.show_ids.setChecked(True)
        self.show_ids.toggled.connect(lambda: main.view.viewport().update())
        self.valid_only = QCheckBox("仅生成有效芯（跳过 Miss）")
        self.valid_only.setChecked(True)
        row(self.show_ids, self.valid_only)
        root.addWidget(QLabel("拖动单芯调整位置，Shift + 拖动平移阵列。\n右键切换有效 / Miss。", objectName="hint"))
        self.mapping = QPushButton("导入芯片排布表 (Excel/CSV)…")
        self.mapping.clicked.connect(self.import_map)
        root.addWidget(self.mapping)
        self.create = QPushButton("生成 TMA 圆形标注 (Create Annotations)")
        self.create.setObjectName("primary")
        self.create.clicked.connect(self.publish)
        root.addWidget(self.create)
        self.table_button = QPushButton("查看 TMA 芯位测量表")
        self.table_button.clicked.connect(self.open_measurements_table)
        root.addWidget(self.table_button)
        self.export = QPushButton("导出 TMA 芯位汇总 CSV…")
        self.export.clicked.connect(self.save_csv)
        self.clear = QPushButton("清除预览")
        self.clear.clicked.connect(lambda: self.end_preview() if self.preview else self.show_preview())
        row(self.export, self.clear)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        root.addWidget(self.status)
        main.annotation_state.changed.connect(self._sync_measurements_table)
        install_wheel_guard(self)
        self.controls()

    def controls(self):
        busy = self.task is not None or self.timer.isActive()
        self.run.setEnabled(not busy)
        self.stop.setEnabled(busy)
        self.fields.setEnabled(self.plan is not None and not busy)
        self.create.setEnabled(self.preview and not busy)
        self.table_button.setEnabled(self.plan is not None and not busy)
        self.export.setEnabled(self.plan is not None and not busy)
        self.clear.setText("清除预览" if self.preview or not self.plan else "显示预览")
        self.clear.setEnabled(self.plan is not None and not busy)
        self.mapping.setEnabled(not busy)

    def manual_threshold(self):
        if not self.syncing:
            if self.auto.isChecked():
                self.auto.setChecked(False)
            else:
                self.threshold_changed()

    def threshold_changed(self):
        if not self.syncing and self.main.reader:
            if self.task is not None:
                retire_task(self.task)
                self.task = None
            self.timer.start()
            self.controls()

    def cancel(self):
        self.timer.stop()
        if self.task is not None:
            retire_task(self.task)
            self.task = None
        self.progress.setValue(0)
        self.restore_threshold()
        self.status.setText("已取消检测。")
        self.controls()

    def restore_threshold(self):
        if self.plan and self.plan.threshold is not None:
            self.syncing = True
            self.threshold.setValue(round(self.plan.threshold))
            self.auto.setChecked(self.last_auto)
            self.syncing = False

    def reset(self):
        self.cancel()
        if self.table_dialog is not None:
            if getattr(self.main, "closing", False):
                self.table_dialog.shutdown()
            else:
                self.table_dialog.clear_plan()
                self.table_dialog.close()
        self.plan = None
        self.labels.clear()
        self.mapping.setText("导入芯片排布表 (Excel/CSV)…")
        self.syncing = True
        self.auto.setChecked(True)
        self.origin.setCurrentIndex(0)
        self.flip_rows.setChecked(False)
        self.flip_cols.setChecked(False)
        self.syncing = False
        self.end_preview()
        self.summary.setText("打开已校准切片，检测组织芯阵列。")
        self.status.clear()

    def end_preview(self):
        if self.task or self.timer.isActive():
            self.cancel()
        self.preview = False
        self.gesture = None
        self.controls()
        self.main.view.viewport().update()

    def closeEvent(self, event):
        if self.table_dialog is not None:
            self.table_dialog.clear_plan()
            self.table_dialog.close()
        self.end_preview()
        super().closeEvent(event)

    def hideEvent(self, event):
        self.end_preview()
        super().hideEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Z and event.modifiers() == Qt.KeyboardModifier.ControlModifier:
            self.main.annotation_state.undo()
            return
        super().keyPressEvent(event)

    def detect(self):
        main = self.main
        reader, co = main.reader, main.view.coordinates
        if reader is None or not co.calibrated:
            self.status.setText("请先打开切片并校准微米/像素。")
            self.controls()
            return
        if self.task:
            return
        cutoff = None if self.auto.isChecked() else self.threshold.value()
        task = CancellableTask(lambda cancel, progress: detect_tma_grid(reader, co, threshold=cutoff, cancel=cancel, progress=progress))
        self.task = task
        self.gesture = None
        self.controls()

        def current():
            return self.task is task and not main.closing and reader is main.reader and co == main.view.coordinates

        def progress(percent, message):
            if current():
                self.status.setText(message)
                self.progress.setValue(percent)

        def finish(plan=None, error=""):
            if not current():
                return
            self.task = None
            if plan is not None:
                self.set_plan(plan)
            else:
                self.restore_threshold()
                self.status.setText(error + (" 已保留上一次网格及阈值。" if self.plan else ""))
                self.progress.setValue(0)
                self.controls()

        task.signals.progress.connect(progress)
        task.signals.result.connect(finish)
        task.signals.error.connect(lambda message, _: finish(error=message))
        main.runner.pool.start(task)

    def numbering(self):
        return dict(orientation=self.origin.currentData(), flip_rows=self.flip_rows.isChecked(),
                    flip_columns=self.flip_cols.isChecked(), labels=self.labels)

    def set_plan(self, plan):
        self.last_auto = self.auto.isChecked()
        self.syncing = True
        self.plan = plan.edited(**self.numbering())
        self.rows.setValue(plan.rows)
        self.cols.setValue(plan.cols)
        self.dx.setValue(plan.pitch_x_um/1000)
        self.dy.setValue(plan.pitch_y_um/1000)
        self.angle.setValue(plan.rotation_deg)
        self.diameter.setValue(plan.diameter_mm)
        if plan.threshold is not None:
            self.threshold.setValue(round(plan.threshold))
        self.syncing = False
        self.status.setText("检测完成，请核对芯位与缺失标记。")
        self.show_preview()

    def adjust_plan(self):
        if self.plan is None or self.syncing:
            return
        fields = {self.rows: ("rows", 1), self.cols: ("cols", 1), self.dx: ("pitch_x_um", 1000),
                  self.dy: ("pitch_y_um", 1000), self.diameter: ("diameter_mm", 1), self.angle: ("rotation_deg", 1)}
        changes = self.numbering()
        widget = self.sender()
        if widget in fields:
            name, factor = fields[widget]
            changes[name] = widget.value()*factor
        self.plan = self.plan.edited(**changes)
        self.show_preview()

    def show_preview(self):
        self.main.drawing.leave_tool()
        self.main.view.set_mode("pan")
        self.preview = True
        self.controls()
        self.refresh()

    def refresh(self):
        plan = self.plan
        missing = sum(c.missing for c in plan.cores)
        self.summary.setText(f"{plan.rows} × {plan.cols} 阵列    有效 {len(plan.cores)-missing} 芯    缺失 (Miss) {missing} 芯\n"
                             f"芯径 {plan.diameter_mm:g} mm    倾角 {plan.rotation_deg:+.2f}°")
        self.main.view.viewport().update()
        self._sync_measurements_table()

    def _sync_measurements_table(self):
        if self.table_dialog is not None and self.table_dialog.isVisible() and self.plan is not None:
            slide_name = self.main.reader.path.name if self.main.reader is not None else ""
            self.table_dialog.set_plan(
                self.plan,
                annotations=self.main.annotation_state.records.values(),
                slide_name=slide_name,
            )

    def open_measurements_table(self):
        if self.plan is None or self.task is not None or self.timer.isActive():
            return
        slide_name = self.main.reader.path.name if self.main.reader is not None else ""
        annotations = self.main.annotation_state.records.values()
        if self.table_dialog is None:
            self.table_dialog = TMAMeasurementsDialog(
                self.main,
                self.plan,
                annotations=annotations,
                slide_name=slide_name,
                save_csv_callback=self.save_csv,
                reader_factory=self.thumbnail_reader_factory,
            )
        else:
            if self.thumbnail_reader_factory is not None:
                self.table_dialog.reader_factory = self.thumbnail_reader_factory
            self.table_dialog.set_plan(self.plan, annotations=annotations, slide_name=slide_name)
        self.table_dialog.show()
        self.table_dialog.raise_()
        self.table_dialog.activateWindow()

    def press(self, event):
        if not self.preview or self.task or self.timer.isActive() or self.main.view.mode != "pan":
            return False
        xy = self.main.drawing.physical(event.position())
        whole = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        index = next((i for i, c in enumerate(self.plan.cores)
                      if (xy[0]-c.center_um[0])**2+(xy[1]-c.center_um[1])**2 <= (c.diameter_um/2)**2), None)
        if index is not None and event.button() == Qt.MouseButton.RightButton:
            self.plan = self.plan.toggle(index)
            self.refresh()
            return True
        if (whole or index is not None) and event.button() == Qt.MouseButton.LeftButton:
            self.gesture = self.plan, None if whole else index, xy
            return True
        return False

    def drag(self, event, finish=False):
        if self.gesture is None:
            return False
        initial, index, (x, y) = self.gesture
        cx, cy = self.main.drawing.physical(event.position())
        self.plan = initial.moved(index, cx-x, cy-y)
        if finish:
            self.gesture = None
        self.refresh()
        return True

    def paint(self, painter):
        if not self.preview:
            return
        co = self.main.view.coordinates
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        transform = painter.worldTransform()
        labels = []
        for core in self.plan.cores:
            color = QColor(MISS if core.missing else VALID)
            pen = QPen(color, 2, Qt.PenStyle.DashLine if core.missing else Qt.PenStyle.SolidLine)
            pen.setCosmetic(True)
            painter.setPen(pen)
            center = QPointF(*co.um_to_pixel(*core.center_um))
            painter.drawEllipse(center, *co.um_to_pixel(core.diameter_um/2, core.diameter_um/2))
            if self.show_ids.isChecked():
                text = core.core_id + (" (Miss)" if core.missing else "")
                if core.sample_label:
                    text += " " + core.sample_label
                labels.append((transform.map(center), text, color))
        painter.resetTransform()
        font = painter.font()
        font.setPixelSize(11)
        font.setBold(True)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        for center, text, color in labels:
            text = metrics.elidedText(text, Qt.TextElideMode.ElideRight, 120)
            width = metrics.horizontalAdvance(text)+6
            rect = QRectF(center.x()-width/2, center.y()-8, width, 16)
            painter.fillRect(rect, QColor(10, 22, 31, 215))
            painter.setPen(color)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()

    def publish(self):
        if not self.preview or not self.main.reader:
            return
        records = self.plan.annotations(self.main.reader.path.stem, include_missing=not self.valid_only.isChecked())
        if not records:
            self.status.setText("当前没有有效芯，请先核对 Miss。")
            return
        self.end_preview()
        self.main.annotation_state.add_batch(records)
        self.main.annotation_dock.show()
        self.main.view.setFocus()
        self.status.setText(f"已生成 {len(records)} 个 TMA 标注。画布 Ctrl+Z 可整批撤销。")
        self._sync_measurements_table()

    def import_map(self):
        path, _ = QFileDialog.getOpenFileName(self, "导入芯片排布表", "", "排布表 (*.xlsx *.csv)")
        if path:
            try:
                self.labels = load_tma_map(Path(path))
            except Exception as error:
                self.status.setText(f"排布表读取失败：{error}")
                return
            self.mapping.setText(f"更换排布表…（已读取 {len(self.labels)} 个标签）")
            self.adjust_plan()
            self.status.setText("样本按编号匹配。请检查编号起点和方向。")

    def save_csv(self):
        if self.plan is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出 TMA 芯位汇总", "TMA.csv", "CSV (*.csv)")
        if not path:
            return
        state = self.main.annotation_state
        try:
            output = Path(path)
            if output.suffix.lower() != ".csv":
                output = output.with_name(output.name+".csv")
                if output.exists():
                    raise ValueError("追加扩展名后的文件已存在，请明确选定输出路径。")
            scoped = self.main.segmentation_result() is not None or (
                self.main._auto_roi_enabled() and self.main.roi_extractor.dataset is not None
            )
            export_tma_summary_csv(output, self.plan.cores, state.records.values(), state.xy,
                                   self.main.marker_counter.manager.records.values(),
                                   scope_id=state.active_analysis_annotation_id if scoped else None)
        except (ValueError, OSError) as error:
            self.status.setText(f"无法导出：{error}")
        else:
            self.status.setText(f"已导出 {len(self.plan.cores)} 个芯位：{output.name}")
        if self.table_dialog is not None and self.table_dialog.isVisible():
            self.table_dialog.status_label.setText(self.status.text())
