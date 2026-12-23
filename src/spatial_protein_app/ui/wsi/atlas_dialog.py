"""Local coronal atlas editor. Workers own all reads, warps and vectorization."""

from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
)

from spatial_protein_app.services.task_runner import CancellableTask
from spatial_protein_app.ui.lifecycle import retire_task
from spatial_protein_app.ui.wsi.wheel_guard import install_wheel_guard
from spatial_protein_app.wsi.brain_atlas import (
    HEMISPHERES,
    LEVELS,
    MODES,
    AtlasLibrary,
    AtlasRegistration,
    AtlasTransform,
    auto_coarse_align,
    export_atlas_region_stats_csv,
    extract_coronal_slice,
    lookup_region_at_um,
    vectorize_atlas_regions,
)

FOCUS = ("CA1", "CA2", "CA3", "DG")


def paint_atlases(controller, painter, interactive):
    view = controller.main.view
    mapping = view.viewportTransform()

    def screen(point):
        return mapping.map(QPointF(*view.coordinates.um_to_pixel(*point)))

    painter.save()
    font = painter.font()
    font.setPixelSize(12)
    font.setBold(True)
    painter.setFont(font)
    for key, (reg, frame) in controller.builtin.items():
        group = controller.groups[key]
        if not group.isVisible() or group.opacity() == 0:
            continue
        painter.setOpacity(group.opacity())
        dialog = controller.atlas_dialog
        show_points = interactive and dialog and dialog.key == key and dialog.editing()
        occupied = []
        if show_points:
            for _, target in dialog.transform.control_points:
                handle = screen(target)
                occupied.append(QRectF(handle.x() - 9, handle.y() - 9, 18, 18))
        nodes = reg.view.pack.structures
        labels = sorted(frame.label_positions_um.items(), key=lambda p: nodes[p[0][1]]["acronym"] not in FOCUS)
        for (_, sid), xy in labels:
            point = screen(xy)
            if not view.viewport().rect().contains(point.toPoint()):
                continue
            text = nodes[sid]["acronym"]
            width = painter.fontMetrics().horizontalAdvance(text) + 8
            box = QRectF(point.x() - width / 2, point.y() - 9, width, 18)
            if any(r.intersects(box) for r in occupied):
                if text not in FOCUS:
                    continue
                # Offset close hippocampal labels with a leader rather than hiding CA3 behind CA1.
                offsets = ((0, -23), (0, 23), (width + 6, 0), (-width - 6, 0), (0, 46), (0, -46))
                for dx, dy in offsets:
                    candidate = box.translated(dx, dy)
                    if view.viewport().rect().contains(candidate.toRect()) and not any(r.intersects(candidate) for r in occupied):
                        box = candidate
                        painter.setPen(QPen(QColor("#FFEF97"), 1.2))
                        painter.drawLine(point, box.center())
                        break
                else:
                    continue
            occupied.append(box.adjusted(-3, -2, 3, 2))
            painter.fillRect(box, QColor(5, 13, 23, 210))
            painter.setPen(QColor("#FFEF97" if text in FOCUS else "#F1F7FF"))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
        if show_points:
            painter.setOpacity(1.0)
            t = dialog.transform
            for i, (source, target) in enumerate(t.control_points):
                a, b = screen(t.base(source)), screen(target)
                painter.setPen(QPen(QColor("#FFCE73"), 1.6))
                painter.drawLine(a, b)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(a, 4.0, 4.0)
                painter.setBrush(QColor("#25F49E"))
                painter.setPen(QPen(QColor("#122F2A"), 1.5))
                painter.drawEllipse(b, 7.0, 7.0)
                painter.drawText(QRectF(b.x() - 8, b.y() - 9, 16, 18), Qt.AlignmentFlag.AlignCenter, str(i + 1))
    painter.restore()


class RegionPicker(QDialog):
    def __init__(self, parent, view):
        super().__init__(parent)
        self.setWindowTitle("转为分析区域 · 选择脑区")
        self.resize(500, 500)
        root = QVBoxLayout(self)
        self.search = QLineEdit(placeholderText="搜索缩写、名称或层级路径")
        root.addWidget(self.search)
        row = QHBoxLayout()
        root.addLayout(row)
        self.group = QComboBox()
        self.group.addItem("按上级大区快选…", None)
        row.addWidget(self.group)
        for title, checked in (("全选", True), ("清空", False)):
            button = QPushButton(title)
            button.clicked.connect(lambda _, on=checked: self.mark(on))
            row.addWidget(button)
        self.items = QListWidget()
        root.addWidget(self.items)
        nodes = view.pack.structures
        parents = set()
        for side, sid in view.visible:
            node = nodes[sid]
            item = QListWidgetItem(f"{side[0]}-{node['acronym']}   {node['name']}", self.items)
            item.setToolTip(" > ".join(view.path(sid)))
            item.setData(Qt.ItemDataRole.UserRole, (side, sid))
            item.setData(Qt.ItemDataRole.UserRole + 1, node["structure_id_path"])
            item.setCheckState(Qt.CheckState.Checked)
            parents.update((node["coarse_id"], node["mid_id"]))
        for pid in sorted(parents, key=lambda i: nodes[i]["acronym"]):
            self.group.addItem(nodes[pid]["acronym"] + " · " + nodes[pid]["name"], pid)
        self.search.textChanged.connect(self.filter)
        self.group.activated.connect(self.quick)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        install_wheel_guard(self, (self.group,))

    def entries(self):
        return (self.items.item(i) for i in range(self.items.count()))

    def filter(self, text):
        for item in self.entries():
            item.setHidden(text.casefold() not in (item.text() + item.toolTip()).casefold())

    def quick(self):
        parent = self.group.currentData()
        if parent is not None:
            self.search.clear()
            for item in self.entries():
                ok = parent in item.data(Qt.ItemDataRole.UserRole + 1)
                item.setCheckState(Qt.CheckState.Checked if ok else Qt.CheckState.Unchecked)

    def mark(self, checked):
        for item in self.entries():
            if not checked or not item.isHidden():
                item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)

    def selected(self):
        return [tuple(i.data(Qt.ItemDataRole.UserRole)) for i in self.entries() if i.checkState() == Qt.CheckState.Checked]


class AtlasDialog(QDialog):
    def __init__(self, controller):
        super().__init__(controller.main, Qt.WindowType.Tool)
        self.controller, self.main = controller, controller.main
        self.lib = AtlasLibrary()
        self.key = self.task = self.gesture = self.view = None
        self.preview_valid = self.drag_pending = False
        self.sync = True
        self.transform = AtlasTransform()
        self.setWindowTitle("Brain Atlas · 脑图谱配准")
        self.setFixedWidth(404)
        self.setStyleSheet("""
          QDialog{background:#1d242d;color:#e2ebf5}
          QLabel,QCheckBox{color:#e3ebf4}
          QPushButton,QComboBox,QDoubleSpinBox,QSpinBox,QLineEdit,QListWidget{
            background:#2d3846;color:#f0f4fb;border:1px solid #475566;border-radius:4px;padding:3px}
          QPushButton:hover{background:#435973}
          QPushButton:checked,QPushButton#primary:enabled{background:#116961;border:1px solid #2ec9ab}
          QPushButton:disabled{color:#8594a5}
          #readout{background:#111a23;color:#85e7d7;border-radius:4px;padding:5px}
          #status{color:#aec5db}
        """)
        root = QVBoxLayout(self)
        root.setSpacing(6)

        def row(*widgets):
            bar = QHBoxLayout()
            for widget in widgets:
                bar.addWidget(widget)
            root.addLayout(bar)

        def button(text, slot):
            b = QPushButton(text)
            b.clicked.connect(slot)
            b.setAutoDefault(False)
            return b

        def combo(items, slot):
            box = QComboBox()
            for text, value in items:
                box.addItem(text, value)
            box.currentIndexChanged.connect(slot)
            return box

        heading = QLabel("Brain Atlas · 脑图谱配准")
        heading.setStyleSheet("font-weight:600;font-size:15px")
        external = button("导入外部模板…", controller.import_atlas)
        external.setToolTip("导入外部模板 (PNG/SVG/GeoJSON)…")
        row(heading, external)
        self.species = combo([(v["display_name"], k) for k, v in self.lib.manifests.items()], self.species_changed)
        self.side = combo(zip(("全脑双侧", "左半脑", "右半脑"), HEMISPHERES, strict=True), self.change_side)
        row(self.species, self.side)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.index = QSpinBox()
        self.index.setKeyboardTracking(False)
        self.index.valueChanged.connect(self.slider.setValue)
        self.slider.valueChanged.connect(self.index.setValue)
        self.slider.valueChanged.connect(self.slice_changed)
        previous, following = button("‹", self.index.stepDown), button("›", self.index.stepUp)
        for arrow in (previous, following):
            arrow.setMinimumWidth(26)
        row(previous, self.slider, self.index, following)
        self.preview = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        self.preview.setFixedSize(135, 88)
        self.preview.setStyleSheet("background:#0e141b;border-radius:5px")
        self.depth = QLabel()
        self.level = combo(zip(("细分亚区 (CA1/CA3/DG)", "中级功能区", "一级大区"), LEVELS, strict=True), self.changed)
        self.align = button("一键自动外轮廓粗对齐", self.auto_align)
        self.align.setObjectName("primary")
        top = QGridLayout()
        top.addWidget(self.preview, 0, 0, 3, 1)
        for r, widget in enumerate((self.depth, self.level, self.align)):
            top.addWidget(widget, r, 1)
        root.addLayout(top)
        self.fields = {}
        grid = QGridLayout()
        root.addLayout(grid)
        for i, (name, text, low, high, step, precision) in enumerate(
            (
                ("tx_um", "X µm", -1e7, 1e7, 25, 2),
                ("ty_um", "Y µm", -1e7, 1e7, 25, 2),
                ("scale_x", "X 缩放", 0.0001, 1000, 0.01, 5),
                ("scale_y", "Y 缩放", 0.0001, 1000, 0.01, 5),
                ("angle_deg", "旋转 °", -360, 360, 1, 2),
                ("tps_smoothing", "TPS 平滑", 0, 1e10, 1000, 1),
            )
        ):
            spin = QDoubleSpinBox()
            spin.setDecimals(precision)
            spin.setRange(low, high)
            spin.setSingleStep(step)
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(lambda value, k=name: self.adjust(k, value))
            self.fields[name] = spin
            grid.addWidget(QLabel(text), i // 2, (i % 2) * 2)
            grid.addWidget(spin, i // 2, (i % 2) * 2 + 1)
        self.lock = QCheckBox("等比")
        self.lock.setChecked(True)
        self.fx, self.fy = QCheckBox("水平翻转"), QCheckBox("垂直翻转")
        self.fx.toggled.connect(lambda v: self.adjust("flip_x", v))
        self.fy.toggled.connect(lambda v: self.adjust("flip_y", v))
        row(self.lock, self.fx, self.fy, button("重置变换", self.reset))
        self.edit = button("编辑弹性控制点", self.edit_mode)
        self.edit.setCheckable(True)
        row(
            self.edit,
            button("撤销上一点", lambda: self.points(self.transform.control_points[:-1])),
            button("清空控制点", lambda: self.points(())),
        )
        self.count = QLabel()
        row(self.count)
        self.mode = combo(zip(("填充 + 轮廓", "仅轮廓线", "仅填充"), MODES, strict=True), self.changed)
        self.labels = QCheckBox("缩写标签")
        self.labels.setChecked(True)
        self.gray = QCheckBox("灰度底图")
        self.labels.toggled.connect(self.changed)
        self.gray.toggled.connect(self.changed)
        row(self.mode, self.labels, self.gray)
        self.readout = QLabel("移动鼠标查看脑区", objectName="readout")
        self.readout.setWordWrap(True)
        self.readout.setMinimumHeight(43)
        root.addWidget(self.readout)
        self.convert = button("转为分析区域 (Layer 5)…", self.select_regions)
        self.convert.setObjectName("primary")
        self.export = button("导出分脑区统计 CSV…", self.save_stats)
        row(self.convert, self.export)
        self.status = QLabel(objectName="status")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setMinimumHeight(32)
        root.addWidget(self.status)
        self.timer = QTimer(self, singleShot=True, interval=65)
        self.timer.timeout.connect(self.preview_slice)
        install_wheel_guard(self)
        self.sync = False

    def open_layer(self, key):
        self.readout.setText("移动鼠标查看脑区")
        if key is not None and key in self.controller.builtin:
            self.cancel()
            reg = self.controller.builtin[key][0]
            self.key, self.view = key, reg.view
            self.sync = True
            self.species.setCurrentIndex(self.species.findData(reg.view.pack.manifest["atlas_id"]))
            self.set_range(reg.view.slice_index)
            self.side.setCurrentIndex(self.side.findData(reg.view.hemisphere))
            self.level.setCurrentIndex(self.level.findData(reg.view.granularity))
            self.mode.setCurrentIndex(self.mode.findData(reg.render_mode))
            self.labels.setChecked(reg.show_labels)
            self.gray.setChecked(reg.show_template)
            self.sync = False
            self.set_transform(reg.transform)
            self.preview_valid = True
            self.status.setText("已载入图谱配准。请核对解剖标志和左右侧。")
            self.thumbnail()
        elif self.species.count():
            self.species_changed()
        else:
            self.status.setText("未安装内置图谱。请先运行 tools/build_brain_atlas_packs.py，或导入外部模板。")
        self.controls()
        if not self.isVisible():
            self.adjustSize()
            self.move(self.main.mapToGlobal(QPoint(max(0, self.main.width() - self.width() - 12), 48)))
        self.show()
        self.raise_()

    def cancel(self):
        self.timer.stop()
        self.drag_pending = False
        retire_task(self.task)
        self.task = None

    def detach(self):
        self.gesture = None
        self.cancel()
        self.preview_valid = False
        self.edit.setChecked(False)
        self.key = self.view = self.gesture = None
        self.hide()

    def hideEvent(self, event):
        self.edit.setChecked(False)
        self.gesture = None
        self.main.view.viewport().update()
        super().hideEvent(event)

    def controls(self):
        ready = self.main.reader is not None and self.main.view.coordinates.calibrated
        idle = self.task is None and not self.timer.isActive()
        self.align.setEnabled(ready and idle and self.preview_valid)
        for b in (self.convert, self.export):
            b.setEnabled(ready and idle and self.preview_valid and self.key is not None)
        same_slice = (
            self.view is not None
            and self.view.pack.manifest["atlas_id"] == self.species.currentData()
            and self.view.slice_index == self.index.value() - 1
            and self.view.hemisphere == self.side.currentData()
        )
        self.edit.setEnabled(ready and self.key is not None and same_slice)

    def set_range(self, index):
        meta = self.lib.manifests[self.species.currentData()]
        for spin in (self.index, self.slider):
            spin.setRange(1, meta["slice_count"])
            spin.setValue(index + 1)
        self.depth.setToolTip(meta.get("ap_origin", ""))

    def species_changed(self):
        if self.sync:
            return
        self.sync = True
        meta = self.lib.manifests[self.species.currentData()]
        self.set_range(meta["slice_count"] // 2)
        self.sync = False
        self.reset()

    def reset(self):
        self.gesture = None
        self.edit.setChecked(False)
        self.set_transform(AtlasTransform())
        self.changed()

    def change_side(self):
        if not self.sync:
            self.reset()

    def slice_changed(self):
        if not self.sync:
            self.gesture = None
            self.points(())

    def adjust(self, key, value):
        if self.sync:
            return
        changes = {key: value}
        if self.lock.isChecked() and key in ("scale_x", "scale_y"):
            other = "scale_x" if key == "scale_y" else "scale_y"
            changes[other] = min(1000, max(0.0001, value * getattr(self.transform, other) / getattr(self.transform, key)))
        self.set_transform(replace(self.transform, **changes))
        self.changed()

    def set_transform(self, t):
        self.transform = t
        self.sync = True
        for key, spin in self.fields.items():
            spin.setValue(getattr(t, key))
        self.fx.setChecked(t.flip_x)
        self.fy.setChecked(t.flip_y)
        self.sync = False
        n = len(t.control_points)
        state = "拖动添加，右键删除，≥ 3 对启用 TPS" if n < 3 else "正在检查形变"
        if n >= 3 and "splines" in vars(t):
            state = "TPS 弹性形变已启用" if t.splines else "控制点重合、共线或折叠，暂用仿射"
        self.count.setText(f"已放置 {n} 对控制点 · {state}")
        self.main.view.viewport().update()

    def points(self, points):
        self.set_transform(replace(self.transform, control_points=points))
        if self.gesture is not None:
            # One preview in flight and one latest target; do not starve the worker on long drags.
            self.drag_pending = True
            if self.task is None and not self.timer.isActive():
                self.timer.start()
            self.controls()
            return
        self.changed()

    def changed(self):
        if self.sync:
            return
        self.readout.setText("移动鼠标查看脑区")
        self.preview_valid = False
        self.cancel()
        self.timer.start()
        self.controls()

    def submit(self, caption, fn, accept):
        self.cancel()
        token = self.main.slide_token
        coordinates = self.main.view.coordinates
        task = CancellableTask(fn)
        self.task = task
        self.status.setText(caption)
        self.controls()

        def finish(result=None, error=None):
            if self.task is not task or self.main.closing:
                return
            if self.main.slide_token != token or self.main.view.coordinates != coordinates:
                self.task = None
                self.status.setText("切片或物理标定已变化，已忽略旧图谱结果。")
                self.controls()
                return
            self.task = None
            if error is None:
                accept(result)
            else:
                self.status.setText(error)
            self.controls()

        task.signals.result.connect(finish)
        task.signals.error.connect(lambda msg, _: finish(error=msg))
        self.main.runner.pool.start(task)

    def preview_slice(self, align=False):
        atlas_id, index = self.species.currentData(), self.index.value() - 1
        if not atlas_id:
            return
        reader, co = self.main.reader, self.main.view.coordinates
        side, level, t = self.side.currentData(), self.level.currentData(), self.transform
        dragging = self.gesture is not None
        display = (self.mode.currentData(), self.labels.isChecked(), self.gray.isChecked())
        lib = self.lib

        def work(cancel, _):
            pack = lib.load(atlas_id)
            view = extract_coronal_slice(pack, index, hemisphere=side, granularity=level)
            tr = auto_coarse_align(reader, co, view, cancel=cancel) if align else t
            reg = AtlasRegistration(view, tr, *display)
            if not cancel.is_set():
                return reg, reg.render(420 if dragging else 900)

        def ready(result):
            reg, frame = result
            self.preview_valid = True
            self.view = reg.view
            if reader and co.calibrated:
                self.key = self.controller.mount_builtin(reg, frame, self.key)
            if self.drag_pending:
                self.timer.start()
                return
            self.set_transform(reg.transform)
            self.thumbnail()
            message = "粗配准完成，请核对解剖标志和左右侧。" if align else "拖动标志到组织对应位置，右键删除控制点。"
            self.status.setText(message if self.key else "请打开并校准切片后配准。")

        self.submit("正在自动对齐…" if align else "正在加载图谱…", work, ready)

    def thumbnail(self):
        view = self.view
        gray = np.ascontiguousarray(view.template)
        h, w = gray.shape
        image = QImage(gray.data, w, h, w, QImage.Format.Format_Grayscale8)
        self.preview.setPixmap(
            QPixmap.fromImage(image).scaled(
                self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
        )
        self.depth.setText(f"AP {view.ap_mm:+.2f} mm（相对中面）· {len(view.visible)} 区")

    def auto_align(self):
        self.preview_slice(True)

    def editing(self):
        return (
            self.isVisible()
            and self.edit.isChecked()
            and self.key in self.controller.builtin
            and self.controller.groups[self.key].isVisible()
            and self.main.view.mode == "pan"
            and self.main.drawing.tool is None
            and self.main.marker_counter.mode is None
        )

    def edit_mode(self, checked):
        if self.gesture is not None:
            self.gesture = None
            self.changed()
        if checked:
            self.main.drawing.leave_tool()
            if self.main.tma:
                self.main.tma.end_preview()
            self.main.view.set_mode("pan")
        self.main.view.viewport().update()

    def physical(self, event):
        view = self.main.view
        pt = view.viewportTransform().inverted()[0].map(event.position())
        return view.coordinates.pixel_to_um(pt.x(), pt.y())

    def press(self, event):
        if not self.editing() or self.view is None or not self.edit.isEnabled():
            return False
        xy = self.physical(event)
        view = self.main.view
        points = self.transform.control_points
        for i, (source, target) in enumerate(points):
            pos = view.viewportTransform().map(QPointF(*view.coordinates.um_to_pixel(*target)))
            if (pos - event.position()).manhattanLength() <= 13:
                if event.button() == Qt.MouseButton.RightButton:
                    self.points(points[:i] + points[i + 1 :])
                    return True
                if event.button() == Qt.MouseButton.LeftButton:
                    self.gesture = i, source
                    return True
        if event.button() != Qt.MouseButton.LeftButton or not lookup_region_at_um(self.view, self.transform, *xy):
            return False
        if len(points) >= 128:
            self.status.setText("最多支持 128 对控制点。")
            return True
        src = tuple(map(float, self.transform.slide_to_atlas(np.array(xy))))
        self.gesture = len(points), src
        self.points((*points, (src, xy)))
        return True

    def move_point(self, event, finish=False):
        if not self.isVisible() or self.key not in self.controller.builtin:
            return False
        if self.gesture is not None:
            i, source = self.gesture
            if finish:
                self.gesture = None
            points = list(self.transform.control_points)
            if i < len(points):
                points[i] = source, self.physical(event)
                self.points(tuple(points))
            return True
        if not finish and self.preview_valid and self.controller.groups[self.key].isVisible():
            reg = self.controller.builtin[self.key][0]
            hit = lookup_region_at_um(reg.view, reg.transform, *self.physical(event))
            text = f"{hit.hemisphere} · {hit.acronym} — {hit.name}\n{' > '.join(hit.path)}" if hit else "当前脑区：—"
            if self.readout.text() != text:
                self.readout.setText(text)
        return False

    def select_regions(self):
        picker = RegionPicker(self, self.view)
        if picker.exec():
            self.publish(picker.selected())
        picker.deleteLater()

    def publish(self, keys):
        if not keys:
            self.status.setText("请至少选择一个分区。")
            return
        reg = self.controller.builtin[self.key][0]
        slide_id = self.main.reader.path.stem

        def accept(records):
            self.edit.setChecked(False)
            self.main.annotation_state.add_batch(records)
            self.main.annotation_dock.show()
            self.main.view.setFocus()
            self.status.setText(f"已生成 {len(records)} 个分析区域。画布 Ctrl+Z 整批撤销，双击锁定。")

        def work(cancel, _):
            return [replace(r, source_slide_id=slide_id) for r in vectorize_atlas_regions(reg.view, reg.transform, keys)]

        self.submit("正在提取微米轮廓…", work, accept)

    def save_stats(self):
        path, _ = QFileDialog.getSaveFileName(self, "导出分脑区统计", "atlas.csv", "CSV (*.csv)")
        if not path:
            return
        self.export_stats(Path(path))

    def export_stats(self, path):
        reg = self.controller.builtin[self.key][0]
        main = self.main
        state = main.annotation_state
        segmentation = main.segmentation_result()
        if segmentation is not None:
            dataset = segmentation.dataset
        elif main._auto_roi_enabled():
            dataset = main.roi_extractor.dataset
        else:
            dataset = state.dataset
        markers = tuple(main.marker_counter.manager.records.values())
        records = tuple(state.records.values())

        def work(cancel, _):
            existing = {(r.name, r.note): r for r in records if r.annotation_kind == "atlas_region"}
            regions = []
            for record in vectorize_atlas_regions(reg.view, reg.transform):
                previous = existing.get((record.name, record.note))
                if previous and previous.geometry.equals_exact(record.geometry, 0.01):
                    record = previous
                regions.append(record)
            if not cancel.is_set():
                export_atlas_region_stats_csv(path, regions, reg.view, dataset, markers)
            return len(regions)

        self.submit("正在统计当前切面…", work, lambda n: self.status.setText(f"已导出 {n} 个分区；未测区域细胞数据留空。"))
