"""Snapshot the active view before dispatching a cancellable FOV export."""

from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QPointF, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)
from shapely.geometry import Polygon

from spatial_protein_app.wsi.extensions import AnnotationRecord
from spatial_protein_app.wsi.fov_export import FovOptions, export_fovs

from .roi_extraction import _geometry_hash


class FovDialog(QDialog):
    def __init__(self, main, annotations=False):
        super().__init__(main)
        self.main = main
        self.slide = main.reader
        self.setWindowTitle("批量导出视野/标注通道图与数据")
        self.resize(590, 550)
        root = QVBoxLayout(self)
        self.scope = QComboBox()
        self.scope.addItems(["当前主视野 · 按切片原方向导出", "选定的标注区域"])
        root.addWidget(self.scope)
        self.list = QListWidget()
        checked = set(main.annotation_dock.batch_keys())
        self.records = []
        for key, record in main.annotation_state.records.items():
            if not record.area_um2:
                continue
            self.records.append(record)
            item = QListWidgetItem(f"{record.name}  ·  {record.role}", self.list)
            item.setCheckState(Qt.CheckState.Checked if key in checked else Qt.CheckState.Unchecked)
        root.addWidget(self.list)
        row = QHBoxLayout()
        for label, flag in [("全选", True), ("清空", False)]:
            button = QPushButton(label)
            button.clicked.connect(lambda _, v=flag: self.select_all(v))
            row.addWidget(button)
        row.addStretch()
        root.addLayout(row)
        self.flags = {}
        for key, label in [
            ("channels", "原始 RGB 图" if self.slide.info.composite else "各独立通道单图"),
            ("composite", "合成图 · 沿用当前通道与调色"),
            ("overlay", "叠加图 · 区域边界和已有分割轮廓"),
            ("statistics", "定量统计 CSV · 原始像素与已有细胞数据"),
            ("scale_bar", "在图像中绘制比例尺（改变标尺区域像素）"),
        ]:
            flag = QCheckBox(label)
            self.flags[key] = flag
            flag.setChecked(key != "scale_bar")
            root.addWidget(flag)
        self.flags["scale_bar"].setEnabled(main.view.coordinates.calibrated)
        form = QFormLayout()
        self.style = QComboBox()
        self.style.addItems(["原始灰度 · 保留位深", "伪彩 · 当前色阶"])
        if not self.slide.info.composite:
            form.addRow("单通道", self.style)
        self.format = QComboBox()
        self.format.addItems(["PNG", "TIFF"])
        form.addRow("图像格式", self.format)
        folder = QHBoxLayout()
        self.directory = QLineEdit()
        self.directory.setReadOnly(True)
        folder.addWidget(self.directory)
        browse = QPushButton("选择目录…")
        browse.clicked.connect(self.browse)
        folder.addWidget(browse)
        form.addRow("输出位置", folder)
        root.addLayout(form)
        hint = QLabel("每次新建子目录。超大视野自动降层；有效像素按区域内非透明像素计算，包含零值。未提取的细胞统计留空。")
        hint.setWordWrap(True)
        root.addWidget(hint)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.run = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.run.setText("开始导出")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self.list.itemChanged.connect(self.sync)
        self.directory.textChanged.connect(self.sync)
        for flag in self.flags.values():
            flag.toggled.connect(self.sync)
        self.scope.currentIndexChanged.connect(self.sync)
        self.scope.setCurrentIndex(int(annotations))
        self.sync()

    def browse(self):
        folder = QFileDialog.getExistingDirectory(self, "选择导出位置")
        if folder:
            self.directory.setText(folder)

    def sync(self):
        selected = bool(self.scope.currentIndex())
        self.list.setEnabled(selected)
        self.style.setEnabled(self.flags["channels"].isChecked())
        self.run.setEnabled(
            bool(self.directory.text())
            and (not selected or bool(self.checked()))
            and any(v.isChecked() for k, v in self.flags.items() if k != "scale_bar")
        )

    def select_all(self, flag):
        self.scope.setCurrentIndex(1)
        self.list.blockSignals(True)
        for i in range(len(self.records)):
            self.list.item(i).setCheckState(Qt.CheckState.Checked if flag else Qt.CheckState.Unchecked)
        self.list.blockSignals(False)
        self.sync()

    def checked(self):
        return [r for i, r in enumerate(self.records) if self.list.item(i).checkState() == Qt.CheckState.Checked]

    def start(self):
        main = self.main
        reader = self.slide
        if reader is not main.reader:
            main.statusBar().showMessage("切片已更换，请重新选择导出范围。")
            return
        co = main.view.coordinates
        if self.scope.currentIndex():
            regions = self.checked()
        else:
            inverse = main.view.viewportTransform().inverted()[0]
            rect = main.view.viewport().rect()
            w, h = rect.width(), rect.height()
            corners = [inverse.map(QPointF(x, y)) for x, y in ((0, 0), (w, 0), (w, h), (0, h))]
            geom = Polygon([co.pixel_to_um(p.x(), p.y()) for p in corners])
            regions = [AnnotationRecord("viewport", "当前主视野", "Custom", geom, "#FFFF00")]
        dest = Path(self.directory.text()) / datetime.now().strftime("FOV_%Y%m%d_%H%M%S_%f")
        options = FovOptions(
            **{k: f.isChecked() for k, f in self.flags.items()},
            format=self.format.currentText().lower(),
            pseudocolor=bool(self.style.currentIndex()),
        )
        data = {}
        try:
            stat = reader.path.stat()
        except OSError:
            stat = None
        if stat is not None:
            for key, ds in main.roi_extractor.cache.items():
                record = main.annotation_state.records.get(key[2])
                if (
                    key[0] == reader.path
                    and key[1] == (stat.st_mtime_ns, stat.st_size)
                    and key[6] == co
                    and record
                    and key[4] == _geometry_hash(record)
                ):
                    data[key[2]] = ds
        seg = main.segmentation_result()
        active = main.annotation_state.active_roi
        if seg and active:
            data[active.annotation_id] = seg.dataset
        item = main.layer_controller.cell_item()
        params = dict(
            coordinates=co,
            controls=tuple(main.lut),
            gray_channel=main.gray_index,
            options=options,
            background_strength=main._background_strength(),
            datasets=data,
            linked_dataset=main.annotation_state.dataset if main.linked else None,
            layer=item.data_layer if item else None,
        )

        def work(cancel, progress):
            return export_fovs(reader, dest, regions, cancel, progress, **params)

        def accept(path):
            box = QMessageBox(main)
            box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            box.setWindowTitle("视野导出完成")
            box.setText(f"已导出 {len(regions)} 个区域。")
            box.setInformativeText(str(path))
            box.addButton("打开输出目录", QMessageBox.ButtonRole.ActionRole).clicked.connect(
                lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
            )
            box.addButton(QMessageBox.StandardButton.Close)
            box.show()

        main._submit(work, accept)
