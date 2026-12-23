"""Explicit single/batch TIFF conversion queue; files are never modified in place."""

from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from spatial_protein_app.ui.wsi.wheel_guard import _WheelGuard as _WheelGuard
from spatial_protein_app.ui.wsi.wheel_guard import install_wheel_guard
from spatial_protein_app.wsi.readers import SlideCoordinateSystem

CONVERTER_SUFFIXES = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".mrxs", ".svs", ".ndpi", ".qptiff", ".kfb"}
LOSSY_SOURCE_SUFFIXES = {".svs", ".jpg", ".jpeg"}


def conversion_mode(source, mode):
    return ("color" if source.suffix.casefold() == ".mrxs" else "ome") if mode == "mixed" else mode


class ConversionDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Slide Converter · 本地切片格式转换")
        self.resize(820, 680)
        root = QVBoxLayout(self)
        intro = QLabel("按瓦片转换；原文件不改写。只在完整写入后发布输出。", self)
        intro.setWordWrap(True)
        root.addWidget(intro)
        self.queue = QListWidget(self)
        self.queue.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        root.addWidget(self.queue, 1)
        queue_actions = QHBoxLayout()
        add = QPushButton("添加文件…", self)
        add.clicked.connect(self.add_inputs)
        remove = QPushButton("移除选中", self)
        remove.clicked.connect(self.remove_inputs)
        queue_actions.addWidget(add)
        folder_button = QPushButton("添加文件夹…", self)
        folder_button.clicked.connect(self.add_folder)
        self.recursive = QCheckBox("递归子目录", self)
        queue_actions.addWidget(folder_button)
        queue_actions.addWidget(self.recursive)
        queue_actions.addWidget(remove)
        queue_actions.addStretch()
        root.addLayout(queue_actions)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.mode = QComboBox(self)
        self.mode.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.mode.setMinimumContentsLength(18)
        self.mode.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.mode.addItem("MRXS（CaseViewer 兼容 · 明场 2.5 / 荧光 2.3）", "mrxs")
        self.mode.addItem("高压缩金字塔 OME-TIFF · JPEG 分块", "jpeg")
        self.mode.addItem("无损金字塔 OME-TIFF · 保留位深", "ome")
        self.mode.setCurrentIndex(2)
        self.mode.addItem("多通道 → 原始分通道灰度 Tiled TIFF", "raw")
        self.mode.addItem("多通道 → 伪彩合成 Tiled TIFF", "color")
        self.mode.addItem("混合批次：常规图像 → OME-TIFF；多通道 → Tiled TIFF", "mixed")
        form.addRow("生成模式", self.mode)
        self.level = QSpinBox(self)
        self.level.setRange(0, 15)
        self.level.setSpecialValueText("1:1（第 0 层）")
        self.level.setToolTip("直接从所选源金字塔层读取；不会伪造更高倍率。")
        form.addRow("源层级", self.level)
        folder = QWidget(self)
        row = QHBoxLayout(folder)
        row.setContentsMargins(0, 0, 0, 0)
        self.destination = QLineEdit(folder)
        self.destination.setReadOnly(True)
        self.destination.textChanged.connect(self.sync)
        choose = QPushButton("浏览…", folder)
        choose.clicked.connect(self.choose_destination)
        row.addWidget(self.destination, 1)
        row.addWidget(choose)
        form.addRow("输出目录", folder)
        self.compression = QComboBox(self)
        self.compression.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.compression.setMinimumContentsLength(18)
        self.compression.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.compression.addItem("ZSTD（无损）", "zstd")
        self.compression.addItem("LZW（无损）", "lzw")
        form.addRow("压缩方式", self.compression)
        self.quality = QSpinBox(self)
        self.quality.setRange(60, 95)
        self.quality.setValue(80)
        self.quality.setToolTip("默认 80 对齐 3DHISTECH 官方 MRXS；数值越低体积越小，数值越高画质越接近原图（范围 60–95）。")
        self.threshold = QSpinBox(self)
        self.threshold.setRange(0, 30)
        self.threshold.setValue(0)
        form.addRow("JPEG 质量", self.quality)
        form.addRow("背景跳空阈值", self.threshold)
        self.threshold.setToolTip(
            "明场：默认 0 已自动无损跳过严格纯白 (255, 255, 255) 玻片背景块（零像素损失），调高正值可额外跳过近白背景块。\n"
            "荧光：默认 0 仅跳过纯零块，绝不误删极弱荧光信号，可按需调高至 3–5 过滤底噪。"
        )
        self.auto_display_adjust = QCheckBox("CaseViewer 荧光开图对比度", self)
        self.auto_display_adjust.setChecked(True)
        self.auto_display_adjust.setToolTip(
            "开启后，基于源切片直方图或已有色彩参数自动写入 CaseViewer 显示元数据（亮度/对比度/Gamma 与缩略图），"
            "仅写入显示元数据，绝不改动底层定量像素。"
        )
        form.addRow("", self.auto_display_adjust)
        self.bit_depth_mode = QComboBox(self)
        self.bit_depth_mode.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.bit_depth_mode.setMinimumContentsLength(18)
        self.bit_depth_mode.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.bit_depth_mode.addItem("线性全量程（定量保真）", "linear")
        self.bit_depth_mode.addItem("自动 99.8% 拉伸（防 16-bit 荧光在 CaseViewer 偏黑）", "auto_percentile")
        self.bit_depth_mode.setCurrentIndex(0)
        self.bit_depth_mode.setToolTip(
            "仅对 16-bit 荧光切片转 MRXS 生效：\n"
            "• 线性全量程（定量保真，默认）：按有效满量程线性映射至 8-bit，严格保持通道相对定量比例。\n"
            "• 自动 99.8% 拉伸：按每通道 99.8% 分位上限拉伸至 8-bit，防 16-bit 荧光在 CaseViewer 偏黑。"
        )
        form.addRow("16-bit 荧光映射", self.bit_depth_mode)
        self.skip = QCheckBox("跳过已存在目标", self)
        self.skip.toggled.connect(self.sync)
        form.addRow(self.skip)
        resolution = QHBoxLayout()
        self.mpp = []
        for axis in "XY":
            resolution.addWidget(QLabel(axis, self))
            control = QDoubleSpinBox(self)
            control.setDecimals(6)
            control.setRange(0.0, 10000.0)
            control.setSpecialValueText("沿用源数据")
            control.setSuffix(" µm/px")
            control.valueChanged.connect(self.sync)
            self.mpp.append(control)
            resolution.addWidget(control)
        form.addRow("物理分辨率", resolution)
        self.workers = QSpinBox(self)
        self.workers.setRange(1, 2)
        self.workers.setValue(1)
        self.workers.setToolTip("不同切片并行，此数值不放宽单个瓦片解码预算。")
        form.addRow("并行任务数", self.workers)
        root.addLayout(form)
        self.note = QLabel(self)
        self.note.setWordWrap(True)
        self.note.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        root.addWidget(self.note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self)
        self.run_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.run_button.setText("开始转换")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self.compression.currentIndexChanged.connect(self.sync)
        footer = QLabel("MRXS 和 JPEG OME-TIFF 将 16 位按有效满量程映射至 8 位；保留原始位深请选择无损 OME-TIFF。", self)
        footer.setWordWrap(True)
        root.addWidget(footer)
        install_wheel_guard(
            self,
            (
                self.mode,
                self.level,
                self.compression,
                self.quality,
                self.threshold,
                self.auto_display_adjust,
                self.bit_depth_mode,
                *self.mpp,
                self.workers,
            ),
        )
        self.mode.currentIndexChanged.connect(self.sync)
        self.sync()

    def sources(self):
        return [Path(self.queue.item(i).text()) for i in range(self.queue.count())]

    def pairs(self):
        directory = Path(self.destination.text())
        extensions = {
            "mrxs": ".converted.mrxs",
            "jpeg": ".jpeg.ome.tiff",
            "ome": ".pyramid.ome.tiff",
            "raw": ".channels",
            "color": ".enhanced.tiff",
        }
        return [(src, directory / (src.stem + extensions[conversion_mode(src, self.mode.currentData())])) for src in self.sources()]

    def coordinates(self):
        x, y = (w.value() for w in self.mpp)
        return SlideCoordinateSystem(x, y, True) if x and y else None

    def values(self) -> dict[str, object]:
        return {
            "compression": self.compression.currentData(),
            "mode": self.mode.currentData(),
            "level": self.level.value(),
            "coordinates": self.coordinates(),
            "workers": self.workers.value(),
            "quality": self.quality.value(),
            "mask_threshold": self.threshold.value(),
            "auto_display_adjust": self.auto_display_adjust.isChecked(),
            "bit_depth_mode": self.bit_depth_mode.currentData(),
            "skip": self.skip.isChecked(),
        }

    def add_inputs(self):
        filter_text = "可转换切片 (" + " ".join("*" + s for s in sorted(CONVERTER_SUFFIXES)) + ")"
        names, _ = QFileDialog.getOpenFileNames(self, "添加待转换图像", "", filter_text)
        self.add_paths(Path(name) for name in names)

    def add_folder(self):
        name = QFileDialog.getExistingDirectory(self, "选择输入目录")
        if name:
            paths = Path(name).glob("**/*" if self.recursive.isChecked() else "*")
            self.add_paths(p for p in paths if p.suffix.lower() in CONVERTER_SUFFIXES and p.is_file())

    def add_paths(self, paths):
        existing = {str(path).casefold() for path in self.sources()}
        for path in paths:
            src = str(path.resolve())
            if src.casefold() not in existing:
                self.queue.addItem(src)
                existing.add(src.casefold())
        self.sync()

    def remove_inputs(self):
        for item in self.queue.selectedItems():
            self.queue.takeItem(self.queue.row(item))
        self.sync()

    def choose_destination(self):
        name = QFileDialog.getExistingDirectory(self, "选择输出目录")
        if name:
            self.destination.setText(name)

    def sync(self):
        pairs = self.pairs()
        mode = self.mode.currentData()
        self.level.setEnabled(mode in ("color", "raw", "mixed"))
        if mode == "mrxs":
            items = [
                ("JPEG（推荐 · 对齐官方，体积小）", "jpeg"),
                ("PNG（无损 · 体积约 3–4×，对 SVS 等有损源会反向膨胀）", "png"),
            ]
        elif mode == "jpeg":
            items = [("JPEG（有损）", "jpeg")]
        else:
            items = [("ZSTD（无损）", "zstd"), ("LZW（无损）", "lzw")]
        current_items = [(self.compression.itemText(i), self.compression.itemData(i)) for i in range(self.compression.count())]
        if current_items != items:
            previous = self.compression.currentData()
            self.compression.blockSignals(True)
            self.compression.clear()
            for label, codec in items:
                self.compression.addItem(label, codec)
            index = self.compression.findData(previous)
            self.compression.setCurrentIndex(index if index >= 0 else 0)
            self.compression.blockSignals(False)
        if mode == "mrxs":
            self.compression.setToolTip(
                "MRXS 推荐使用 JPEG（默认 Q=80，对齐官方且体积小）；PNG 体积约 3–4×，对 SVS 等有损源会反向膨胀。"
            )
        else:
            self.compression.setToolTip("")
        is_mrxs = mode == "mrxs"
        self.threshold.setEnabled(is_mrxs)
        self.auto_display_adjust.setEnabled(is_mrxs)
        self.bit_depth_mode.setEnabled(is_mrxs)
        self.quality.setEnabled(self.compression.currentData() == "jpeg")
        note = ""
        if any(src.suffix.lower() == ".kfb" for src, _ in pairs):
            note = ".kfb 为江丰私有格式，请先用扫描仪配套工具转换为 SVS/TIFF/MRXS 后导入。"
        elif not pairs or not self.destination.text():
            note = "请选择输入切片和输出目录。"
        elif len({str(dst).casefold() for _, dst in pairs}) != len(pairs):
            note = "输入中有同名切片，请分批转换。"
        elif not self.skip.isChecked() and any(dst.exists() or mode == "mrxs" and dst.with_suffix("").exists() for _, dst in pairs):
            note = "有输出文件已存在，不会覆盖。请选择其他目录。"
        elif any(src.suffix.casefold() not in CONVERTER_SUFFIXES for src, _ in pairs):
            note = "队列包含当前模式不能转换的格式；请移除这些条目或切换模式。"
        elif any(c.value() for c in self.mpp) and self.coordinates() is None:
            note = "手动物理分辨率须同时填写 X 和 Y。"
        if note:
            self.note.setText(note)
        else:
            summary = f"准备转换 {len(pairs)} 份切片；进度和取消按钮位于主窗口底部。"
            if mode == "mrxs" and self.compression.currentData() == "png":
                if any(src.suffix.casefold() in LOSSY_SOURCE_SUFFIXES for src, _ in pairs):
                    warning = (
                        "提醒：当前队列包含 SVS/JPEG 等已有损源，选择 MRXS PNG 无损会显著反向膨胀"
                        "（实测 632 MiB SVS：JPEG Q=80 约 279 MiB，PNG 约 1,159 MiB，约为 JPEG 的 3–4 倍）。"
                        "推荐使用默认 JPEG（Q=80）；若确需无损仍可直接点击“开始转换”。"
                    )
                else:
                    warning = (
                        "提醒：MRXS PNG 无损体积约为 JPEG 的 3–4 倍，且对 SVS 等已有损源会反向膨胀"
                        "（实测 632 MiB SVS：JPEG Q=80 约 279 MiB，PNG 约 1,159 MiB）。"
                        "推荐使用默认 JPEG（Q=80）；若确需无损仍可直接点击“开始转换”。"
                    )
                summary = f"{summary}\n{warning}"
            self.note.setText(summary)
        self.run_button.setEnabled(not note)


class SlideConversionDialog(ConversionDialog):
    """Default for interactive conversion. Legacy callers keep the lossless preset."""

    def __init__(self, parent):
        super().__init__(parent)
        self.mode.setCurrentIndex(0)
