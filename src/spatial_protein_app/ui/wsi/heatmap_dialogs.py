"""WSI-only controls and floating legend for calibrated numeric overlays."""

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QSlider,
)

from spatial_protein_app.models.dataset_scoping import scope_dataset_to_roi
from spatial_protein_app.wsi.heatmap_layer import COLORMAPS, color_lut
from spatial_protein_app.wsi.heatmap_sources import channel_layer, density_layer, protein_layer
from spatial_protein_app.wsi.roi_cell_extractor import black_levels


def draw_colorbar(painter, size, layer):
    name, data = layer
    w = min(246, size.width()-24)
    if w < 114 or size.height() < 110:
        return
    x, y = size.width()-w-14, size.height()-87
    painter.setPen(QPen(QColor('#697585'),1))
    painter.setBrush(QColor(22,26,33,230))
    painter.drawRoundedRect(QRectF(x,y,w,73),5,5)
    gradient = QLinearGradient(x+9,y+28,x+w-9,y+28)
    lut = color_lut(data.colormap_name)
    for index in range(0,256,17):
        gradient.setColorAt(index/255,QColor(*map(int,lut[index,:3])))
    painter.fillRect(QRectF(x+9,y+27,w-18,10),gradient)
    painter.setPen(QColor('#F2F4F7'))
    def elide(text):
        return painter.fontMetrics().elidedText(text,Qt.TextElideMode.ElideRight,int(w-18))
    painter.drawText(QRectF(x+9,y+5,w-18,20),Qt.AlignmentFlag.AlignVCenter,elide(name))
    lo,hi = data.limits
    ticks = QRectF(x+9,y+38,w-18,16)
    painter.drawText(ticks,Qt.AlignmentFlag.AlignLeft,f'{lo:.4g}')
    painter.drawText(ticks,Qt.AlignmentFlag.AlignRight,f'{hi:.4g}')
    painter.drawText(QRectF(x+9,y+54,w-18,16),Qt.AlignmentFlag.AlignCenter,elide(data.unit_label))


class HeatmapSettings(QDialog):
    def __init__(self, controller, key):
        main = controller.main
        super().__init__(main,Qt.WindowType.Tool)
        self.setWindowTitle('热图显示设置')
        self.controller,self.key = controller,key
        data = controller.heat_data[key]
        form = QFormLayout(self)
        self.palette = QComboBox(self)
        self.palette.addItems(COLORMAPS)
        self.palette.setCurrentText(data.colormap_name)
        form.addRow('色带',self.palette)
        self.auto = QCheckBox('1–99% 自动裁切',self)
        self.auto.setChecked(data.use_percentile_clip)
        form.addRow(self.auto)
        self.manual = QCheckBox('使用手动 Min / Max',self)
        self.manual.setChecked(data.vmin is not None or data.vmax is not None)
        form.addRow(self.manual)
        self.minimum,self.maximum = [main._spin(-1e18,1e18,limit,12,'') for limit in data.limits]
        form.addRow('Min',self.minimum)
        form.addRow('Max',self.maximum)
        self.cutoff = QSlider(Qt.Orientation.Horizontal,self)
        self.cutoff.setRange(0,50)
        self.cutoff.setValue(round(data.transparency_cutoff*100))
        self.threshold_label = QLabel(self)
        form.addRow(self.threshold_label,self.cutoff)
        dx,dy = data.grid_step_um or (0.,0.)
        summary = QLabel(f'{data.scope_label}\n网格：{dx:.5g} × {dy:.5g} µm\n单位：{data.unit_label}',self)
        summary.setWordWrap(True)
        form.addRow(summary)
        self.feedback = QLabel(self)
        form.addRow(self.feedback)
        for signal in (self.palette.currentTextChanged,self.auto.toggled,self.manual.toggled,
                       self.minimum.valueChanged,self.maximum.valueChanged,self.cutoff.valueChanged):
            signal.connect(self.update_style)
        self.controls()

    def controls(self):
        manual = self.manual.isChecked()
        self.auto.setEnabled(not manual)
        for field in (self.minimum,self.maximum):
            field.setEnabled(manual)
        self.threshold_label.setText(f'低值透明阈值：{self.cutoff.value()}%')
        return manual

    def update_style(self):
        manual = self.controls()
        try:
            self.controller.update_heat(self.key, colormap_name=self.palette.currentText(),
                                        use_percentile_clip=self.auto.isChecked(),
                                        vmin=self.minimum.value() if manual else None,
                                        vmax=self.maximum.value() if manual else None,
                                        transparency_cutoff=self.cutoff.value()/100)
            self.feedback.clear()
        except ValueError as error:
            self.feedback.setText(str(error))


class CreateHeatmapDialog(QDialog):
    def __init__(self, controller):
        self.controller = controller
        main = controller.main
        super().__init__(main)
        self.setWindowTitle('新建热图层')
        self.reader = main.reader
        self.coordinates = main.view.coordinates
        self.record = main.annotation_state.active_roi
        self.regions = tuple(main.annotation_state.records.values())
        self.segmentation = main.segmentation_result()
        self.raw = main.analysis.state.dataset if main.analysis is not None else None
        effective = main.analysis.analysis_dataset if main.analysis is not None else None
        if self.segmentation is not None:
            self.scoped = self.segmentation.dataset
        else:
            self.scoped = main.roi_extractor.dataset if main._auto_roi_enabled() else effective
            if self.record is None or self.scoped is None or self.scoped.metadata.get('active_roi_id') != self.record.annotation_id:
                self.scoped = None
        self.black_values = black_levels(self.reader,tuple(main.lut))
        self.scope = QComboBox(self)
        if self.record is not None:
            self.scope.addItem(f'当前黄色锁定区域（{self.record.name}）','roi')
        elif self.segmentation is not None:
            name = self.segmentation.dataset.metadata.get('active_roi_name','当前分割区域')
            self.scope.addItem(f'模块三分割区域（{name}）','segmentation')
        if self.raw is not None:
            self.scope.addItem('当前已导入全量数据','dataset')
        self.scope.addItem('整张切片','slide')
        self.mode = QComboBox(self)
        for caption,mode in (('单细胞蛋白表达网格','protein'),('切片原始通道快速强度','channel'),('细胞密度 KDE','density')):
            self.mode.addItem(caption,mode)
        self.sample,self.protein,self.channel,self.category,self.aggregation = [QComboBox(self) for _ in range(5)]
        self.aggregation.addItems(['mean','median','sum','max'])
        if self.reader.info.composite:
            self.channel.addItem('RGB 灰度',None)
        else:
            for index,name in enumerate(self.reader.info.channels):
                self.channel.addItem(name,index)
        self.protein_step = main._spin(.01,100000,25,2,' µm')
        self.density_step = main._spin(.01,100000,15,2,' µm')
        self.protein_sigma = main._spin(0,20,1,2,'')
        self.channel_sigma = main._spin(0,20,2,2,'')
        self.log = QCheckBox('启用 log1p',self)
        self.black = QCheckBox('应用当前通道 Black 去底色',self)
        self.black.setChecked(True)
        self.note = QLabel(self)
        self.note.setWordWrap(True)
        self.form = form = QFormLayout(self)
        for label,control in (
            ('作用域',self.scope),('生成方式',self.mode),('样本',self.sample),('蛋白列',self.protein),
            ('原始通道',self.channel),('目标细胞类型',self.category),('表达网格边长',self.protein_step),
            ('KDE 网格步长（不是带宽）',self.density_step),('聚合方式',self.aggregation),
            ('Gaussian σ（网格单位）',self.protein_sigma),('Gaussian σ（像素）',self.channel_sigma),
            ('变换',self.log),('去底色',self.black),
        ):
            form.addRow(label,control)
        form.addRow(self.note)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,self)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText('生成热图')
        self.buttons.button(QDialogButtonBox.StandardButton.Cancel).setText('取消')
        self.buttons.accepted.connect(self.start)
        self.buttons.rejected.connect(self.reject)
        form.addRow(self.buttons)
        self.scope.currentIndexChanged.connect(self.update_source)
        self.sample.currentIndexChanged.connect(self.update_categories)
        self.mode.currentIndexChanged.connect(self.update_fields)
        self.update_source()
        if not self.protein.count():
            self.mode.setCurrentIndex(self.mode.findData('channel'))
        self.setMinimumWidth(415)

    def dataset(self):
        scope = self.scope.currentData()
        if scope == 'segmentation':
            return self.scoped
        if scope == 'roi':
            if self.segmentation is not None or self.controller.main._auto_roi_enabled():
                return self.scoped
            return self.scoped or self.raw
        return self.raw if scope == 'dataset' else None

    def update_source(self):
        dataset = self.dataset()
        self.protein.clear()
        self.sample.blockSignals(True)
        self.sample.clear()
        if dataset is not None:
            self.sample.addItems(dataset.sample_values())
            columns = dict.fromkeys((*dataset.expression_columns.values(),*dataset.frame.columns))
            self.protein.addItems([col for col in columns if isinstance(col,str) and col.casefold().startswith('cellmean_')])
        self.sample.blockSignals(False)
        self.update_categories()

    def update_categories(self):
        dataset = self.dataset()
        self.category.clear()
        self.category.addItem('全部细胞（All cells）',None)
        if dataset is not None:
            frame = dataset.frame
            sample_column = dataset.field_mapping.get('sample_id')
            if sample_column is not None:
                frame = frame.loc[frame[sample_column].astype(str).eq(self.sample.currentText())]
            col = dataset.field_mapping.get('classification_raw','CellType')
            if col in frame:
                for label in sorted(set(frame[col].dropna().astype(str))-{''}):
                    self.category.addItem(label,label)
        self.update_fields()

    def update_fields(self):
        mode = self.mode.currentData()
        self.form.setRowVisible(self.sample,mode != 'channel')
        for fields,kind in (
            ((self.protein,self.protein_step,self.aggregation,self.protein_sigma,self.log),'protein'),
            ((self.category,self.density_step),'density'),
            ((self.channel,self.channel_sigma,self.black),'channel'),
        ):
            for field in fields:
                self.form.setRowVisible(field, mode == kind)
        valid = mode == 'channel' or self.sample.count() > 0 and (mode == 'density' or self.protein.count() > 0)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(valid)
        self.note.setText(('只按金字塔读取最长边不超过 1024 px 的局部数值。' if mode == 'channel'
                           else '表格必须使用切片同原点的微米坐标；不同样本不会混算。') if valid
                          else '此范围没有所需的细胞表或 CellMean_* 列。可等待自动提取、切换作用域或使用原始通道。')

    def start(self):
        controller = self.controller
        main = controller.main
        if main.task is not None:
            self.note.setText('已有后台任务；请等待完成，或在主窗口取消。')
            return
        mode, scope = self.mode.currentData(), self.scope.currentData()
        record = self.record if scope == 'roi' else None
        source_label = self.scope.currentText()
        dataset = self.dataset()
        if record is not None:
            clip = record.geometry
        elif scope == 'segmentation' and dataset is not None and (tissue := dataset.get_region('tissue')) is not None:
            clip = tissue.geometry
        else:
            clip = None
        if (mode != 'channel' and dataset is self.raw and not main.linked and not main.confirm_link()):
            return
        sample, column, category = self.sample.currentText(),self.protein.currentText(),self.category.currentData()
        step, agg, sigma, log = self.protein_step.value(),self.aggregation.currentText(),self.protein_sigma.value(),self.log.isChecked()
        kde_step = self.density_step.value()
        channel, channel_sigma = self.channel.currentData(),self.channel_sigma.value()
        black = self.black_values[channel if channel is not None else 0] if self.black.isChecked() else 0.
        reader,co,regions = self.reader,self.coordinates,self.regions
        expected_roi = self.record
        expected_seg_dataset = (
            self.segmentation.dataset
            if self.segmentation is not None and (scope == 'segmentation' or (mode != 'channel' and dataset is self.segmentation.dataset))
            else None
        )

        def work(cancel,progress):
            progress(3,'正在生成数值热图…')
            if cancel.is_set():
                return None
            if mode == 'channel':
                return channel_layer(reader,co,channel,black,channel_sigma,source_label,clip,cancel)
            if dataset is None:
                raise ValueError('当前范围没有细胞表。')
            selected = (scope_dataset_to_roi(dataset,record,drawn_regions=regions)
                        if record is not None and dataset.metadata.get('active_roi_id') != record.annotation_id else dataset)
            if mode == 'protein':
                return protein_layer(selected,column,sample,step,agg,sigma,log,source_label,clip)
            return density_layer(selected,category,sample,kde_step,source_label,clip,cancel_event=cancel,progress=progress)

        def accept(data):
            if data is None:
                return
            current_seg = main.segmentation_result()
            current_raw = main.analysis.state.dataset if main.analysis is not None else None
            if current_seg is not None:
                current_scoped = current_seg.dataset
            elif main._auto_roi_enabled():
                current_scoped = main.roi_extractor.dataset
            else:
                current_scoped = main.analysis.analysis_dataset if main.analysis is not None else None
            seg_stale = expected_seg_dataset is not None and (
                current_seg is None or current_seg.dataset is not expected_seg_dataset
            )
            roi_stale = scope in ('roi', 'segmentation') and main.annotation_state.active_roi is not expected_roi
            if (main.reader is not reader or main.view.coordinates != co
                    or roi_stale or seg_stale
                    or mode != 'channel' and dataset is not current_raw and dataset is not current_scoped):
                main._show_error('生成期间切片、数据、分割结果或黄色区域已变化，请重新生成。')
                return
            try:
                controller.add_numeric_heat(data)
                controller.panel.show()
                main.statusBar().showMessage('数值热图已生成；可在图层设置中实时调色。',5000)
            except ValueError as error:
                main._show_error(str(error))

        main._submit(work,accept)
        self.accept()
