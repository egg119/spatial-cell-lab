"""Physical drawing preferences and compact label layout for SlideView."""

from dataclasses import asdict, dataclass
from math import pi

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QWidget,
)

from spatial_protein_app.wsi.extensions import LINEAR_MEASUREMENT, valid_color


@dataclass(slots=True)
class AnnotationOptions:
    width: float = 2500.
    height: float = 2500.
    diameter: float = 2500.
    fov20: float = 1250.
    fov40: float = 625.
    show_name: bool = False
    show_size: bool = False
    auto_name: bool = True
    auto_number: bool = True
    prefix: str = 'Annotation [NUM]'
    tma_prefix: str = 'TMA [NUM]'
    slide_font: int = 13
    label_font: int = 12
    stroke: str = '#FF3B30'
    background: str = '#222731'
    area_mm: bool = False

    @classmethod
    def read(cls, settings):
        options = cls()
        for key,default in asdict(options).items():
            value = settings.value(f'annotations/{key}',default,type=type(default))
            if key in ('stroke','background') and not valid_color(value):
                value = default
            if isinstance(default,float) and not .1 <= value <= 100000:
                value = default
            if key in ('slide_font','label_font') and not 8 <= value <= 30:
                value = default
            setattr(options,key,value)
        return options

    def save(self,settings):
        for key,value in asdict(self).items():
            settings.setValue(f'annotations/{key}',value)

    def label(self,record):
        title = f'{record.name} · {record.note}' if record.annotation_kind == 'arrow' and record.note else record.name
        if record.annotation_kind in ('fov_20x','fov_40x'):
            title += f' · {record.annotation_kind[4:6]}× FOV'
        parts = [title] if self.show_name else []
        if self.show_size:
            if record.area_um2:
                size = (f'{record.area_um2/1e6:.6g} mm²' if self.area_mm else f'{record.area_um2:.6g} µm²')
                parts.extend((f'{record.perimeter_um:.6g} µm',size))
            else:
                parts.append(f'{record.perimeter_um:.6g} µm')
        return ' | '.join(parts)


class AnnotationSettings:
    def __init__(self,main,tabs):
        self.main,self.options = main,main.annotation_options
        self.scales,self.properties = (QWidget(tabs) for _ in range(2))
        for page in (self.scales,self.properties):
            page.setObjectName('annotationOptionsPage')
        tabs.addTab(self.scales,'标注尺度')
        tabs.addTab(self.properties,'标注属性')
        form = QFormLayout(self.scales)
        self.unit = QComboBox(self.scales)
        self.unit.addItems(['µm','mm'])
        form.addRow('尺寸单位',self.unit)
        self.lengths = {}
        for key,label in (('width','固定矩形 Width'),('height','固定矩形 Height'),('diameter','固定圆 Diameter')):
            field = main._spin(.1,100000,getattr(self.options,key),4,' µm')
            self.lengths[key] = field
            field.valueChanged.connect(self.areas)
            form.addRow(label,field)
        self.rect_area,self.circle_area = QLabel(self.scales),QLabel(self.scales)
        form.addRow('矩形面积',self.rect_area)
        form.addRow('圆面积',self.circle_area)
        self.sliders = {}
        for key,label in (('fov20','Fix 20×'),('fov40','Fix 40×')):
            bar = QSlider(Qt.Orientation.Horizontal,self.scales)
            bar.setRange(50,3000)
            bar.setValue(round(getattr(self.options,key)))
            value = QLabel(self.scales)
            bar.valueChanged.connect(lambda n,field=value:field.setText(f'{n} µm · {n/1000:.3f} mm'))
            value.setText(f'{bar.value()} µm · {bar.value()/1000:.3f} mm')
            self.sliders[key] = bar
            form.addRow(label,bar)
            form.addRow(value)
        reset = QPushButton('重置物理尺寸为默认',self.scales)
        reset.clicked.connect(self.reset_scales)
        form.addRow(reset)
        self.mm = False
        self.unit.currentIndexChanged.connect(self.convert)
        self.unit.setCurrentIndex(1)
        self.areas()
        prop = QFormLayout(self.properties)
        self.flags,self.prefixes,self.fonts,self.colors = {},{},{},{}
        for key,label in (('show_name','Show Name · 显示名称'),('show_size','Show Annotation Size · 显示周长与面积'),
                          ('auto_name','Auto naming · 自动命名'),('auto_number','Auto numbering · 自动编号')):
            control = QCheckBox(label,self.properties)
            control.setChecked(getattr(self.options,key))
            self.flags[key] = control
            prop.addRow(control)
        for key,label in (('prefix','标注命名模板'),('tma_prefix','TMA 命名模板')):
            text = QLineEdit(getattr(self.options,key),self.properties)
            text.setMaxLength(120)
            self.prefixes[key] = text
            prop.addRow(label,text)
        for key,label in (('slide_font','切片名称字号'),('label_font','标注标签字号')):
            control = QSpinBox(self.properties)
            control.setRange(8,30)
            control.setValue(getattr(self.options,key))
            self.fonts[key] = control
            prop.addRow(label,control)
        for key,label in (('stroke','普通标注轮廓色'),('background','画布标签背景色')):
            color = QPushButton(getattr(self.options,key),self.properties)
            self.colors[key] = color
            color.clicked.connect(lambda _=False,b=color:self.pick(b))
            prop.addRow(label,color)
        prop.addRow(QLabel('分析锁定边框固定为醒目黄色，不受自定义轮廓颜色影响。',self.properties))

    def pick(self,button):
        color = QColorDialog.getColor(QColor(button.text()),self.properties)
        if color.isValid():
            button.setText(color.name())

    def convert(self,index):
        target = bool(index)
        if target == self.mm:
            return
        self.mm = target
        for field in self.lengths.values():
            val = field.value()*(.001 if target else 1000)
            field.blockSignals(True)
            field.setRange(.0001 if target else .1,100 if target else 100000)
            field.setSuffix(' mm' if target else ' µm')
            field.setValue(val)
            field.blockSignals(False)
        self.areas()

    def areas(self):
        length = {key:f.value() for key,f in self.lengths.items()}
        unit = self.unit.currentText()+'²'
        self.rect_area.setText(f'{length["width"]*length["height"]:.7g} {unit}')
        self.circle_area.setText(f'{pi*(length["diameter"]/2)**2:.7g} {unit}')

    def reset_scales(self):
        defaults = AnnotationOptions()
        for key,field in self.lengths.items():
            field.setValue(getattr(defaults,key)/ (1000 if self.mm else 1))
        for key,bar in self.sliders.items():
            bar.setValue(round(getattr(defaults,key)))

    def accept(self):
        for key,field in self.lengths.items():
            setattr(self.options,key,field.value()*(1000 if self.mm else 1))
        for values,method in ((self.flags,'isChecked'),(self.prefixes,'text'),(self.fonts,'value'),
                              (self.colors,'text'),(self.sliders,'value')):
            for key,control in values.items():
                setattr(self.options,key,getattr(control,method)())
        self.options.save(self.main.preferences)
        self.main.view.slide_font_size = self.options.slide_font
        self.main.view.viewport().update()


def paint_labels(painter,view,records,options,active):
    if not (options.show_name or options.show_size):
        return
    size = view.viewport().size()
    co = view.coordinates
    if not co.calibrated:
        return
    painter.save()
    font = painter.font()
    font.setPixelSize(options.label_font)
    painter.setFont(font)
    occupied = []
    candidates = sorted((r for r in records if r.visible and r.annotation_kind != LINEAR_MEASUREMENT),
                        key=lambda r:r.annotation_id != active)
    for r in candidates:
        limits = r.geometry.bounds
        rect = view.viewportTransform().mapRect(QRectF(QPointF(*co.um_to_pixel(*limits[:2])),
                                                       QPointF(*co.um_to_pixel(*limits[2:]))))
        if rect.right() < 0 or rect.bottom() < 0 or rect.left() > size.width() or rect.top() > size.height():
            continue
        text = painter.fontMetrics().elidedText(options.label(r),Qt.TextElideMode.ElideRight,min(340,size.width()-24))
        if not text:
            continue
        w,h = painter.fontMetrics().horizontalAdvance(text)+14,options.label_font+9
        x = max(8,min(rect.left(),size.width()-w-8))
        y = max(36,min(rect.top()-h-3,size.height()-h-8))
        shell = QRectF(x,y,w,h)
        if any(shell.intersects(used) for used in occupied):
            continue
        occupied.append(shell)
        selected = r.annotation_id == active
        painter.setPen(QPen(QColor('#FFD600' if selected else r.color),1.))
        painter.setBrush(QColor(options.background))
        painter.drawRoundedRect(shell,3,3)
        painter.setPen(QColor('#FFF2A5' if selected else '#FAFAFC'))
        painter.drawText(shell,Qt.AlignmentFlag.AlignCenter,text)
        if len(occupied) >= 40:
            break
    painter.restore()
