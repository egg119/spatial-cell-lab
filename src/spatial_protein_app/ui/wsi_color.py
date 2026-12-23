"""Native viewport histogram and display-only color adjustments."""

from dataclasses import replace
from math import log

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QTabBar,
    QVBoxLayout,
    QWidget,
)

from spatial_protein_app.wsi.tiles import PALETTE, transfer


class ChannelTabs(QTabBar):
    def clear(self):
        while self.count():
            self.removeTab(0)

    def addItem(self, name):
        self.addTab(name)

    def currentText(self):
        return self.tabText(self.currentIndex())


class Histogram(QWidget):
    adjusted = Signal(str,float)

    def __init__(self,parent=None):
        super().__init__(parent)
        self.setMinimumSize(440,190)
        self.values = np.empty(0)
        self.control = None
        self.ceiling = 255
        self.log_axis = False
        self.controls = ()
        self.samples = ()
        self.counts = ()
        self.selected = -1
        self.dragging = None
        self.preserve_black = True
        self.setToolTip('拖动黑点、中间调或白点可实时调整选中通道。')

    def set_series(self, controls, selected, ceiling, samples, *, preserve_black=True):
        self.controls = controls
        self.selected = selected
        self.ceiling = ceiling
        self.preserve_black = preserve_black
        if samples is not None:
            self.samples = samples
            self.counts = tuple(np.histogram(s,bins=128,range=(0,ceiling+1))[0] for s in samples)
        self.values = self.samples[selected] if 0 <= selected < len(self.samples) else np.empty(0)
        self.update()

    def _box(self):
        return QRectF(28,13,self.width()-42,self.height()-42)

    def _curve(self, control, xs):
        return transfer(xs,control.low,control.high,control.gamma,control.brightness,control.contrast,self.preserve_black)

    def handles(self):
        if self.control is None:
            return {}
        c,box = self.control,self._box()
        midpoint = c.low+(c.high-c.low)*.5**c.gamma
        xs = np.asarray([c.low,midpoint,c.high])
        ys = self._curve(c,xs)
        return {key:QPointF(box.left()+box.width()*x,box.bottom()-box.height()*y)
                for key,x,y in zip(('low','gamma','high'),xs,ys,strict=True)}

    def mousePressEvent(self,event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        handles = self.handles()
        if handles:
            key = min(handles,key=lambda k: (handles[k]-event.position()).manhattanLength())
            if (handles[key]-event.position()).manhattanLength() <= 15:
                self.dragging = key
                self.setCursor(Qt.CursorShape.SizeHorCursor)
                event.accept()

    def mouseMoveEvent(self,event):
        if self.dragging is None or self.control is None:
            return
        box,c = self._box(),self.control
        x = max(0.,min(1.,(event.position().x()-box.left())/box.width()))
        if self.dragging == 'gamma':
            frac = max(.001,min(.999,(x-c.low)/(c.high-c.low)))
            self.adjusted.emit(self.dragging,log(frac)/log(.5))
        else:
            self.adjusted.emit(self.dragging,x*self.ceiling)
        event.accept()

    def mouseReleaseEvent(self,event):
        if self.dragging is not None:
            self.mouseMoveEvent(event)
            self.dragging = None
            self.unsetCursor()

    def paintEvent(self, _event):
        with QPainter(self) as p:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.fillRect(self.rect(),QColor('#121519'))
            box = self._box()
            p.fillRect(box,QColor('#F8FAFC'))
            p.setPen(QColor('#718092'))
            p.drawRect(box)
            for i in range(9):
                x = box.left()+box.width()*i/8
                p.setPen(QColor('#DAE2EC'))
                p.drawLine(QPointF(x,box.top()),QPointF(x,box.bottom()))
                p.setPen(QColor('#DCE6EF'))
                label = str(round(self.ceiling*i/8))
                width = p.fontMetrics().horizontalAdvance(label)
                p.drawText(QPointF(x-width/2,box.bottom()+17),label)
            p.drawText(QPointF(3,box.top()+10),'log' if self.log_axis else 'N')
            order = sorted(range(len(self.controls)),key=lambda i: i == self.selected)
            if any(np.any(counts) for counts in self.counts):
                hist = tuple(np.log1p(counts) if self.log_axis else counts for counts in self.counts)
                peak = max(1.,max(float(y.max()) for y in hist))
                for i in order:
                    if i >= len(hist):
                        continue
                    z = hist[i]
                    color = QColor(self.controls[i].color or '#3167BA')
                    color.setAlpha(128 if i == self.selected else 88)
                    width = box.width()/len(z)
                    for j,n in enumerate(z):
                        height = n/peak*box.height()
                        if height > 0:
                            p.fillRect(QRectF(box.left()+j*width,box.bottom()-height,width,height),color)
            else:
                p.setPen(QColor('#455469'))
                p.drawText(box,Qt.AlignmentFlag.AlignCenter,'当前视野没有可用瓦片')
            for i in order:
                c = self.controls[i]
                xs = np.unique(np.r_[np.linspace(0,1,128),c.low,c.high])
                ys = self._curve(c,xs)
                path = QPainterPath(QPointF(box.left(),box.bottom()-box.height()*ys[0]))
                for x,y in zip(xs[1:],ys[1:],strict=True):
                    path.lineTo(box.left()+box.width()*x,box.bottom()-box.height()*y)
                color = QColor(c.color or '#3167BA')
                if color.lightness() > 135 or color.green() > 210:
                    color = color.darker(133)
                p.setPen(QPen(color,2.8 if i == self.selected else 1.1))
                p.drawPath(path)
            for key,point in self.handles().items():
                p.setBrush(QColor('#20334D') if key == 'gamma' else QColor('#F5FAFF'))
                p.setPen(QPen(QColor('#263349'),2))
                p.drawEllipse(point,6.5,6.5)


class ColorAdjust(QDialog):
    changed = Signal()

    def __init__(self,parent):
        super().__init__(parent,Qt.WindowType.Tool)
        self.setWindowTitle('Color Adjust · 色彩与直方图')
        self._last_key = None
        self.resize(560,365)
        root = QVBoxLayout(self)
        tools = QHBoxLayout()
        self.actions = {}
        for key,label in (('fit','最佳适配'),('contrast','优化对比度'),('filter','自发荧光滤波'),('reset','重置默认')):
            button = QPushButton(label,self)
            tools.addWidget(button)
            self.actions[key] = button
        root.addLayout(tools)
        self.actions['filter'].setCheckable(True)
        self.actions['filter'].setToolTip('估计当前倍率瓦片的大范围背景并相减。仅影响显示，不做光谱解混。')
        self.tabs = ChannelTabs(self)
        self.tabs.setUsesScrollButtons(True)
        root.addWidget(self.tabs)
        self.histogram = Histogram(self)
        self.histogram.adjusted.connect(self._handle)
        root.addWidget(self.histogram,1)
        self.log_axis = QCheckBox('对数 Y 轴',self)
        self.log_axis.toggled.connect(self._axis)
        self.current_area = QCheckBox('当前视野直方图',self)
        self.current_area.setChecked(True)
        secondary = QHBoxLayout()
        secondary.addWidget(self.current_area)
        secondary.addWidget(self.log_axis)
        secondary.addStretch()
        for key,label in (('save','保存色彩…'),('load','恢复色彩…')):
            self.actions[key] = QPushButton(label,self)
            secondary.addWidget(self.actions[key])
        root.addLayout(secondary)
        background_row = QHBoxLayout()
        background_row.addWidget(QLabel('背景抑制强度',self))
        self.background = QSlider(Qt.Orientation.Horizontal,self)
        self.background.setRange(0,100)
        self.background.setValue(50)
        self.background.setEnabled(False)
        self.background_amount = QLabel('50%',self)
        self.background.valueChanged.connect(lambda n: self.background_amount.setText(f'{n}%'))
        self.actions['filter'].toggled.connect(self.background.setEnabled)
        background_row.addWidget(self.background,1)
        background_row.addWidget(self.background_amount)
        root.addLayout(background_row)
        controls = QFormLayout()
        self.slider = {}
        self.number = {}
        for key, title in (('low','Black · 黑电平'),('gamma','Gamma · 中间调'),('high','White · 白电平')):
            slider = QSlider(Qt.Orientation.Horizontal,self)
            number = QDoubleSpinBox(self) if key == 'gamma' else QSpinBox(self)
            if key == 'gamma':
                number.setDecimals(2)
                number.setSingleStep(.01)
            slider.valueChanged.connect(lambda v,k=key: self._from_slider(k,v))
            number.valueChanged.connect(lambda v,k=key: self._from_number(k,v))
            row = QHBoxLayout()
            row.addWidget(slider,1)
            row.addWidget(number)
            controls.addRow(title,row)
            self.slider[key],self.number[key] = slider,number
        root.addLayout(controls)
        self.extra = []
        for title in ('亮度增益','对比度增益'):
            slider = QSlider(Qt.Orientation.Horizontal,self)
            slider.setRange(0,200)
            slider.setValue(100)
            slider.valueChanged.connect(self.changed)
            controls.addRow(title,slider)
            self.extra.append(slider)

    def _axis(self, value):
        self.histogram.log_axis = value
        self.histogram.update()

    def _from_slider(self,key,value):
        self._last_key = key
        self.number[key].setValue(value/100 if key == 'gamma' else value)

    def _from_number(self,key,value):
        self._last_key = key
        slider = self.slider[key]
        slider.blockSignals(True)
        slider.setValue(round(value*100) if key == 'gamma' else value)
        slider.blockSignals(False)
        self.changed.emit()

    def _handle(self,key,value):
        self._last_key = key
        if key == 'gamma':
            self.number[key].setValue(max(.05,min(4.,value)))
        elif key == 'low':
            self.number[key].setValue(min(round(value),self.number['high'].value()-1))
        else:
            self.number[key].setValue(max(round(value),self.number['low'].value()+1))

    def sync(self, control, ceiling, controls, selected, samples=None, *, preserve_black=True):
        self._last_key = None
        self.histogram.control = control
        self.histogram.set_series(controls,selected,ceiling,samples,preserve_black=preserve_black)
        for key,v,low,high in (('low',round(control.low*ceiling),0,ceiling-1),
                               ('gamma',control.gamma,.05,4.),('high',round(control.high*ceiling),1,ceiling)):
            a,b = self.slider[key],self.number[key]
            a.blockSignals(True)
            b.blockSignals(True)
            b.setRange(low,high)
            b.setValue(v)
            multiplier = 100 if key == 'gamma' else 1
            a.setRange(round(low*multiplier),round(high*multiplier))
            a.setValue(round(v*multiplier))
            a.blockSignals(False)
            b.blockSignals(False)
        for field, value in zip(self.extra,(control.brightness,control.contrast),strict=True):
            field.blockSignals(True)
            field.setValue(value)
            field.blockSignals(False)
        self.histogram.update()

    def values(self, control, ceiling):
        low = self.number['low'].value()
        high = self.number['high'].value()
        if low >= high:
            if self._last_key == 'high' or low >= ceiling:
                low = high-1
            else:
                high = min(ceiling,low+1)
        return replace(control,low=low/ceiling,high=high/ceiling,gamma=self.number['gamma'].value(),
                       brightness=self.extra[0].value(),contrast=self.extra[1].value())


class PseudoColor(QDialog):
    selected = Signal(str)
    save_requested = Signal()

    def __init__(self, parent, name, color, default):
        super().__init__(parent,Qt.WindowType.Tool)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(f'Pseudo-Color · {name}')
        root = QVBoxLayout(self)
        options = QHBoxLayout()
        for value in PALETTE:
            button = QPushButton(self)
            button.setFixedSize(25,25)
            button.setStyleSheet(f'background:{value};')
            button.setToolTip(value)
            button.clicked.connect(lambda _=False,c=value: self.set_color(c))
            options.addWidget(button)
        root.addLayout(options)
        self.preview = QLabel(self)
        root.addWidget(self.preview)
        form = QFormLayout()
        self.fields = []
        for label in 'RGB':
            slider = QSlider(Qt.Orientation.Horizontal,self)
            slider.setRange(0,255)
            slider.valueChanged.connect(self._change)
            self.fields.append(slider)
            form.addRow(label, slider)
        root.addLayout(form)
        reset = QPushButton('重置默认颜色',self)
        reset.clicked.connect(lambda: self.set_color(default))
        root.addWidget(reset)
        save = QPushButton('保存切片色彩配置…',self)
        save.clicked.connect(self.save_requested)
        root.addWidget(save)
        self.set_color(color)

    def _change(self):
        col = QColor(*(s.value() for s in self.fields)).name().upper()
        self.preview.setText(col)
        self.preview.setStyleSheet(f'background:{col}; color:{"black" if QColor(col).lightness()>135 else "white"};')
        self.selected.emit(col)

    def set_color(self, color):
        col = QColor(color)
        for field,value in zip(self.fields,(col.red(),col.green(),col.blue()),strict=True):
            field.blockSignals(True)
            field.setValue(value)
            field.blockSignals(False)
        self._change()


def visible_series(view,engine):
    """Bounded, pixel-center samples from visible (not prefetched) cached tiles."""
    if engine.reader is None:
        return ()
    from spatial_protein_app.wsi.readers import TILE

    info = engine.reader.info
    count = 1 if info.composite else len(info.channels)
    if engine.level is None:
        return tuple(np.empty(0) for _ in range(count))
    sx,sy = info.scales[engine.level]
    transform = view.viewportTransform()
    bounds = view.viewport().rect()
    samples = [[] for _ in range(count)]
    for key in engine.items:
        if key[0] != engine.level:
            continue
        raw = engine.cache.items.get(key)
        if raw is None:
            continue
        stride = max(2,int(np.ceil(np.sqrt(raw.shape[0]*raw.shape[1]/1536))))
        yy,xx = np.mgrid[0:raw.shape[0]:stride,0:raw.shape[1]:stride]
        x,y = (xx+key[1]*TILE+.5)*sx,(yy+key[2]*TILE+.5)*sy
        vx = x*transform.m11()+y*transform.m21()+transform.dx()
        vy = x*transform.m12()+y*transform.m22()+transform.dy()
        mask = (vx>=0)&(vy>=0)&(vx<bounds.width())&(vy<bounds.height())
        cut = raw[::stride,::stride]
        if info.composite:
            if cut.shape[-1] == 4:
                mask &= cut[...,3] > 0
            samples[0].append(cut[mask,:3].ravel())
        else:
            picked = cut[mask]
            for i,channel in enumerate(samples):
                channel.append(picked[:,i])
    flat = tuple(np.concatenate(values) if values else np.empty(0) for values in samples)
    return tuple(info.white-np.minimum(info.white,s) for s in flat) if getattr(engine.reader,'miniswhite',False) else flat


def visible_samples(view,engine,index):
    series = visible_series(view,engine)
    return series[index] if 0 <= index < len(series) else np.empty(0)
