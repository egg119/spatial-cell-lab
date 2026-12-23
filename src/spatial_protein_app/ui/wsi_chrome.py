"""Original vector artwork and scoped metallic styling for the WSI shell."""

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

CHROME = """
QToolBar#wsiTools, QToolBar#wsiChannels {
  background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #32363E,stop:1 #1B1D22);
  border-bottom:1px solid #111317; padding:4px 6px; spacing:3px;
}
QToolBar#wsiChannels, QWidget#channels {background:#141619; padding:0;}
QToolBar#wsiTools::separator {width:1px; margin:3px 4px; background:#5B606A;}
QToolBar#wsiTools QToolButton, QWidget#channels QToolButton {
  padding:0; border:1px solid #555C66; border-radius:4px;
  background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #484E57,stop:.46 #30343C,stop:1 #23262C);
  color:#FAFCFF; font-weight:600;
}
QToolBar#wsiTools QToolButton:hover, QWidget#channels QToolButton:hover {background:#515B69;}
QToolBar#wsiTools QToolButton:checked {background:#1E6BB8; border-color:#75B6F2;}
QToolBar#wsiTools QToolButton[activeLut="true"] {background:#075EAF; border-color:#5FC7FF;}
QToolBar#wsiTools QToolButton[activeLut="true"]:hover {background:#1377C4;}
QToolBar#wsiTools QToolButton::menu-button {width:8px; border:0;}
QToolBar#wsiTools QToolButton::menu-indicator {image:none;}
QWidget#zoomCapsule {background:#24272B; border:1px solid #555C66; border-radius:5px;}
QLineEdit#wsiZoom {background:#F8FAFC; color:#161A20; border:0; border-radius:4px; padding:2px 5px;}
QLabel#wsiCoordinates {color:#DBE2EC; font-size:11px;}
"""


def icon(name: str) -> QIcon:
    """Draw compact SVG-like line art at both native and high-DPI sizes."""
    result = QIcon()
    for ratio in (1, 2):
        bitmap = QPixmap(22 * ratio, 22 * ratio)
        bitmap.fill(Qt.GlobalColor.transparent)
        _draw_symbol(name,bitmap,ratio)
        bitmap.setDevicePixelRatio(ratio)
        result.addPixmap(bitmap)
    return result


def _draw_symbol(name: str, bitmap: QPixmap, ratio: int) -> None:
    with QPainter(bitmap) as painter:
        painter.scale(22 * ratio / 24, 22 * ratio / 24)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor('#F0F3F8'))
        pen.setWidthF(1.65)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)

        def line(*points):
            path = QPainterPath(QPointF(*points[0]))
            for point in points[1:]:
                path.lineTo(QPointF(*point))
            painter.drawPath(path)

        def circle(x, y, r):
            painter.drawEllipse(QPointF(x, y), r, r)

        def rect(x, y, w, h):
            painter.drawRoundedRect(QRectF(x, y, w, h), 1.1, 1.1)

        if name == 'monitor':
            rect(2, 3, 20, 14)
            line((12, 17), (12, 21))
            line((7, 21), (17, 21))
        elif name == 'slide':
            rect(7, 2, 10, 20)
            painter.fillRect(QRectF(8, 3, 8, 6), QColor('#DCE8F5'))
            circle(12, 15, 2.3)
        elif name == 'target':
            circle(12, 12, 8)
            circle(12, 12, 3.5)
            for x, y in ((0, 1), (1, 0), (-1, 0), (0, -1)):
                line((12+6*x, 12+6*y), (12+10*x, 12+10*y))
        elif name == 'zoom':
            circle(10, 9, 6)
            line((14.5, 13.5), (21, 20))
            line((7, 9), (13, 9))
            line((10, 6), (10, 12))
        elif name == 'barcode':
            rect(2, 4, 20, 16)
            for x, width in ((5, 1), (7, 2), (11, 1), (14, 2), (18, 1)):
                painter.fillRect(QRectF(x, 7, width, 10), QColor('#F1F5F9'))
        elif name == 'hand':
            line((11,14),(11,8),(13,8),(13,13),(13,4),(15,4),(15,12),
                 (15,6),(17,6),(17,12),(17,8),(19,8),(19,13),(21,11),(22,12),
                 (20,19),(17,22),(12,20),(8,16),(9,14),(11,14))
            line((2,2),(8,8),(5,8),(4,11),(2,2))
        elif name == 'pen':
            line((3, 16), (15, 4), (19, 8), (7, 20), (2, 21), (3, 16))
            line((12, 7), (16, 11))
            line((13, 20), (22, 20))
        elif name == 'rectangle':
            rect(3,5,18,14)
        elif name == 'circle':
            circle(12,12,8)
        elif name == 'polygon':
            line((3,16),(7,3),(17,5),(21,14),(14,21),(3,16))
        elif name == 'lasso':
            path = QPainterPath(QPointF(19,14))
            path.cubicTo(25,1,1,0,3,12)
            path.cubicTo(5,23,19,17,19,14)
            path.lineTo(22,21)
            painter.drawPath(path)
        elif name == 'arrow':
            line((4,19),(19,4),(11,4))
            line((19,4),(19,12))
        elif name == 'linear_measurement':
            line((5,18),(19,6))
            line((2,15),(8,21))
            line((16,3),(22,9))
        elif name in ('eye','eye_off'):
            eye = QPainterPath(QPointF(2,12))
            eye.cubicTo(7,4,17,4,22,12)
            eye.cubicTo(17,20,7,20,2,12)
            painter.drawPath(eye)
            circle(12,12,2.5)
            if name == 'eye_off':
                line((4,21),(20,3))
        elif name == 'trash':
            line((4,6),(20,6))
            line((9,6),(9,3),(15,3),(15,6))
            line((6,6),(7,20),(17,20),(18,6))
            line((10,9),(10,17))
            line((14,9),(14,17))
        elif name == 'fixed':
            rect(3,6,18,12)
            line((8,7),(8,11))
            line((12,7),(12,13))
            line((16,7),(16,11))
        elif name == 'grid':
            for x in (6,12,18):
                for y in (6,12,18):
                    circle(x,y,1.55)
        elif name == 'list':
            rect(3,4,18,16)
            for y in (8,12,16):
                line((8,y),(17,y))
        elif name == 'pin':
            line((8,3),(16,3),(15,10),(19,15),(5,15),(9,10),(8,3))
            line((12,15),(12,22))
        elif name == 'rotate':
            line((4,13),(12,5),(20,13),(12,21),(4,13))
            path = QPainterPath(QPointF(3,9))
            path.cubicTo(4,2,14,1,20,6)
            painter.drawPath(path)
            line((16,6),(21,7),(21,2))
        elif name == 'ruler':
            line((4,19),(19,5))
            line((4,14),(4,19),(9,19))
            line((14,5),(19,5),(19,10))
            font = painter.font()
            font.setPixelSize(8)
            painter.setFont(font)
            painter.drawText(QPointF(12,20),'µm')
        elif name == 'camera':
            line((2, 7), (7, 7), (9, 4), (15, 4), (17, 7), (22, 7), (22, 20), (2, 20), (2, 7))
            circle(12, 13, 4.2)
        elif name == 'fit':
            for x in (-1, 1):
                for y in (-1, 1):
                    line((12+4*x, 12+9*y), (12+9*x, 12+9*y), (12+9*x, 12+4*y))
                    line((12+3*x, 12+3*y), (12+7*x, 12+7*y))
        elif name == 'histogram':
            line((2, 3), (2, 21), (23, 21))
            for x, h in ((5, 12), (10, 16), (15, 8), (20, 5)):
                painter.fillRect(QRectF(x, 19-h, 3, h), QColor('#39C0FF'))
        elif name == 'puzzle':
            path = QPainterPath(QPointF(3, 8))
            path.lineTo(8, 8)
            path.cubicTo(5, 2, 15, 1, 12, 8)
            path.lineTo(17, 8)
            path.lineTo(17, 12)
            path.cubicTo(24, 9, 24, 19, 17, 16)
            path.lineTo(17, 21)
            path.lineTo(3, 21)
            path.closeSubpath()
            painter.fillPath(path, QColor('#F0F3F8'))
        elif name == 'gear':
            circle(12, 12, 7)
            circle(12, 12, 3)
            for x, y in ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)):
                factor = .707 if x and y else 1.
                line((12+x*7*factor, 12+y*7*factor), (12+x*10*factor, 12+y*10*factor))
        elif name == 'help':
            circle(12,12,9.5)
            path = QPainterPath(QPointF(9,8))
            path.cubicTo(10,4,17,6,15,10)
            path.cubicTo(14,12,12,11,12,15)
            painter.drawPath(path)
            circle(12,18,.6)
        elif name == 'split':
            rect(2,4,20,16)
            line((12,4),(12,20))
        elif name == 'rainbow':
            wheel = QRectF(3, 3, 18, 18)
            for i, color in enumerate(('#FB485D', '#FFD32A', '#4CFF79', '#23D6FC', '#2675FF', '#D752F8')):
                painter.setPen(QPen(QColor(color), 2.7))
                painter.drawArc(wheel, i*60*16, 60*16)
            painter.setPen(QPen(QColor('#F0F3F8'), 1.2))
            circle(12, 12, 5)
