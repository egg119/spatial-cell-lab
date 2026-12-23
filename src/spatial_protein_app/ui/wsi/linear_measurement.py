"""Physical line geometry and screen-space decorations for Layer 5 measurements."""

from math import atan2, cos, hypot, pi, sin

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from shapely.geometry import LineString


def measurement_segment(start, end, *, snap=False):
    dx,dy = end[0]-start[0],end[1]-start[1]
    length = hypot(dx,dy)
    if length <= 0:
        return None
    if snap:
        angle = round(atan2(dy,dx)/(pi/4))*(pi/4)
        end = start[0]+length*cos(angle),start[1]+length*sin(angle)
    return LineString([start,end])


def length_label(length_um):
    return f'{length_um:.1f} µm'


def screen_points(view,geometry):
    co,transform = view.coordinates,view.viewportTransform()
    return [transform.map(QPointF(*co.um_to_pixel(x,y))) for x,y in geometry.coords]


def near_segment(point,a,b,radius=6.):
    direction,offset = b-a,point-a
    span = QPointF.dotProduct(direction,direction)
    t = min(1.,max(0.,QPointF.dotProduct(offset,direction)/span)) if span else 0.
    closest = offset-t*direction
    return hypot(closest.x(),closest.y()) <= radius


def label_rect(metrics,canvas,center,text):
    if not canvas.contains(center):
        return QRectF()
    width,height = metrics.horizontalAdvance(text)+14,metrics.height()+7
    x = max(3.,min(canvas.width()-width-3,center.x()-width/2))
    y = max(3.,min(canvas.height()-height-3,center.y()-height-5))
    return QRectF(x,y,width,height)


def paint_measurement(painter,view,geometry,color,*,preview=False):
    a,b = screen_points(view,geometry)
    canvas = QRectF(view.viewport().rect())
    extent = QRectF(a,b).normalized().adjusted(-8,-8,8,8)
    if not canvas.intersects(extent):
        return
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    # drawForeground has already mapped these logical screen pixels to print DPI
    # when capturing a 300 DPI image.
    painter.setPen(QPen(QColor(color),1.45))
    if preview:
        painter.drawLine(a,b)
    for p in (a,b):
        painter.drawLine(p-QPointF(5,0),p+QPointF(5,0))
        painter.drawLine(p-QPointF(0,5),p+QPointF(0,5))
    text = length_label(geometry.length)
    rect = label_rect(painter.fontMetrics(),canvas,(a+b)/2,text)
    if not rect.isEmpty():
        painter.setPen(QPen(QColor('#715908'),1))
        painter.setBrush(QColor('#FFE052'))
        painter.drawRoundedRect(rect,3,3)
        painter.setPen(QColor('#141007'))
        painter.drawText(rect,Qt.AlignmentFlag.AlignCenter,text)
    painter.restore()
