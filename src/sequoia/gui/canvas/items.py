import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QPainter,
    QPainterPath,
    QPainterPathStroker,
    QPen,
    QTransform,
)
from PySide6.QtWidgets import QApplication, QGraphicsItem

from sequoia.components.base import PortDirection, PortKind
from sequoia.gui import theme
from sequoia.gui.names import humanize_id, port_label, type_name

CELL = 40.0
SNAP_CELLS = 0.5
PORT_RADIUS = 4.0
PORT_HIT = 9.0
CUBE_SIDES = {
    "BeamSplitter": {"in_a": "left", "out_a": "right", "out_b": "bottom", "in_b": "top"},
    "PBS": {"in": "left", "out_t": "right", "out_r": "bottom", "in_b": "top"},
    "DichroicMirror": {"in": "left", "out_t": "right", "out_r": "bottom"},
    "Mirror": {"in": "left", "out": "bottom"},
}
_SIDES = {"left": (-1, 0), "right": (1, 0), "top": (0, -1), "bottom": (0, 1)}


def severity_color(severity: str | None) -> QColor | None:
    t = theme.current()
    key = {"error": "error", "warning": "warning", "info": "accent"}.get(severity or "")
    return QColor(t[key]) if key else None


def mix(a: QColor, b: QColor, f: float) -> QColor:
    return QColor.fromRgbF(
        a.redF() * (1 - f) + b.redF() * f,
        a.greenF() * (1 - f) + b.greenF() * f,
        a.blueF() * (1 - f) + b.blueF() * f,
        a.alphaF() * (1 - f) + b.alphaF() * f,
    )


def side_offsets(n: int) -> list[float]:
    return [(i - (n - 1) / 2) * CELL for i in range(n)]


_FONT_SPECS = {
    "type": (10, False, False),
    "id": (11, True, False),
    "port": (9, False, False),
    "label": (10, False, False),
    "label_italic": (10, False, True),
}
_FONTS: dict = {}


MIN_LABEL_PIXELS = 6.0
HIDE_ALL_TEXT_BELOW = 0.3


def font_scale(name: str, zoom: float) -> float:
    return 1.0


def label_visible(name: str, zoom: float) -> bool:
    return _FONT_SPECS[name][0] * zoom >= MIN_LABEL_PIXELS


def font(name: str, zoom: float = 1.0) -> QFont:
    pixels, bold, italic = _FONT_SPECS[name]
    key = (name, pixels)
    if key not in _FONTS:
        f = QFont(QApplication.font())
        f.setPixelSize(pixels)
        f.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
        f.setItalic(italic)
        _FONTS[key] = f
    return _FONTS[key]


def cube_sides(type_name: str | None, ports) -> dict[str, str] | None:
    sides = CUBE_SIDES.get(type_name or "")
    if sides is None or {p.name for p in ports} != set(sides):
        return None
    return sides


def body_size(instance_id: str, type_label: str, ports, type_name: str | None = None):
    if cube_sides(type_name, ports) is not None:
        return 2 * CELL, 2 * CELL
    ins = [p for p in ports if p.direction == PortDirection.IN]
    outs = [p for p in ports if p.direction == PortDirection.OUT]
    n = max(len(ins), len(outs), 1)
    height = max(2, n) * CELL
    fm = QFontMetricsF(font("port"))
    side = max(
        [fm.horizontalAdvance(port_label(p.name)) for p in ports if p.name not in ("in", "out")]
        or [0]
    )
    need = 2 * side + 36
    return max(2, math.ceil(need / CELL)) * CELL, height


def port_layout(type_name: str | None, ports, w: float, h: float) -> dict:
    sides = cube_sides(type_name, ports)
    local = {}
    if sides is not None:
        for port in ports:
            dx, dy = _SIDES[sides[port.name]]
            local[port.name] = (dx * w / 2, dy * h / 2, -dx, -dy)
        return local
    ins = [p for p in ports if p.direction == PortDirection.IN]
    outs = [p for p in ports if p.direction == PortDirection.OUT]
    for group, x, inward in ((ins, -w / 2, 1.0), (outs, w / 2, -1.0)):
        for port, y in zip(group, side_offsets(len(group)), strict=True):
            local[port.name] = (x, y, inward, 0.0)
    return local


def orientation(rotation: float, flipped: bool) -> tuple[float, float, float, float]:
    a = math.radians(-rotation)
    c, s = math.cos(a), math.sin(a)
    if rotation % 90 == 0:
        c, s = round(c), round(s)
    fx = -1.0 if flipped else 1.0
    return c * fx, s * fx, -s, c


def snap_value(value: float, step: float) -> float:
    return round(value / step) * step


def marker_path(kind: PortKind, radius: float = PORT_RADIUS) -> QPainterPath:
    path = QPainterPath()
    r = radius
    if kind == PortKind.ELECTRICAL:
        r *= 0.9
        path.addRect(QRectF(-r, -r, 2 * r, 2 * r))
    elif kind == PortKind.FIBER:
        r *= 1.25
        path.moveTo(0, -r)
        path.lineTo(r, 0)
        path.lineTo(0, r)
        path.lineTo(-r, 0)
        path.closeSubpath()
    else:
        path.addEllipse(QPointF(0, 0), r, r)
    return path


_KIND_WORDS = {
    PortKind.FREE_SPACE: "free-space",
    PortKind.FIBER: "fiber",
    PortKind.ELECTRICAL: "electrical",
}


class ComponentItem(QGraphicsItem):
    LABEL_HEIGHT = 30.0

    def __init__(self, canvas, instance, ports, valid: bool) -> None:
        super().__init__()
        self.canvas = canvas
        self.instance_id = instance.id
        self.part = instance.part
        self.rotation_deg = 0.0
        self.flipped = False
        self.ports = ()
        self.valid = True
        self._port_states: dict[str, str] = {}
        self._hints: dict[str, str] = {}
        self._hover_port: str | None = None
        self._cube: dict[str, str] | None = None
        self._local: dict[str, tuple[float, float, float, float]] = {}
        self._w = 2 * CELL
        self._h = 2 * CELL
        self.type_name: str | None = None
        self.setFlags(
            QGraphicsItem.ItemIsSelectable
            | QGraphicsItem.ItemIsMovable
            | QGraphicsItem.ItemSendsGeometryChanges
        )
        self.setAcceptHoverEvents(True)
        self.setZValue(2)
        self.update_from(instance, ports, valid)

    @property
    def type_label(self) -> str:
        return type_name(self.type_name) or humanize_id(self.part.rsplit("/", 1)[-1])

    @property
    def display_name(self) -> str:
        return humanize_id(self.instance_id)

    def update_from(self, instance, ports, valid: bool) -> None:
        self.prepareGeometryChange()
        self.part = instance.part
        self.rotation_deg = float(instance.rotation)
        self.flipped = bool(instance.flipped)
        self.ports = tuple(ports)
        self.valid = valid
        document = getattr(self.canvas, "document", None)
        component = document.component(instance.id) if document is not None else None
        self.type_name = type(component).__name__ if component is not None else None
        self._layout()
        target = QPointF(instance.position[0] * CELL, instance.position[1] * CELL)
        if self.pos() != target:
            self.setPos(target)
        self.update()

    @staticmethod
    def _shows_label(name: str) -> bool:
        return name not in ("in", "out")

    def _layout(self) -> None:
        self._cube = cube_sides(self.type_name, self.ports)
        self._w, self._h = body_size(self.instance_id, self.type_label, self.ports, self.type_name)
        self._local = port_layout(self.type_name, self.ports, self._w, self._h)

    def _matrix(self) -> tuple[float, float, float, float]:
        return orientation(self.rotation_deg, self.flipped)

    def _map(self, x: float, y: float) -> QPointF:
        m11, m12, m21, m22 = self._matrix()
        return QPointF(m11 * x + m21 * y, m12 * x + m22 * y)

    def port_offset(self, name: str) -> QPointF | None:
        entry = self._local.get(name)
        return None if entry is None else self._map(entry[0], entry[1])

    def port_inward(self, name: str) -> QPointF | None:
        entry = self._local.get(name)
        return None if entry is None else self._map(entry[2], entry[3])

    def port_scene_position(self, name: str) -> QPointF | None:
        offset = self.port_offset(name)
        return None if offset is None else self.pos() + offset

    def port_at(self, scene_pos: QPointF, radius: float = PORT_HIT) -> str | None:
        best, best_d = None, radius
        for name in self._local:
            p = self.port_scene_position(name)
            d = math.dist((scene_pos.x(), scene_pos.y()), (p.x(), p.y()))
            if d <= best_d:
                best, best_d = name, d
        return best

    def port_spec(self, name: str):
        return next((p for p in self.ports if p.name == name), None)

    def set_port_state(self, name: str | None, state: str | None) -> None:
        if name is None:
            self._port_states.clear()
        elif state is None:
            self._port_states.pop(name, None)
        else:
            self._port_states[name] = state
        self.update()

    def set_hints(self, hints: dict[str, str]) -> None:
        if hints != self._hints:
            self._hints = dict(hints)
            self.update()

    def _body_path(self) -> QPainterPath:
        path = QPainterPath()
        path.addRoundedRect(QRectF(-self._w / 2, -self._h / 2, self._w, self._h), 6, 6)
        m11, m12, m21, m22 = self._matrix()
        return QTransform(m11, m12, m21, m22, 0, 0).map(path)

    def _outward(self, name: str) -> tuple[int, int]:
        d = self.port_inward(name)
        return (-round(d.x()), -round(d.y()))

    def _label_rect(self) -> tuple[QRectF, Qt.AlignmentFlag]:
        body = self._body_path().boundingRect()
        width = max(body.width(), 2.4 * CELL)
        h = self.LABEL_HEIGHT
        cx = body.center().x()
        downs = [self.port_offset(n).x() for n in self._local if self._outward(n) == (0, 1)]
        if not downs:
            return QRectF(cx - width / 2, body.bottom() + 4, width, h), Qt.AlignHCenter
        if not any(self._outward(n) == (0, -1) for n in self._local):
            return QRectF(cx - width / 2, body.top() - 4 - h, width, h), Qt.AlignHCenter
        left = max(downs) + 7
        return QRectF(left, body.bottom() + 4, width, h), Qt.AlignLeft

    def boundingRect(self) -> QRectF:
        rect = self._body_path().boundingRect().adjusted(-12, -12, 12, 12)
        return rect.united(self._label_rect()[0].adjusted(0, -2, 0, 4))

    def shape(self) -> QPainterPath:
        path = self._body_path()
        for name in self._local:
            p = self.port_offset(name)
            path.addEllipse(p, PORT_RADIUS + 1, PORT_RADIUS + 1)
        return path

    def hoverMoveEvent(self, event) -> None:
        name = self.port_at(event.scenePos())
        if name != self._hover_port:
            self._hover_port = name
            self.update()
        if name is None:
            long = type_name(self.type_name, long=True) or self.type_label
            self.setToolTip(f"{self.display_name}\n{long}")
        else:
            spec = self.port_spec(name)
            role = "input" if spec.direction == PortDirection.IN else "output"
            self.setToolTip(
                f"{self.display_name}, port {port_label(name)}\n"
                f"{_KIND_WORDS.get(spec.kind, '')} {role}. Drag from here to connect."
            )
        super().hoverMoveEvent(event)

    def hoverLeaveEvent(self, event) -> None:
        if self._hover_port is not None:
            self._hover_port = None
            self.update()
        super().hoverLeaveEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        self.canvas.item_activated.emit(self.instance_id)

    def itemChange(self, change, value):
        canvas = self.canvas
        if change == QGraphicsItem.ItemPositionChange and canvas is not None and canvas.snap:
            step = SNAP_CELLS * CELL
            return QPointF(snap_value(value.x(), step), snap_value(value.y(), step))
        if change == QGraphicsItem.ItemPositionHasChanged and canvas is not None:
            canvas.item_moved(self)
        return super().itemChange(change, value)

    def _text_angle(self) -> float:
        ang = -(self.rotation_deg % 360.0)
        while ang < -90:
            ang += 180
        while ang >= 90:
            ang -= 180
        return ang

    def _paint_icon(self, painter: QPainter, color: QColor, accent: QColor, gutter: float) -> None:
        try:
            from sequoia.gui.canvas.icons import ICON_TYPES, paint_icon
        except ImportError:
            return
        name = self.type_name
        if name is None or name not in ICON_TYPES or self.canvas.zoom < 0.12:
            return
        m11, m12, m21, m22 = self._matrix()
        if self._cube is not None:
            rect = QRectF(-self._w / 2, -self._h / 2, self._w, self._h).adjusted(8, 8, -8, -8)
        else:
            inset = max(gutter + 3.0, 4.0)
            rect = QRectF(-self._w / 2 + inset, -self._h / 2 + 3, self._w - 2 * inset, self._h - 6)
        painter.save()
        painter.setTransform(QTransform(m11, m12, m21, m22, 0, 0), True)
        paint_icon(painter, name, rect, color=color, accent=accent, fiber=name.startswith("Fiber"))
        painter.restore()

    def _paint_label(self, painter: QPainter, text_color: QColor, muted: QColor) -> None:
        zoom = self.canvas.zoom
        if zoom < HIDE_ALL_TEXT_BELOW or not label_visible("id", zoom):
            return
        rect, align = self._label_rect()
        fm_i = QFontMetricsF(font("id"))
        fm_t = QFontMetricsF(font("type"))
        lines = [(self.display_name, font("id"), fm_i, text_color)]
        if label_visible("type", zoom) and zoom >= 0.9:
            lines.append((self.type_label, font("type"), fm_t, muted))
        total = sum(fm.height() for _t, _f, fm, _c in lines)
        above = rect.bottom() < self._body_path().boundingRect().top()
        y = rect.bottom() - total if above else rect.top()
        for text, f, fm, color in lines:
            painter.setFont(f)
            painter.setPen(color)
            painter.drawText(
                QRectF(rect.left(), y, rect.width(), fm.height()),
                align | Qt.AlignTop,
                fm.elidedText(text, Qt.ElideRight, rect.width()),
            )
            y += fm.height()

    def _paint_port_text(self, painter, name, p, d, fm, ang) -> None:
        text = port_label(name)
        tw, th = fm.horizontalAdvance(text), fm.height()
        if self._cube is not None and self.rotation_deg % 90 == 0:
            if abs(d.x()) > 0.5:
                x = p.x() + d.x() * 5 - (tw if d.x() < 0 else 0)
                rect = QRectF(x, p.y() - 4 - th, tw, th)
            else:
                y = p.y() + d.y() * 4 - (th if d.y() < 0 else 0)
                rect = QRectF(p.x() + 5, y, tw, th)
            painter.drawText(rect, Qt.AlignCenter, text)
            return
        t = (math.cos(math.radians(ang)), math.sin(math.radians(ang)))
        painter.save()
        painter.translate(p + d * 7)
        painter.rotate(ang)
        forward = t[0] * d.x() + t[1] * d.y() >= 0
        x0 = 0.0 if forward else -tw
        painter.drawText(QRectF(x0, -th / 2, tw, th), Qt.AlignCenter, text)
        painter.restore()

    def paint(self, painter: QPainter, option, widget=None) -> None:
        tk = theme.current()
        painter.setRenderHint(QPainter.Antialiasing)
        severity = self.canvas.highlights.get(self.instance_id)
        body = self._body_path()
        text_color = QColor(tk["text"])
        muted = QColor(tk["text_muted"])
        accent = QColor(tk["accent"])
        surface = QColor(tk["surface"])
        marked = severity_color(severity)
        if self.isSelected() or marked is not None:
            ring = accent if marked is None else marked
            outline = QPainterPathStroker()
            outline.setWidth(6)
            outline.setJoinStyle(Qt.RoundJoin)
            halo = outline.createStroke(body).united(body)
            painter.setPen(QPen(ring, 1.5))
            painter.setBrush(Qt.NoBrush)
            painter.drawPath(halo.simplified())
        pen = QPen(QColor(tk["border"]), 1.0)
        if not self.valid:
            pen = QPen(QColor(tk["error"]), 1.2, Qt.DashLine)
        painter.setPen(pen)
        painter.setBrush(surface)
        painter.drawPath(body)
        if self.isSelected() or marked is not None:
            tint = QColor(accent if marked is None else marked)
            tint.setAlpha(20)
            painter.setPen(Qt.NoPen)
            painter.setBrush(tint)
            painter.drawPath(body)

        zoom = self.canvas.zoom
        f_port = font("port")
        fm_p = QFontMetricsF(f_port)
        show_ports = zoom >= HIDE_ALL_TEXT_BELOW and label_visible("port", zoom)
        shown = [
            p.name
            for p in self.ports
            if show_ports
            and p.name in self._local
            and self._shows_label(p.name)
            and fm_p.horizontalAdvance(port_label(p.name)) <= self._w / 2 - 6
        ]
        side = max([fm_p.horizontalAdvance(port_label(n)) for n in shown] or [0.0])
        ink = QColor(text_color)
        ink.setAlphaF(0.85)
        self._paint_icon(painter, ink, muted, 0.0 if self._cube is not None else side)
        self._paint_label(painter, text_color, muted)

        ang = self._text_angle()
        connected = self.canvas.connected_endpoints()
        error = QColor(tk["error"])
        for port in self.ports:
            name = port.name
            if name not in self._local:
                continue
            p = self.port_offset(name)
            state = self._port_states.get(name)
            hint = self._hints.get(name)
            hover = name == self._hover_port and self.canvas.dragging_from() is None
            big = hover or state == "valid"
            r = PORT_RADIUS * (1.25 if big else 1.0)
            painter.save()
            painter.translate(p)
            if hint == "no" and state is None:
                painter.setOpacity(0.4)
            ring = None
            if state == "invalid":
                ring = error
            elif big or hint == "ok":
                ring = accent
            if ring is not None:
                painter.setPen(QPen(ring, 1.5))
                painter.setBrush(Qt.NoBrush)
                painter.drawPath(marker_path(port.kind, r + 3.0))
            filled = f"{self.instance_id}.{name}" in connected
            painter.setPen(QPen(muted, 1.5))
            painter.setBrush(muted if filled else surface)
            painter.drawPath(marker_path(port.kind, r))
            painter.restore()
            if name in shown:
                painter.setFont(f_port)
                painter.setPen(muted)
                self._paint_port_text(painter, name, p, self.port_inward(name), fm_p, ang)


class ProbeItem(QGraphicsItem):
    def __init__(self, canvas, probe_id: str, part: str, link_id: str) -> None:
        super().__init__()
        self.canvas = canvas
        self.probe_id = probe_id
        self.part = part
        self.link_id = link_id
        self.setFlags(QGraphicsItem.ItemIsSelectable)
        self.setZValue(3)
        self.label = humanize_id(probe_id)
        self.setToolTip(f"{self.label}\nProbe on a link. Double-click to edit.")

    def boundingRect(self) -> QRectF:
        f = font("port", self.canvas.zoom)
        w = QFontMetricsF(f).horizontalAdvance(self.label)
        return QRectF(
            -9,
            -14 - QFontMetricsF(f).height() - 4,
            max(18.0, w + 8),
            18 + QFontMetricsF(f).height() + 14,
        )

    def shape(self) -> QPainterPath:
        path = QPainterPath()
        path.addRect(self.boundingRect())
        return path

    def mouseDoubleClickEvent(self, event) -> None:
        self.canvas.item_activated.emit(self.probe_id)

    def paint(self, painter: QPainter, option, widget=None) -> None:
        tk = theme.current()
        painter.setRenderHint(QPainter.Antialiasing)
        severity = self.canvas.highlights.get(self.probe_id)
        color = severity_color(severity) or QColor(tk["text_muted"])
        if self.isSelected():
            color = QColor(tk["accent"])
        tri = QPainterPath()
        tri.moveTo(0, 0)
        tri.lineTo(-5, -9)
        tri.lineTo(5, -9)
        tri.closeSubpath()
        painter.setPen(QPen(color, 1.2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        painter.setBrush(color)
        painter.drawPath(tri)
        painter.setFont(font("port", self.canvas.zoom))
        painter.setPen(QColor(tk["text"]))
        painter.drawText(QPointF(-8, -14), self.label)
