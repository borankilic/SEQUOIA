import math

from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QGraphicsView, QToolButton

from sequoia.components.base import PortDirection
from sequoia.gui import theme
from sequoia.gui.canvas.items import CELL
from sequoia.gui.canvas.scene import CanvasScene

PART_MIME = "application/x-sequoia-part"
MIN_ZOOM, MAX_ZOOM = 0.1, 4.0
READABLE_ZOOM = 0.55
MAX_GRID_DOTS = 40000
DOT_FADE_PX = (10.0, 22.0)


class CanvasView(QGraphicsView):
    status_message = Signal(str)

    def __init__(self, scene: CanvasScene, parent=None) -> None:
        super().__init__(scene, parent)
        self.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
        self.setDragMode(QGraphicsView.RubberBandDrag)
        self.setRubberBandSelectionMode(Qt.IntersectsItemShape)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.NoAnchor)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setFrameShape(QGraphicsView.NoFrame)
        self.setViewportUpdateMode(QGraphicsView.FullViewportUpdate)
        self.setAcceptDrops(True)
        self._space = False
        self._pan_last = None
        self._press_pos: QPoint | None = None
        self._panning_empty = False
        self._build_overlay()
        self._bound_scene: CanvasScene | None = None
        self._bind_scene(scene)

    def _bind_scene(self, scene) -> None:
        if self._bound_scene is not None:
            try:
                self._bound_scene.status_message.disconnect(self.status_message)
            except (RuntimeError, TypeError):
                pass
        self._bound_scene = scene
        if scene is not None:
            scene.status_message.connect(self.status_message)
            scene.set_zoom(self.zoom_level)

    def setScene(self, scene) -> None:
        super().setScene(scene)
        self._bind_scene(scene)

    def _notify_zoom(self) -> None:
        scene = self.scene()
        if scene is not None:
            scene.set_zoom(self.zoom_level)

    def set_snap(self, enabled: bool) -> None:
        self.scene().set_snap(enabled)

    @property
    def zoom_level(self) -> float:
        return self.transform().m11()

    def zoom_by(self, factor: float) -> None:
        target = min(MAX_ZOOM, max(MIN_ZOOM, self.zoom_level * factor))
        factor = target / self.zoom_level
        self.scale(factor, factor)
        self._notify_zoom()

    def _build_overlay(self) -> None:
        self.overlay = []
        for text, tip, slot in (
            ("+", "Zoom in", lambda: self.zoom_by(1.25)),
            ("\u2212", "Zoom out", lambda: self.zoom_by(0.8)),
            ("\u2922", "Fit everything in view", self.fit_to_content),
        ):
            button = QToolButton(self.viewport())
            button.setText(text)
            button.setToolTip(tip)
            button.setAutoRaise(False)
            button.setFixedSize(28, 28)
            button.setAccessibleName(tip)
            button.clicked.connect(slot)
            self.overlay.append(button)
        self._style_overlay()

    def _style_overlay(self) -> None:
        t = theme.current()
        sheet = (
            f"QToolButton{{background:{t['raised']};color:{t['text_muted']};"
            f"border:1px solid {t['border']};border-radius:6px;font-size:15px;padding:0px;}}"
            f"QToolButton:hover{{background:{t['hover']};color:{t['text']};}}"
            f"QToolButton:pressed{{background:{t['pressed']};}}"
            f"QToolButton:focus{{border:2px solid {t['focus']};}}"
        )
        for button in self.overlay:
            if button.styleSheet() != sheet:
                button.setStyleSheet(sheet)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        h = self.viewport().height()
        for i, button in enumerate(self.overlay):
            button.move(10, h - 10 - 30 * (len(self.overlay) - i) - 4 * (len(self.overlay) - i - 1))
            button.raise_()

    def pan_by(self, dx: float, dy: float) -> None:
        h, v = self.horizontalScrollBar(), self.verticalScrollBar()
        h.setValue(int(h.value() - dx))
        v.setValue(int(v.value() - dy))

    def wheelEvent(self, event) -> None:
        pixel = event.pixelDelta()
        ctrl = bool(event.modifiers() & (Qt.ControlModifier | Qt.MetaModifier))
        trackpad = (not pixel.isNull()) or event.phase() != Qt.NoScrollPhase
        if ctrl:
            dy = pixel.y() * 2 if not pixel.isNull() else event.angleDelta().y()
            if dy:
                self.zoom_by(1.0015**dy)
        elif trackpad:
            delta = pixel if not pixel.isNull() else event.angleDelta()
            self.pan_by(delta.x(), delta.y())
        else:
            dy = event.angleDelta().y()
            if dy:
                self.zoom_by(1.0015**dy)
        event.accept()

    def viewportEvent(self, event) -> bool:
        if event.type() == QEvent.NativeGesture and event.gestureType() == Qt.ZoomNativeGesture:
            self.zoom_by(1.0 + event.value())
            event.accept()
            return True
        return super().viewportEvent(event)

    def fit_to_content(self, min_zoom: float = MIN_ZOOM) -> None:
        rect = self.scene().itemsBoundingRect()
        if rect.isNull():
            self.resetTransform()
            self.centerOn(0, 0)
            self._notify_zoom()
            return
        padded = rect.adjusted(-CELL, -CELL, CELL, CELL)
        self.fitInView(padded, Qt.KeepAspectRatio)
        if self.zoom_level > 2.0:
            self.zoom_by(2.0 / self.zoom_level)
        elif self.zoom_level < max(min_zoom, MIN_ZOOM):
            zoom = max(min_zoom, MIN_ZOOM)
            self.resetTransform()
            self.scale(zoom, zoom)
            self.centerOn(self._source_side(padded))
        self._notify_zoom()

    def fit_readable(self) -> None:
        self.fit_to_content(READABLE_ZOOM)

    def _source_side(self, padded: QRectF) -> QPointF:
        vp = self.viewport().rect()
        w, h = vp.width() / self.zoom_level, vp.height() / self.zoom_level
        items = list(getattr(self.scene(), "component_items", {}).values())
        sources = [
            i for i in items if i.ports and all(p.direction != PortDirection.IN for p in i.ports)
        ]
        anchor = sources or sorted(items, key=lambda i: i.pos().x())[:1]
        x = min((i.sceneBoundingRect().left() for i in anchor), default=padded.left())
        y = sum(i.pos().y() for i in anchor) / len(anchor) if anchor else padded.center().y()
        cx = padded.center().x() if w >= padded.width() else max(padded.left(), x - CELL) + w / 2
        cx = min(cx, max(padded.right() - w / 2, padded.center().x()))
        if h >= padded.height():
            cy = padded.center().y()
        else:
            cy = min(max(y, padded.top() + h / 2), padded.bottom() - h / 2)
        return QPointF(cx, cy)

    def view_center_cells(self) -> tuple[float, float]:
        c = self.mapToScene(self.viewport().rect().center())
        return c.x() / CELL, c.y() / CELL

    def drawBackground(self, painter: QPainter, rect) -> None:
        t = theme.current()
        painter.fillRect(rect, QColor(t["canvas"]))
        if t["mode"] != self.property("theme_mode"):
            self.setProperty("theme_mode", t["mode"])
            self._style_overlay()
        if not all(map(math.isfinite, (rect.left(), rect.right(), rect.top(), rect.bottom()))):
            return
        spacing = self.zoom_level * CELL
        lo, hi = DOT_FADE_PX
        if spacing < lo:
            return
        left, right = math.floor(rect.left() / CELL), math.ceil(rect.right() / CELL)
        top, bottom = math.floor(rect.top() / CELL), math.ceil(rect.bottom() / CELL)
        if (right - left + 1) * (bottom - top + 1) > MAX_GRID_DOTS:
            return
        dot = QColor(t["grid"])
        dot.setAlphaF(min(1.0, (spacing - lo) / (hi - lo)))
        pen = QPen(dot, 2.0 if spacing >= 30 else 1.5)
        pen.setCosmetic(True)
        pen.setCapStyle(Qt.RoundCap)
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setPen(pen)
        cols, rows = range(left, right + 1), range(top, bottom + 1)
        painter.drawPoints([QPointF(i * CELL, j * CELL) for i in cols for j in rows])
        painter.restore()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._space = True
            self.viewport().setCursor(Qt.OpenHandCursor)
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._space = False
            self.viewport().unsetCursor()
            event.accept()
            return
        super().keyReleaseEvent(event)

    def mousePressEvent(self, event) -> None:
        pos = event.position().toPoint()
        if event.button() == Qt.MiddleButton or (event.button() == Qt.LeftButton and self._space):
            self._pan_last = pos
            self.viewport().setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        shift = bool(event.modifiers() & Qt.ShiftModifier)
        if (
            event.button() == Qt.LeftButton
            and not shift
            and self.itemAt(pos) is None
            and self.scene() is not None
            and self.scene().link_editor is None
        ):
            self._press_pos = pos
            self._panning_empty = False
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        pos = event.position().toPoint()
        if self._press_pos is not None:
            if not self._panning_empty and (pos - self._press_pos).manhattanLength() > 3:
                self._panning_empty = True
                self.viewport().setCursor(Qt.ClosedHandCursor)
                self._pan_last = self._press_pos
            if self._panning_empty:
                delta = pos - self._pan_last
                self._pan_last = pos
                self.pan_by(delta.x(), delta.y())
            event.accept()
            return
        if self._pan_last is not None:
            delta = pos - self._pan_last
            self._pan_last = pos
            self.pan_by(delta.x(), delta.y())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._press_pos is not None:
            if not self._panning_empty and self.scene() is not None:
                self.scene().clearSelection()
            self._press_pos = None
            self._panning_empty = False
            self._pan_last = None
            self.viewport().unsetCursor()
            event.accept()
            return
        if self._pan_last is not None:
            self._pan_last = None
            if self._space:
                self.viewport().setCursor(Qt.OpenHandCursor)
            else:
                self.viewport().unsetCursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasFormat(PART_MIME):
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:
        if event.mimeData().hasFormat(PART_MIME):
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event) -> None:
        mime = event.mimeData()
        if not mime.hasFormat(PART_MIME):
            super().dropEvent(event)
            return
        ref = bytes(mime.data(PART_MIME)).decode("utf-8").strip()
        point = self.mapToScene(event.position().toPoint())
        self.scene().add_part(ref, (point.x() / CELL, point.y() / CELL), point)
        event.acceptProposedAction()
        self.setFocus()
