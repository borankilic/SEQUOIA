from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from PySide6.QtCore import QEvent, QPointF, QRectF, QSettings, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from sequoia.gui import theme
from sequoia.gui.recipes import START_CHOICES
from sequoia.setup.io import load_setup
from sequoia.setup.model import Setup

BOX_W = 2.0
BOX_H = 1.5
THUMB_SIZE = QSize(344, 176)
THUMB_ASPECT = THUMB_SIZE.height() / THUMB_SIZE.width()
CARD_MIN = 264
CARD_MAX = 360
CARD_PAD = 8
GAP = 16
INDENT = 12
SIDE_WIDTH = 336
MAX_RECENT_SHOWN = 8
ORDER = [
    "laser_power_meter",
    "malus_law",
    "beam_expander",
    "mach_zehnder",
    "laser_fiber_coupling",
    "spdc_car",
    "hbt_heralded",
    "hom",
    "bell_test",
]
ACRONYMS = {
    w.lower(): w for w in ("HBT", "HOM", "CHSH", "PPKTP", "SPDC", "CW", "ND", "SMF", "MZI", "SNSPD")
}


@dataclass(frozen=True)
class Template:
    name: str
    description: str
    path: Path
    tags: tuple[str, ...] = field(default_factory=tuple)


def default_templates_root() -> Path:
    packaged = Path(__file__).resolve().parents[3] / "templates"
    return packaged if packaged.is_dir() else Path("templates")


def display_title(name: str) -> str:
    words = [ACRONYMS.get(w.lower(), w) for w in name.replace("_", " ").split()]
    text = " ".join(words)
    return text[:1].upper() + text[1:] if text[:1].islower() else text


def _tags(setup: Setup) -> tuple[str, ...]:
    parts = [instance.part for instance in setup.instances]
    categories = {part.split("/", 1)[0] for part in parts}
    tags = []
    if "nonlinear" in categories:
        tags.append("photon pairs")
    if any(("spad" in part or "snspd" in part) for part in parts):
        tags.append("single photons")
    if "electronics" in categories:
        tags.append("time tagging")
    if "polarization" in categories:
        tags.append("polarization")
    if not tags:
        tags.append("classical")
    if any(link.kind == "fiber" for link in setup.links):
        tags.append("fiber")
    return tuple(tags)


def discover_templates(root: Path) -> list[Template]:
    root = Path(root)
    if not root.is_dir():
        return []
    templates = []
    for path in sorted(list(root.glob("*.yaml")) + list(root.glob("*.yml"))):
        try:
            setup = load_setup(path)
        except Exception:
            continue
        templates.append(
            Template(
                display_title(setup.name or path.stem),
                setup.description.strip(),
                path,
                _tags(setup),
            )
        )

    def key(template: Template):
        stem = template.path.stem
        return (ORDER.index(stem) if stem in ORDER else len(ORDER), stem)

    return sorted(templates, key=key)


@cache
def part_types(library_root: Path) -> dict[str, str]:
    from sequoia.library.store import Library

    return {info.ref: info.type for info in Library(library_root).index() if info.type}


def box_size(rotation: float) -> tuple[float, float]:
    if round(rotation) % 180 == 90:
        return BOX_H, BOX_W
    return BOX_W, BOX_H


def _link_path(a: QPointF, b: QPointF, curved: bool) -> QPainterPath:
    path = QPainterPath(a)
    dx, dy = b.x() - a.x(), b.y() - a.y()
    horizontal = abs(dx) >= abs(dy)
    if curved:
        if horizontal:
            path.cubicTo(QPointF(a.x() + dx / 2, a.y()), QPointF(b.x() - dx / 2, b.y()), b)
        else:
            path.cubicTo(QPointF(a.x(), a.y() + dy / 2), QPointF(b.x(), b.y() - dy / 2), b)
        return path
    if abs(dx) < 0.5 or abs(dy) < 0.5:
        path.lineTo(b)
        return path
    if horizontal:
        corners = [QPointF(a.x() + dx / 2, a.y()), QPointF(a.x() + dx / 2, b.y())]
    else:
        corners = [QPointF(a.x(), a.y() + dy / 2), QPointF(b.x(), a.y() + dy / 2)]
    points = [a, *corners, b]
    r = min(5.0, abs(dx) / 4, abs(dy) / 4)
    for prev, corner, nxt in zip(points, points[1:], points[2:], strict=False):
        into = corner - prev
        out = nxt - corner
        n_in = max(abs(into.x()), abs(into.y()))
        n_out = max(abs(out.x()), abs(out.y()))
        path.lineTo(corner - into * (r / n_in))
        path.quadTo(corner, corner + out * (r / n_out))
    path.lineTo(b)
    return path


def render_thumbnail(
    setup: Setup,
    size: QSize = THUMB_SIZE,
    ratio: float = 2.0,
    *,
    types: dict[str, str] | None = None,
    colors: dict[str, str] | None = None,
) -> QPixmap:
    from sequoia.gui.canvas.icons import paint_icon

    t = colors or theme.tokens()
    if types is None:
        types = part_types(default_templates_root().parent / "library")
    pixmap = QPixmap(int(size.width() * ratio), int(size.height() * ratio))
    pixmap.setDevicePixelRatio(ratio)
    pixmap.fill(Qt.GlobalColor.transparent)
    background = QColor(t["canvas"])
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(background)
    painter.drawRoundedRect(QRectF(0, 0, size.width(), size.height()), 6, 6)
    dots = QColor(t["grid"])
    painter.setPen(QPen(dots, 1.2))
    for gx in range(12, int(size.width()), 16):
        for gy in range(12, int(size.height()), 16):
            painter.drawPoint(QPointF(gx, gy))
    if not setup.instances:
        painter.end()
        return pixmap
    boxes = {}
    for instance in setup.instances:
        w, h = box_size(instance.rotation)
        x, y = instance.position
        boxes[instance.id] = (instance, QRectF(x - w / 2, y - h / 2, w, h))
    left = min(r.left() for _, r in boxes.values())
    right = max(r.right() for _, r in boxes.values())
    top = min(r.top() for _, r in boxes.values())
    bottom = max(r.bottom() for _, r in boxes.values())
    pad = 16.0
    avail_w = size.width() - 2 * pad
    avail_h = size.height() - 2 * pad
    scale = min(avail_w / (right - left), avail_h / (bottom - top), 16.0)
    off_x = pad + (avail_w - (right - left) * scale) / 2 - left * scale
    off_y = pad + (avail_h - (bottom - top) * scale) / 2 - top * scale

    def point(x: float, y: float) -> QPointF:
        return QPointF(off_x + x * scale, off_y + y * scale)

    beam = QColor(t["text_muted"])
    for link in setup.links:
        src = boxes.get(link.src.split(".")[0])
        dst = boxes.get(link.dst.split(".")[0])
        if src is None or dst is None:
            continue
        pen = QPen(beam, {"fiber": 2.2, "cable": 1.0}.get(link.kind, 1.2))
        if link.kind == "cable":
            pen.setStyle(Qt.PenStyle.CustomDashLine)
            pen.setDashPattern([3.0, 2.5])
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        a, b = point(*src[0].position), point(*dst[0].position)
        path = _link_path(a, b, False)
        painter.drawPath(path)
        if link.kind == "fiber":
            painter.setPen(QPen(background, 0.8))
            painter.drawPath(path)
    ink = QColor(t["text"])
    for instance, rect in boxes.values():
        side = min(40.0, max(18.0, min(rect.width(), rect.height()) * scale * 2.0))
        center = point(*instance.position)
        target = QRectF(center.x() - side / 2, center.y() - side / 2, side, side)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(background)
        painter.drawRoundedRect(target.adjusted(-1, -1, 1, 1), 3, 3)
        type_name = types.get(instance.part, "")
        painter.save()
        painter.translate(center)
        painter.rotate(instance.rotation)
        if instance.flipped:
            painter.scale(-1.0, 1.0)
        painter.translate(-center)
        paint_icon(
            painter,
            type_name,
            target,
            color=ink,
            accent=beam,
            fiber=type_name.startswith("Fiber"),
        )
        painter.restore()
    painter.end()
    return pixmap


def first_sentence(text: str) -> str:
    text = " ".join(text.split())
    for i, ch in enumerate(text):
        if ch == "." and (i + 1 == len(text) or text[i + 1] == " "):
            text = text[: i + 1]
            break
    return text


def elide_lines(text: str, metrics: QFontMetrics, width: int, lines: int) -> list[str]:
    words = text.split()
    out: list[str] = []
    while words and len(out) < lines:
        line = words.pop(0)
        while words and metrics.horizontalAdvance(f"{line} {words[0]}") <= width:
            line = f"{line} {words.pop(0)}"
        out.append(line)
    if words and out:
        out[-1] = metrics.elidedText(
            f"{out[-1]} {' '.join(words)}", Qt.TextElideMode.ElideRight, width
        )
    return [metrics.elidedText(line, Qt.TextElideMode.ElideRight, width) for line in out]


class ElidedLabel(QLabel):
    def __init__(self, text: str = "", parent: QWidget | None = None, lines: int = 1) -> None:
        super().__init__(parent)
        self.full_text = text
        self.lines = lines
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setText(text)
        if lines > 1:
            self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if self.lines > 1 and event.type() in (
            QEvent.Type.FontChange,
            QEvent.Type.StyleChange,
        ):
            self._elide()

    def set_full_text(self, text: str) -> None:
        self.full_text = text
        self._elide()

    def minimumSizeHint(self) -> QSize:
        return QSize(0, super().minimumSizeHint().height())

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._elide()

    def _elide(self) -> None:
        if self.lines > 1:
            height = self.lines * self.fontMetrics().lineSpacing() + 2
            if self.minimumHeight() != height or self.maximumHeight() != height:
                self.setFixedHeight(height)
            elided = "\n".join(
                elide_lines(self.full_text, self.fontMetrics(), max(1, self.width()), self.lines)
            )
            if elided.replace("\n", " ") == self.full_text:
                if elided != self.text():
                    self.setText(elided)
                self.setToolTip("")
                return
        else:
            elided = self.fontMetrics().elidedText(
                self.full_text, Qt.TextElideMode.ElideRight, max(0, self.width())
            )
        if elided != self.text():
            self.setText(elided)
        self.setToolTip(self.full_text if elided != self.full_text else "")


class TemplateCard(QFrame):
    clicked = Signal(str)

    def __init__(self, template: Template, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.template = template
        self.setObjectName("card")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(template.name)
        self.setAccessibleDescription(template.description)
        self.setToolTip(" ".join(template.description.split()) or template.name)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(CARD_PAD, CARD_PAD, CARD_PAD, CARD_PAD + 4)
        layout.setSpacing(0)
        self.thumbnail = QLabel(self)
        self.thumbnail.setObjectName("thumb")
        self.thumbnail.setScaledContents(True)
        self.title = QLabel(self)
        self.title.setObjectName("cardTitle")
        self.desc = QLabel(self)
        self.desc.setObjectName("muted")
        self.desc.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.tags = QLabel(self)
        self.tags.setObjectName("tags")
        body = QVBoxLayout()
        body.setContentsMargins(6, 12, 6, 0)
        body.setSpacing(4)
        body.addWidget(self.title)
        body.addWidget(self.desc)
        body.addStretch(1)
        body.addSpacing(6)
        body.addWidget(self.tags)
        layout.addWidget(self.thumbnail)
        layout.addLayout(body, 1)
        for child in (self.thumbnail, self.title, self.desc, self.tags):
            child.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.set_width(CARD_MIN)

    def set_thumbnail(self, pixmap: QPixmap) -> None:
        self.thumbnail.setPixmap(pixmap)

    def set_width(self, width: int) -> None:
        self.setFixedWidth(width)
        inner = width - 2 * CARD_PAD
        self.thumbnail.setFixedSize(inner, round(inner * THUMB_ASPECT))
        text_w = inner - 12
        title_lines = elide_lines(self.template.name, self.title.fontMetrics(), text_w, 2)
        self.title.setText("\n".join(title_lines))
        sentence = first_sentence(self.template.description)
        desc_lines = elide_lines(sentence, self.desc.fontMetrics(), text_w, 4 - len(title_lines))
        self.desc.setText("\n".join(desc_lines))
        shown = []
        for tag in self.template.tags:
            candidate = " · ".join([*shown, tag.capitalize()])
            if self.tags.fontMetrics().horizontalAdvance(candidate) > text_w:
                break
            shown.append(tag.capitalize())
        self.tags.setText(" · ".join(shown))

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.clicked.emit(str(self.template.path))
            return
        super().keyPressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(
            event.position().toPoint()
        ):
            self.clicked.emit(str(self.template.path))
        super().mouseReleaseEvent(event)


class TaskButton(QPushButton):
    def __init__(self, label: str, detail: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("variant", "quiet")
        self.setObjectName("task")
        self.setAccessibleName(label)
        self.setAccessibleDescription(detail)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 7, 12, 7)
        layout.setSpacing(1)
        self.label = QLabel(label, self)
        self.label.setObjectName("taskLabel")
        detail_text = detail[:1].upper() + detail[1:]
        self.detail = ElidedLabel(detail_text, self, lines=2)
        self.detail.setObjectName("muted")
        layout.addWidget(self.label)
        layout.addWidget(self.detail)
        for child in (self.label, self.detail):
            child.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:
        hint = self.layout().sizeHint()
        return QSize(self.label.sizeHint().width() + 24, hint.height())

    def minimumSizeHint(self) -> QSize:
        return QSize(self.label.sizeHint().width() + 24, self.layout().sizeHint().height())


class RecentRow(QWidget):
    def __init__(self, name: str, where: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(INDENT - 2, 6, INDENT, 6)
        layout.setSpacing(1)
        self.name = ElidedLabel(name, self)
        self.name.setObjectName("taskLabel")
        self.where = ElidedLabel(where, self)
        self.where.setObjectName("muted")
        layout.addWidget(self.name)
        layout.addWidget(self.where)


def setup_display_name(path: Path) -> str:
    try:
        name = load_setup(path).name
    except Exception:
        name = ""
    return display_title(name or path.stem)


class StartScreen(QWidget):
    new_requested = Signal()
    open_requested = Signal()
    path_requested = Signal(str)
    template_requested = Signal(str)
    recipe_requested = Signal(str, str)

    def __init__(
        self,
        templates_root: Path | None = None,
        settings: QSettings | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("SEQUOIA")
        self.settings = settings
        if self.settings is None:
            from sequoia.gui.main_window import make_settings

            self.settings = make_settings()
        root = templates_root if templates_root is not None else default_templates_root()
        self.templates_root = Path(root)
        self.templates = discover_templates(root)
        self.cards: list[TemplateCard] = []
        self.choices: dict[str, QPushButton] = {}
        self._columns = 0
        self._card_width = 0
        self._build()
        self._restyle()
        app = QApplication.instance()
        if app is not None:
            app.styleHints().colorSchemeChanged.connect(self._scheme_changed)
        QShortcut(QKeySequence.StandardKey.New, self, self.new_requested.emit)
        QShortcut(QKeySequence.StandardKey.Open, self, self.open_requested.emit)
        QShortcut(QKeySequence.StandardKey.Find, self, self.search.setFocus)
        self.resize(1280, 800)
        self.new_button.setFocus()

    def _mode(self) -> bool | None:
        app = QApplication.instance()
        mode = app.property("sequoia_theme") if app is not None else None
        return None if not mode else mode == "dark"

    def _scheme_changed(self, _scheme) -> None:
        QTimer.singleShot(0, self, self._restyle)

    def _restyle(self) -> None:
        t = theme.tokens(self._mode())
        self.colors = t
        self.setPalette(theme.palette(t))
        self.setStyleSheet(theme.stylesheet(t) + start_style(t))
        types = part_types(self.templates_root.parent / "library")
        if not types:
            types = part_types(default_templates_root().parent / "library")
        for card in self.cards:
            try:
                setup = load_setup(card.template.path)
                card.set_thumbnail(render_thumbnail(setup, types=types, colors=t))
            except Exception:
                pass

    def _heading(self, text: str, parent: QWidget) -> QLabel:
        label = QLabel(text, parent)
        label.setObjectName("heading")
        label.setIndent(INDENT)
        return label

    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 28, 32, 0)
        outer.setSpacing(24)

        header = QHBoxLayout()
        header.setContentsMargins(12, 0, 0, 0)
        header.setSpacing(8)
        brand = QVBoxLayout()
        brand.setSpacing(2)
        title = QLabel("SEQUOIA", self)
        title.setObjectName("display")
        font = title.font()
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 2.0)
        title.setFont(font)
        subtitle = QLabel(
            "Model a quantum-optics setup part by part and check it before it goes on the table.",
            self,
        )
        subtitle.setObjectName("muted")
        brand.addWidget(title)
        brand.addWidget(subtitle)
        self.open_button = QPushButton("Open project…", self)
        self.open_button.setToolTip("Open a saved setup file (Ctrl+O)")
        self.new_button = QPushButton("New project", self)
        self.new_button.setProperty("variant", "primary")
        self.new_button.setToolTip("Start from an empty canvas (Ctrl+N)")
        self.new_button.setDefault(True)
        for button in (self.open_button, self.new_button):
            button.setMinimumWidth(button.sizeHint().width())
            button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.new_button.clicked.connect(self.new_requested)
        self.open_button.clicked.connect(self.open_requested)
        header.addLayout(brand, 1)
        header.addWidget(self.open_button, 0, Qt.AlignmentFlag.AlignVCenter)
        header.addWidget(self.new_button, 0, Qt.AlignmentFlag.AlignVCenter)
        outer.addLayout(header)

        body = QHBoxLayout()
        body.setSpacing(28)
        outer.addLayout(body, 1)

        side_scroll = QScrollArea(self)
        side_scroll.setObjectName("side")
        side_scroll.setWidgetResizable(True)
        side_scroll.setFrameShape(QFrame.Shape.NoFrame)
        side_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        side_scroll.setFixedWidth(SIDE_WIDTH)
        side = QWidget(side_scroll)
        side.setObjectName("holder")
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(0, 0, 14, 24)
        side_layout.setSpacing(0)
        side_layout.addWidget(self._heading("Start with a task", side))
        task_hint = QLabel("Opens a matching template and its results view.", side)
        task_hint.setObjectName("muted")
        task_hint.setWordWrap(True)
        task_hint.setIndent(INDENT)
        side_layout.addSpacing(2)
        side_layout.addWidget(task_hint)
        side_layout.addSpacing(10)
        for choice in START_CHOICES:
            path = ""
            if choice.template is not None:
                found = self.templates_root / f"{choice.template}.yaml"
                if not found.is_file():
                    continue
                path = str(found)
            button = TaskButton(choice.label, choice.detail, side)
            button.setToolTip(f"Opens with the '{choice.task}' results")
            button.clicked.connect(
                lambda _c=False, p=path, t=choice.task: self.recipe_requested.emit(p, t)
            )
            self.choices[choice.label] = button
            side_layout.addWidget(button)
        side_layout.addSpacing(24)
        side_layout.addWidget(self._heading("Recent projects", side))
        side_layout.addSpacing(6)
        self.recent_list = QListWidget(side)
        self.recent_list.setObjectName("recent")
        self.recent_list.setFrameShape(QFrame.Shape.NoFrame)
        self.recent_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.recent_list.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.recent_list.itemActivated.connect(self._recent_activated)
        self.recent_list.itemDoubleClicked.connect(self._recent_activated)
        self.recent_empty = QLabel("No recent projects yet.", side)
        self.recent_empty.setObjectName("muted")
        self.recent_empty.setIndent(INDENT)
        self.recent_missing = QLabel(side)
        self.recent_missing.setObjectName("muted")
        self.recent_missing.setIndent(INDENT)
        self.recent_missing.setWordWrap(True)
        side_layout.addWidget(self.recent_empty)
        side_layout.addWidget(self.recent_list)
        side_layout.addSpacing(4)
        side_layout.addWidget(self.recent_missing)
        side_layout.addStretch(1)
        side_scroll.setWidget(side)
        body.addWidget(side_scroll)

        main = QWidget(self)
        main_layout = QVBoxLayout(main)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        bar = QHBoxLayout()
        bar.setSpacing(12)
        heading = self._heading("Templates", main)
        heading.setIndent(0)
        self.template_count = QLabel(main)
        self.template_count.setObjectName("count")
        self.search = QLineEdit(main)
        self.search.setPlaceholderText("Filter templates")
        self.search.setClearButtonEnabled(True)
        self.search.setFixedWidth(240)
        self.search.setAccessibleName("Filter templates")
        self.search.textChanged.connect(self._filter)
        bar.addWidget(heading, 0, Qt.AlignmentFlag.AlignBaseline)
        bar.addWidget(self.template_count, 0, Qt.AlignmentFlag.AlignBaseline)
        bar.addStretch(1)
        bar.addWidget(self.search)
        main_layout.addLayout(bar)
        hint = QLabel(
            "Each template opens as a new untitled project; the shipped file is never changed.",
            main,
        )
        hint.setObjectName("muted")
        main_layout.addSpacing(2)
        main_layout.addWidget(hint)
        main_layout.addSpacing(14)
        self.scroll = QScrollArea(main)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setObjectName("templates")
        holder = QWidget(self.scroll)
        holder.setObjectName("holder")
        self.grid = QGridLayout(holder)
        self.grid.setContentsMargins(0, 0, 0, 32)
        self.grid.setHorizontalSpacing(GAP)
        self.grid.setVerticalSpacing(GAP)
        self.grid.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        for template in self.templates:
            card = TemplateCard(template, holder)
            card.clicked.connect(self.template_requested)
            self.cards.append(card)
        self.no_match = QLabel(holder)
        self.no_match.setObjectName("muted")
        self.no_match.hide()
        if not self.templates:
            self.no_match.setText(f"No templates found in {self.templates_root}.")
            self.no_match.show()
        self.scroll.setWidget(holder)
        self.scroll.viewport().installEventFilter(self)
        main_layout.addWidget(self.scroll, 1)
        body.addWidget(main, 1)

        self.refresh_recent()
        self._filter("")

    def eventFilter(self, watched, event) -> bool:
        if watched is self.scroll.viewport() and event.type() == QEvent.Type.Resize:
            self._layout_cards()
        return super().eventFilter(watched, event)

    def visible_cards(self) -> list[TemplateCard]:
        words = self.search.text().lower().split()
        shown = []
        for card in self.cards:
            t = card.template
            hay = " ".join((t.name, t.description, " ".join(t.tags), t.path.stem)).lower()
            if all(w in hay for w in words):
                shown.append(card)
        return shown

    def _filter(self, text: str) -> None:
        shown = self.visible_cards()
        total = len(self.cards)
        self.template_count.setText(
            f"{total}" if len(shown) == total else f"{len(shown)} of {total}"
        )
        if self.cards:
            self.no_match.setText(f"No template matches “{text.strip()}”.")
            self.no_match.setVisible(not shown)
        self._columns = 0
        self._layout_cards()

    def _layout_cards(self) -> None:
        avail = self.scroll.viewport().width() - 2
        columns = max(1, (avail + GAP) // (CARD_MIN + GAP))
        width = max(CARD_MIN, min(CARD_MAX, (avail - GAP * (columns - 1)) // columns))
        shown = self.visible_cards()
        if width != self._card_width:
            self._card_width = width
            for card in self.cards:
                card.set_width(width)
        if (
            columns == self._columns
            and all(self.grid.indexOf(card) >= 0 for card in shown)
            and self.grid.count() == len(shown) + (1 if self.no_match.isVisible() else 0)
        ):
            return
        self._columns = columns
        while self.grid.count():
            self.grid.takeAt(0)
        for card in self.cards:
            card.setVisible(card in shown)
        for index, card in enumerate(shown):
            self.grid.addWidget(card, index // columns, index % columns)
        if self.no_match.isVisible():
            self.grid.addWidget(self.no_match, 0, 0, 1, max(1, columns))

    def recent_paths(self) -> list[str]:
        value = self.settings.value("recent_files", [])
        if isinstance(value, str):
            value = [value]
        return [str(p) for p in (value or [])]

    def refresh_recent(self) -> None:
        self.recent_list.clear()
        missing = []
        for path in self.recent_paths():
            p = Path(path)
            if not p.is_file():
                missing.append(p.name)
                continue
            if self.recent_list.count() >= MAX_RECENT_SHOWN:
                break
            name = setup_display_name(p)
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, path)
            item.setData(Qt.ItemDataRole.AccessibleTextRole, name)
            item.setToolTip(path)
            row = RecentRow(name, f"{p.parent.name}/{p.name}", self.recent_list.viewport())
            item.setSizeHint(QSize(0, row.sizeHint().height()))
            self.recent_list.addItem(item)
            self.recent_list.setItemWidget(item, row)
        self.recent_list.setFixedHeight(
            sum(self.recent_list.sizeHintForRow(i) for i in range(self.recent_list.count())) + 4
        )
        empty = self.recent_list.count() == 0
        self.recent_empty.setVisible(empty)
        self.recent_list.setVisible(not empty)
        self.recent_missing.setText(
            "Missing, not shown: " + ", ".join(missing[:3]) + (" …" if len(missing) > 3 else "")
            if missing
            else ""
        )
        self.recent_missing.setVisible(bool(missing))

    def recent_names(self) -> list[str]:
        return [
            self.recent_list.itemWidget(self.recent_list.item(i)).name.full_text
            for i in range(self.recent_list.count())
        ]

    def _recent_activated(self, item: QListWidgetItem) -> None:
        self.path_requested.emit(str(item.data(Qt.ItemDataRole.UserRole)))

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not isinstance(
            self.focusWidget(), (QPushButton, QListWidget, TemplateCard, QLineEdit)
        ):
            self.new_requested.emit()
            return
        super().keyPressEvent(event)


def start_style(t: dict[str, str]) -> str:
    return f"""
StartScreen {{ background: {t["window"]}; }}
QLabel {{ color: {t["text"]}; background: transparent; }}
QLabel#display {{ font-size: {theme.TYPE["display"]}px; font-weight: 600; }}
QLabel#heading {{ color: {t["text_muted"]}; font-size: {theme.TYPE["section"]}px;
  font-weight: {theme.WEIGHT["section"]}; }}
QLabel#muted {{ color: {t["text_muted"]}; font-size: {theme.TYPE["body"]}px; }}
QLabel#count {{ color: {t["text_muted"]}; font-size: {theme.TYPE["caption"]}px; }}
QLabel#taskLabel {{ font-size: {theme.TYPE["label"]}px; font-weight: 600; }}
QLabel#cardTitle {{ font-size: 14px; font-weight: 600; }}
QLabel#tags {{ color: {t["text_muted"]}; font-size: {theme.TYPE["caption"]}px;
  font-weight: 600; }}
QScrollArea#templates, QScrollArea#side, QWidget#holder {{ background: transparent; }}
QFrame#card {{ background: {t["surface"]}; border: 1px solid {t["border"]};
  border-radius: {theme.RADIUS_CARD}px; padding: 1px; }}
QFrame#card:hover {{ border-color: {t["border_strong"]}; }}
QFrame#card:focus {{ border: 2px solid {t["focus"]}; padding: 0px; }}
QPushButton#task {{ text-align: left; padding: 0px; border-radius: {theme.RADIUS}px; }}
QPushButton#task:focus {{ padding: 0px; }}
QListWidget#recent {{ background: transparent; border: 2px solid transparent; padding: 0px;
  outline: 0; }}
QListWidget#recent:focus {{ border: 2px solid {t["focus"]}; border-radius: {theme.RADIUS}px; }}
QListWidget#recent::item {{ border-radius: {theme.RADIUS}px; }}
QListWidget#recent::item:hover {{ background: {t["hover"]}; }}
QListWidget#recent::item:selected {{ background: {t["accent_soft"]}; color: {t["text"]}; }}
"""
