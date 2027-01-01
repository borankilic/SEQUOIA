import atexit
import math
import re
import weakref
from collections.abc import Callable, Sequence

import numpy as np
import pyqtgraph as pg
import shiboken6
from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import QIntValidator, QKeySequence, QPainter
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QHBoxLayout,
    QLayout,
    QLineEdit,
    QMenu,
    QSplitter,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from sequoia.fock.analysis import format_state
from sequoia.fock.circuit import FockError

BAR_LIMIT = 40
ROWS_SHOWN = 500
MAX_COLUMN = 240
_COND = re.compile(r"^\s*(\d+)\s*(==|=|!=|>=|<=|>|<)\s*(\d+)\s*$")
_NAMED = re.compile(r"^\s*([A-Za-z_][\w.]*)\s*(==|=|!=|>=|<=|>|<)\s*(\d+)\s*$")
_FLOW_LAYOUTS: "weakref.WeakSet[FlowLayout]" = weakref.WeakSet()


def release_flow_layouts() -> None:
    for layout in list(_FLOW_LAYOUTS):
        if shiboken6.isValid(layout):
            layout._items.clear()
            shiboken6.delete(layout)
    _FLOW_LAYOUTS.clear()


atexit.register(release_flow_layouts)


class FlowLayout(QLayout):
    def __init__(self, parent: QWidget | None = None, margins=(6, 4, 6, 4), spacing=(8, 4)) -> None:
        super().__init__(parent)
        self._items = []
        self._h, self._v = spacing
        self._hfw: tuple[int, int] | None = None
        self.setContentsMargins(*margins)
        _FLOW_LAYOUTS.add(self)

    def add(self, *widgets: QWidget) -> QWidget:
        if len(widgets) == 1:
            self.addWidget(widgets[0])
            return widgets[0]
        box = QWidget()
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        for w in widgets:
            row.addWidget(w)
        self.addWidget(box)
        return box

    def addItem(self, item) -> None:
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int):
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self) -> Qt.Orientation:
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        if self._hfw is None or self._hfw[0] != width:
            self._hfw = (width, self._place(QRect(0, 0, width, 0), False))
        return self._hfw[1]

    def invalidate(self) -> None:
        self._hfw = None
        if shiboken6.isValid(self):
            super().invalidate()

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        self._place(rect, True)

    def _shown(self):
        return [i for i in self._items if not i.isEmpty()]

    def sizeHint(self) -> QSize:
        m = self.contentsMargins()
        items = self._shown()
        w = sum(i.sizeHint().width() for i in items) + self._h * max(len(items) - 1, 0)
        h = max((i.sizeHint().height() for i in items), default=0)
        return QSize(w + m.left() + m.right(), h + m.top() + m.bottom())

    def minimumSize(self) -> QSize:
        m = self.contentsMargins()
        size = QSize(0, 0)
        for i in self._shown():
            size = size.expandedTo(i.minimumSize())
        return size + QSize(m.left() + m.right(), m.top() + m.bottom())

    def _place(self, rect: QRect, apply: bool) -> int:
        m = self.contentsMargins()
        left, top = rect.x() + m.left(), rect.y() + m.top()
        width = max(rect.width() - m.left() - m.right(), 1)
        rows, row, x = [], [], 0
        for item in self._shown():
            hint, low = item.sizeHint(), item.minimumSize()
            w = max(min(hint.width(), width), low.width())
            if row and x + self._h + w > width:
                rows.append(row)
                row, x = [], 0
            if item.hasHeightForWidth():
                w = max(width - x - (self._h if row else 0), low.width())
            x += (self._h if row else 0) + w
            h = item.heightForWidth(w) if item.hasHeightForWidth() else hint.height()
            row.append((item, w, max(h, low.height())))
        if row:
            rows.append(row)
        y = top
        for row in rows:
            height = max(h for _, _, h in row)
            if apply:
                x = left
                for item, w, h in row:
                    item.setGeometry(QRect(x, y + (height - h) // 2, w, h))
                    x += w + self._h
            y += height + self._v
        if rows:
            y -= self._v
        return y - rect.y() + m.bottom()


class AdaptiveSplitter(QSplitter):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.setChildrenCollapsible(False)

    def _widths(self) -> list[int]:
        return [
            max(self.widget(i).minimumSizeHint().width(), self.widget(i).minimumWidth())
            for i in range(self.count())
            if not self.widget(i).isHidden()
        ]

    def _side_by_side_width(self) -> int:
        widths = self._widths()
        return sum(widths) + self.handleWidth() * max(len(widths) - 1, 0)

    def minimumSizeHint(self) -> QSize:
        size = super().minimumSizeHint()
        if self.orientation() == Qt.Orientation.Horizontal:
            size.setWidth(max(self._widths(), default=0))
        return size

    def resizeEvent(self, event) -> None:
        wide = event.size().width() >= self._side_by_side_width()
        orientation = Qt.Orientation.Horizontal if wide else Qt.Orientation.Vertical
        if orientation != self.orientation():
            self.setOrientation(orientation)
            self.updateGeometry()
        super().resizeEvent(event)


def parse_ints(text: str, what: str) -> tuple[int, ...]:
    try:
        return tuple(int(x) for x in text.replace(";", ",").split(",") if x.strip() != "")
    except ValueError:
        raise FockError(f"{what}: {text!r} is not a list of integers") from None


def parse_int(text: str, what: str) -> int:
    try:
        return int(text.strip())
    except ValueError:
        raise FockError(f"{what}: {text!r} is not a whole number") from None


def parse_float(text: str, what: str) -> float:
    try:
        return float(text)
    except ValueError:
        raise FockError(f"{what}: {text!r} is not a number") from None


def parse_filter(text: str, names: list[str] | None = None) -> dict[int, tuple[str, int]]:
    out: dict[int, tuple[str, int]] = {}
    for part in text.split(","):
        if not part.strip():
            continue
        m = _COND.match(part) or _NAMED.match(part)
        if m is None:
            raise FockError(
                f"cannot read condition {part.strip()!r}; use e.g. 0=1, 1>=1 or spad_1=1"
            )
        key = m.group(1)
        if key.isdigit():
            idx = int(key)
        elif names is not None and key in names:
            idx = names.index(key)
        else:
            raise FockError(f"unknown detector {key!r}")
        out[idx] = (m.group(2), int(m.group(3)))
    return out


def num(p: float) -> str:
    return f"{p:.6g}"


class SortItem(QTableWidgetItem):
    def __init__(self, text: str, key: float | None = None) -> None:
        super().__init__(text)
        self._key = None if key is None else float(key)
        self.setFlags(self.flags() & ~Qt.ItemFlag.ItemIsEditable)

    def __lt__(self, other) -> bool:
        if isinstance(other, HiddenItem):
            return not other.order[0]
        if isinstance(other, SortItem) and self._key is not None and other._key is not None:
            return bool(self._key < other._key)
        return bool(self.text() < other.text())


class HiddenItem(SortItem):
    """Cell of the 'more rows' line, which stays last whatever the sort order. ``order[0]`` is
    True while the table sorts descending; it is shared with the table, which updates it before
    Qt sorts."""

    def __init__(self, order: list[bool]) -> None:
        super().__init__("")
        self.order = order

    def __lt__(self, other) -> bool:
        return bool(self.order[0])


Cells = Sequence[tuple[str, float | None]]


class ResultTable(QTableWidget):
    """Read-only result table: copy of the selected cells (Ctrl/Cmd+C, context menu), full header
    text in tooltips, an empty-state message, and long tables shown as the first ``limit`` rows
    plus one line with the number and probability of the rest ('show more')."""

    def __init__(self, headers: list[str], empty: str = "", tips: Sequence[str] = ()) -> None:
        super().__init__(0, len(headers))
        self.setHorizontalHeaderLabels(headers)
        for c, h in enumerate(headers):
            tip = tips[c] if c < len(tips) and tips[c] else h.replace("\n", " ")
            self.horizontalHeaderItem(c).setToolTip(tip)
        self.empty_text = empty
        self.limit = ROWS_SHOWN
        self.hidden_rows = 0
        self.hidden_mass = 0.0
        self._items: Sequence = ()
        self._cells: Callable[[int, object], Cells] | None = None
        self._mass: Callable[[object], float] | None = None
        self._mass_column = 1
        self._descending = [False]
        self.horizontalHeader().setSortIndicator(0, Qt.SortOrder.AscendingOrder)
        self.horizontalHeader().sortIndicatorChanged.connect(self._sort_order)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setDefaultSectionSize(22)
        self.setAlternatingRowColors(True)
        self.setShowGrid(False)
        self.setSortingEnabled(True)
        self.horizontalHeader().setStretchLastSection(True)
        self.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignLeft)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu)
        self.cellDoubleClicked.connect(self._double_clicked)
        self.fit()

    def _sort_order(self, _column: int, order) -> None:
        self._descending[0] = order == Qt.SortOrder.DescendingOrder

    def sortItems(self, column: int, order=Qt.SortOrder.AscendingOrder) -> None:
        self._descending[0] = order == Qt.SortOrder.DescendingOrder
        super().sortItems(column, order)

    def fit(self) -> None:
        self.resizeColumnsToContents()
        for c in range(self.columnCount()):
            if self.columnWidth(c) > MAX_COLUMN:
                self.setColumnWidth(c, MAX_COLUMN)

    def selected_text(self, headers: bool = False) -> str:
        cells = sorted((i.row(), i.column()) for i in self.selectedIndexes())
        if not cells:
            return ""
        cols = sorted({c for _, c in cells})
        rows: dict[int, dict[int, str]] = {}
        for r, c in cells:
            item = self.item(r, c)
            rows.setdefault(r, {})[c] = item.text() if item is not None else ""
        lines = []
        if headers:
            lines.append(
                "\t".join(self.horizontalHeaderItem(c).text().replace("\n", " ") for c in cols)
            )
        for r in sorted(rows):
            lines.append("\t".join(rows[r].get(c, "") for c in cols))
        return "\n".join(lines)

    def copy_selection(self, headers: bool = False) -> None:
        QApplication.clipboard().setText(self.selected_text(headers))

    def keyPressEvent(self, event) -> None:
        if event.matches(QKeySequence.StandardKey.Copy):
            self.copy_selection()
            return
        super().keyPressEvent(event)

    def context_menu(self) -> QMenu:
        menu = QMenu(self)
        menu.addAction("Copy", self.copy_selection)
        menu.addAction("Copy with headers", lambda: self.copy_selection(True))
        menu.addAction("Select all", self.selectAll)
        if self.hidden_rows:
            menu.addAction(f"Show {min(ROWS_SHOWN, self.hidden_rows)} more rows", self.show_more)
            menu.addAction(f"Show all {len(self._items)} rows", self.show_all)
        return menu

    def _menu(self, pos) -> None:
        self.context_menu().exec(self.viewport().mapToGlobal(pos))

    def _double_clicked(self, row: int, _col: int) -> None:
        if isinstance(self.item(row, 0), HiddenItem):
            self.show_more()

    def show_more(self) -> None:
        self.limit += ROWS_SHOWN
        self._render()

    def show_all(self) -> None:
        self.limit = max(len(self._items), ROWS_SHOWN)
        self._render()

    def set_rows(
        self,
        items: Sequence,
        cells: Callable[[int, object], Cells],
        mass: Callable[[object], float] | None = None,
        mass_column: int = 1,
        keep_limit: bool = False,
    ) -> None:
        self._items, self._cells, self._mass, self._mass_column = items, cells, mass, mass_column
        if not keep_limit:
            self.limit = ROWS_SHOWN
        self._render()

    def clear_rows(self, empty: str | None = None) -> None:
        self._items = ()
        self.hidden_rows, self.hidden_mass = 0, 0.0
        self.setRowCount(0)
        if empty is not None:
            self.empty_text = empty
        self.viewport().update()

    def _render(self) -> None:
        items, shown = self._items, self._items[: self.limit]
        self.hidden_rows = len(items) - len(shown)
        self.hidden_mass = (
            float(sum(self._mass(x) for x in items[self.limit :]))
            if self.hidden_rows and self._mass is not None
            else 0.0
        )
        self.setSortingEnabled(False)
        self.setRowCount(len(shown) + (1 if self.hidden_rows else 0))
        for r, x in enumerate(shown):
            for c, (text, key) in enumerate(self._cells(r, x)):
                self.setItem(r, c, SortItem(text, key))
        if self.hidden_rows:
            r = len(shown)
            text = f"... {self.hidden_rows} more rows (double-click to show more)"
            for c in range(self.columnCount()):
                self.setItem(r, c, HiddenItem(self._descending))
            self.item(r, 0).setText(text)
            if self._mass is not None:
                self.item(r, self._mass_column).setText(f"{num(self.hidden_mass)} (hidden)")
            for c in range(self.columnCount()):
                self.item(r, c).setToolTip(
                    f"{self.hidden_rows} less probable rows are not listed; their total "
                    f"probability is {self.hidden_mass:.6g}. Right-click to show more or all."
                )
        self.setSortingEnabled(True)
        self.fit()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self.rowCount() == 0 and self.empty_text:
            painter = QPainter(self.viewport())
            painter.setPen(self.palette().placeholderText().color())
            painter.drawText(
                self.viewport().rect().adjusted(12, 12, -12, -12),
                Qt.AlignmentFlag.AlignHCenter
                | Qt.AlignmentFlag.AlignTop
                | Qt.TextFlag.TextWordWrap,
                self.empty_text,
            )
            painter.end()


class IntDelegate(QStyledItemDelegate):
    """Whole-number cell editor: fractional or negative input cannot be typed."""

    def __init__(self, minimum: int = 0, maximum: int = 1_000_000, parent=None) -> None:
        super().__init__(parent)
        self.minimum, self.maximum = minimum, maximum

    def createEditor(self, parent, option, index):
        editor = QLineEdit(parent)
        editor.setValidator(QIntValidator(self.minimum, self.maximum, editor))
        return editor


def style_plot(plot, bottom: str = "output state (rank)", left: str = "probability") -> None:
    pal = QApplication.palette()
    plot.setBackground(pal.base().color())
    item = plot.getPlotItem()
    fg = pal.text().color()
    for axis in ("left", "bottom"):
        item.getAxis(axis).setPen(fg)
        item.getAxis(axis).setTextPen(fg)
    item.setLabel("bottom", bottom)
    item.setLabel("left", left)
    item.showGrid(x=False, y=True, alpha=0.25)


def draw_bars(plot, bars, shown):
    shown = shown[:BAR_LIMIT]
    if bars is not None:
        plot.removeItem(bars)
        bars = None
    if not shown:
        return None
    heights = np.array([p for _, p in shown])
    brush = QApplication.palette().highlight().color()
    bars = pg.BarGraphItem(x=np.arange(len(shown)), height=heights, width=0.8, brush=brush)
    plot.addItem(bars)
    axis = plot.getPlotItem().getAxis("bottom")
    step = max(1, math.ceil(len(shown) / 12))
    axis.setTicks([[(i, format_state(shown[i][0])) for i in range(0, len(shown), step)]])
    return bars
