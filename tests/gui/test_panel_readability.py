import os
from pathlib import Path

import pyqtgraph as pg
import pytest
from PySide6.QtCore import QRect, Qt
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractScrollArea,
    QAbstractSpinBox,
    QComboBox,
    QLabel,
    QLineEdit,
    QScrollArea,
    QTableView,
    QTabWidget,
    QWidget,
)

from sequoia.gui import theme
from sequoia.gui.fock_common import FlowLayout

ROOT = Path(__file__).resolve().parents[2]
SIZES = [(480, 280), (640, 360), (900, 300)]
PLOT_MIN = 150


def _shown(w: QWidget, root: QWidget) -> bool:
    if not w.isVisibleTo(root) or w.width() <= 0 or w.height() <= 0:
        return False
    p = w.parentWidget()
    while p is not None and p is not root:
        if p.width() <= 0 or p.height() <= 0:
            return False
        p = p.parentWidget()
    return True


def _inside_scroller(w: QWidget, root: QWidget) -> bool:
    p = w.parentWidget()
    while p is not None:
        if isinstance(p, QAbstractScrollArea) and p.viewport().isAncestorOf(w):
            return True
        if p is root:
            break
        p = p.parentWidget()
    return False


def _name(w: QWidget) -> str:
    text = w.text() if hasattr(w, "text") and callable(w.text) else ""
    if isinstance(w, QComboBox):
        text = w.currentText()
    if isinstance(w, QLabel) and w.textFormat() != Qt.TextFormat.PlainText:
        text = w.text()[:40]
    return f"{type(w).__name__}({w.objectName() or text[:40]!r})"


def _size(s) -> str:
    return f"{s.width()}x{s.height()}"


def _visible_rect(w: QWidget, root: QWidget) -> QRect:
    r = QRect(w.mapTo(root, w.rect().topLeft()), w.size())
    p = w.parentWidget()
    while p is not None:
        r = r.intersected(QRect(p.mapTo(root, p.rect().topLeft()), p.size()))
        if p is root:
            break
        p = p.parentWidget()
    return r


def readability_problems(root: QWidget) -> list[str]:
    out = []
    for w in root.findChildren(QWidget):
        if not _shown(w, root) or w.window() is not root.window():
            continue
        if any(isinstance(a, (QAbstractSpinBox, QComboBox)) for a in _ancestors(w, root)):
            continue
        if not _inside_scroller(w, root):
            vis = _visible_rect(w, root)
            if vis.width() < w.width() - 1 or vis.height() < w.height() - 1:
                if isinstance(w, (QLabel, QAbstractButton, QComboBox, QAbstractSpinBox)):
                    out.append(f"cut off by parent: {_name(w)} {_size(vis)} of {_size(w)}")
        if isinstance(w, QLabel) and w.text():
            if w.wordWrap() or w.textFormat() == Qt.TextFormat.RichText and "<br" in w.text():
                need = w.heightForWidth(w.width()) if w.wordWrap() else w.sizeHint().height()
                if need > w.height() + 2:
                    out.append(
                        f"wrapped label too short: {_name(w)} needs h={need}, has {w.height()}"
                    )
            elif (
                w.minimumSizeHint().width() > w.width() + 1
                or w.sizeHint().height() > w.height() + 2
            ):
                out.append(f"label clipped: {_name(w)} needs {_size(w.sizeHint())}, has {_size(w)}")
        elif (
            isinstance(w, QAbstractButton)
            and w.text()
            and not isinstance(w.parentWidget(), QTabWidget)
        ):
            need = w.fontMetrics().horizontalAdvance(w.text().replace("&", ""))
            if w.width() < need + 6 or w.height() < w.fontMetrics().height():
                out.append(
                    f"button clipped: {_name(w)} text {need}px, has {w.width()}x{w.height()}"
                )
        elif isinstance(w, QComboBox):
            need = w.fontMetrics().horizontalAdvance(w.currentText()) + 28
            if w.width() < min(need, w.sizeHint().width()):
                out.append(f"combo elided: {_name(w)} needs {need}, has {w.width()}")
        elif isinstance(w, QAbstractSpinBox):
            edit = w.findChild(QLineEdit)
            need = w.fontMetrics().horizontalAdvance(edit.text()) if edit else 0
            if edit and edit.width() < need + 2:
                out.append(f"spinbox text clipped: {_name(w)} text {need}, edit {edit.width()}")
            if w.height() < w.minimumSizeHint().height() - 2:
                out.append(f"spinbox squashed: {_name(w)} h={w.height()}")
        elif isinstance(w, pg.PlotWidget):
            if w.height() < PLOT_MIN or w.width() < 200:
                out.append(f"plot too small: {_name(w)} {w.width()}x{w.height()}")
        elif isinstance(w, QTableView) and w.horizontalHeader().isVisible():
            h = w.horizontalHeader()
            m = h.fontMetrics()
            model = w.model()
            for c in range(model.columnCount()):
                if h.isSectionHidden(c):
                    continue
                text = str(model.headerData(c, Qt.Orientation.Horizontal) or "")
                tip = model.headerData(c, Qt.Orientation.Horizontal, Qt.ItemDataRole.ToolTipRole)
                if tip:
                    continue
                widest = max((m.horizontalAdvance(t) for t in text.split("\n")), default=0)
                if h.sectionSize(c) < widest + 8:
                    out.append(
                        f"table header clipped: {text!r} needs {widest + 8}, has {h.sectionSize(c)}"
                    )
            if w.height() < 90:
                out.append(f"table too short: {_name(w)} h={w.height()}")
        if w.layout() is not None and not isinstance(
            w, (QAbstractScrollArea, QComboBox, QAbstractSpinBox)
        ):
            ms = w.minimumSizeHint()
            hfw = w.layout().hasHeightForWidth()
            if w.width() < ms.width() - 1 or (not hfw and w.height() < ms.height() - 1):
                out.append(f"squashed below minimum: {_name(w)} {_size(w)} < {_size(ms)}")
            layouts = list(_layouts(w.layout()))
            kids = [
                c
                for c in w.children()
                if isinstance(c, QWidget)
                and _shown(c, root)
                and any(lay.indexOf(c) >= 0 for lay in layouts)
            ]
            for i, a in enumerate(kids):
                for b in kids[i + 1 :]:
                    both = a.geometry().intersected(b.geometry())
                    if both.width() > 2 and both.height() > 2:
                        out.append(f"overlap: {_name(a)} and {_name(b)}")
            for lay in layouts:
                if isinstance(lay, FlowLayout):
                    g, need = lay.geometry(), lay.heightForWidth(lay.geometry().width())
                    if g.height() < need - 1:
                        out.append(f"flow row cut: in {_name(w)} {g.height()} < {need}")
    return sorted(set(out))


def _layouts(layout):
    yield layout
    for i in range(layout.count()):
        child = layout.itemAt(i).layout()
        if child is not None:
            yield from _layouts(child)


def _ancestors(w: QWidget, root: QWidget):
    p = w.parentWidget()
    while p is not None and p is not root:
        yield p
        p = p.parentWidget()


LONG = (
    "status: the run finished with 12 warnings; the rate engine and the Monte Carlo engine "
    "disagree by more than three standard deviations on two coincidence analyses"
)


def fill_empty_labels(panel: QWidget) -> None:
    for label in panel.findChildren(QLabel):
        if not label.text() and label.wordWrap():
            label.setText(LONG)


def problems_in_every_tab(top: QWidget, panel: QWidget, settle) -> list[str]:
    out = readability_problems(top)
    for tabs in panel.findChildren(QTabWidget):
        if not tabs.isVisibleTo(panel):
            continue
        start = tabs.currentIndex()
        for i in range(tabs.count()):
            tabs.setCurrentIndex(i)
            settle()
            out += [f"[{tabs.tabText(i)}] {p}" for p in readability_problems(top)]
        tabs.setCurrentIndex(start)
    return sorted(set(out))


def host(panel: QWidget, w: int, h: int) -> QScrollArea:
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QScrollArea.Shape.NoFrame)
    area.setWidget(panel)
    area.resize(w, h)
    area.show()
    return area


def needs_sideways_scroll(area: QScrollArea) -> bool:
    return area.horizontalScrollBar().maximum() > 0


def _panels(library):
    from sequoia.gui.chsh_panel import ChshTab
    from sequoia.gui.compare_panel import CompareTab
    from sequoia.gui.fock_panel import FockTab
    from sequoia.gui.gaussian_panel import GaussianTab
    from sequoia.gui.library_manager import LibraryManager
    from sequoia.gui.montecarlo_panel import MonteCarloTab
    from sequoia.gui.sweep_panel import SweepTab

    none = lambda: (None, None)  # noqa: E731

    def fock(mode):
        def make():
            t = FockTab(none)
            t.mode_box.setCurrentIndex(mode)
            return t

        return make

    return {
        "montecarlo": lambda: MonteCarloTab(none),
        "gaussian": lambda: GaussianTab(none),
        "chsh": lambda: ChshTab(none),
        "sweep": lambda: SweepTab(none),
        "compare": lambda: CompareTab(none),
        "fock_setup": fock(0),
        "fock_editor": fock(1),
        "library": lambda: LibraryManager(library),
    }


NAMES = [
    "montecarlo",
    "gaussian",
    "chsh",
    "sweep",
    "compare",
    "fock_setup",
    "fock_editor",
    "library",
]


@pytest.fixture(params=[False, True], ids=["light", "dark"])
def themed(qapp, request):
    palette, sheet, mode = qapp.palette(), qapp.styleSheet(), qapp.property("sequoia_theme")
    theme.apply(qapp, dark=request.param)
    yield
    qapp.setStyleSheet(sheet)
    qapp.setPalette(palette)
    qapp.setProperty("sequoia_theme", mode)


@pytest.fixture
def lib_copy(tmp_path):
    import shutil

    from sequoia.library.store import Library

    target = tmp_path / "library"
    shutil.copytree(ROOT / "library", target)
    return Library(target)


@pytest.mark.parametrize("size", SIZES, ids=[f"{w}x{h}" for w, h in SIZES])
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("long_text", [False, True], ids=["empty", "long"])
def test_panel_readable_in_small_dock(themed, qtbot, lib_copy, name, size, long_text):
    panel = _panels(lib_copy)[name]()
    if name == "library":
        qtbot.addWidget(panel)
        panel.resize(*size)
        panel.show()
        qtbot.waitExposed(panel)
        assert panel.width() <= max(size[0], 640)
        assert readability_problems(panel) == []
        return
    if long_text:
        fill_empty_labels(panel)
    area = host(panel, *size)
    qtbot.addWidget(area)
    qtbot.waitExposed(area)
    qtbot.wait(50)
    assert not needs_sideways_scroll(area), panel.minimumSizeHint()
    assert problems_in_every_tab(area, panel, lambda: qtbot.wait(30)) == []
    if hasattr(panel, "shutdown"):
        panel.shutdown()


@pytest.mark.parametrize("name", [n for n in NAMES if n != "library"])
def test_flow_layout_panel_deletes_cleanly(qtbot, lib_copy, name):
    import shiboken6
    from PySide6.QtWidgets import QApplication

    panel = _panels(lib_copy)[name]()
    panel.resize(480, 280)
    panel.show()
    qtbot.waitExposed(panel)
    layouts = panel.findChildren(FlowLayout)
    assert layouts
    if hasattr(panel, "shutdown"):
        panel.shutdown()
    shiboken6.delete(panel)
    QApplication.processEvents()
    for layout in layouts:
        assert not shiboken6.isValid(layout)
        layout.invalidate()


def test_app_with_flow_layouts_exits_cleanly(tmp_path):
    import subprocess
    import sys

    script = tmp_path / "run.py"
    script.write_text(
        f"""
import os, time
os.environ["QT_QPA_PLATFORM"] = "offscreen"
from pathlib import Path
from PySide6.QtCore import QSettings
from sequoia.gui import app as gui_app
from sequoia.gui.main_window import MainWindow
from sequoia.library.store import Library
app = gui_app.application()
root = Path({str(ROOT)!r})
w = MainWindow(Library(root / "library"), root / "templates/hom.yaml",
               settings=QSettings({str(tmp_path / "s.ini")!r}, QSettings.Format.IniFormat))
w.confirm_discard = lambda x: "discard"
w.resize(1100, 700)
w.show()
end = time.time() + 60
while time.time() < end and (w.results.outcome is None or w.controller.busy):
    app.processEvents()
    time.sleep(0.02)
for tool in list(w.results.tools.values()):
    w.results.show_tool(tool)
    for _ in range(10):
        app.processEvents()
print("done", flush=True)
"""
    )
    result = subprocess.run(
        [sys.executable, "-X", "faulthandler", str(script)],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
    )
    assert "done" in result.stdout, result.stderr[-2000:]
    assert result.returncode == 0, result.stderr[-2000:]
    for marker in ("Traceback", "already deleted", "Fatal Python error"):
        assert marker not in result.stderr, result.stderr[-2000:]
