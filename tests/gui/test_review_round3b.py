from pathlib import Path

import pytest
from PySide6.QtCore import QSettings

from sequoia.gui.applicability import LIMITED, NOT_APPLICABLE
from sequoia.gui.main_window import MainWindow
from sequoia.gui.results import HELP_LINE, ResultsDock, dot_tip
from sequoia.library.store import Library

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = ROOT / "templates"
WAIT = 120000


@pytest.fixture
def window(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    w = MainWindow(Library(ROOT / "library"), settings=settings)
    w.confirm_discard = lambda _w: "discard"
    qtbot.addWidget(w)
    w.resize(1100, 700)
    w.show()
    return w


def open_template(qtbot, w, name):
    assert w.open_path(TEMPLATES / f"{name}.yaml")
    qtbot.waitUntil(lambda: w.controller.last_outcome is not None, timeout=WAIT)
    qtbot.waitUntil(lambda: not w.controller.busy, timeout=WAIT)
    qtbot.wait(30)


def test_help_line_wraps_whole_words_in_two_lines(qtbot):
    dock = ResultsDock()
    qtbot.addWidget(dock)
    dock.resize(700, 400)
    dock.show()
    for title, widget in dock.tools.items():
        dock.show_tool(widget)
        shown = dock.help.shown_text()
        assert shown.count("\n") <= 1, title
        assert "…" not in shown, title
        assert shown.replace("\n", " ") == HELP_LINE[title], title


def test_rate_counts_explanation_is_collapsed_and_plain(window, qtbot):
    open_template(qtbot, window, "hom")
    r = window.results
    r.show_tool(r.counts)
    assert r.rates_toggle.isVisible() and not r.rates_card.isVisible()
    text = r.rates_card.text()
    for word in ("rate engine", "Poisson", "multipair", "no engine warnings", "Normalization"):
        assert word not in text
    r.rates_toggle.setChecked(True)
    assert r.rates_card.isVisible()


def test_status_dots_have_meaning_and_menu_items_align(window, qtbot):
    open_template(qtbot, window, "hom")
    r = window.results
    assert dot_tip(LIMITED).startswith("Filled dot: Limited")
    assert dot_tip(NOT_APPLICABLE) == "Open ring: Not available for this setup"
    tabs = r.container()
    for i in range(tabs.count()):
        status = tabs.tabBar().tabData(i)
        if status in (LIMITED, NOT_APPLICABLE):
            assert dot_tip(status) in tabs.tabToolTip(i)
    window.resize(700, 700)
    qtbot.wait(50)
    tabs.reflow()
    if tabs.more.isVisible():
        tabs._fill_more()
        actions = tabs.more.menu().actions()
        assert actions and all(not a.icon().isNull() for a in actions)


def test_empty_analyses_show_hint_and_histogram_empty_state(window, qtbot):
    open_template(qtbot, window, "mach_zehnder")
    window.scene.clearSelection()
    qtbot.wait(50)
    editor = window.inspector.form.analyses
    assert not editor.list.isVisibleTo(editor)
    assert editor.empty.isVisibleTo(editor) and "No analyses yet" in editor.empty.text()
    hist = window.results.histograms
    assert not hist.content.isVisibleTo(hist) and hist.empty.isVisibleTo(hist)


def test_inspector_shows_id_field_below_its_label(window, qtbot):
    open_template(qtbot, window, "hom")
    window.scene.select("pbs")
    row = window.inspector.form.id_row
    assert row.label.text() == "ID" and row.editor.text() == "pbs"
    assert row.editor.y() > row.label.y()
    window.scene.select("crystal")
    form = window.inspector.form
    temp = form.settings_form.rows["temperature"]
    assert not temp.label.font().bold()
