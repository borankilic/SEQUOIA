from pathlib import Path

import pytest
from PySide6.QtCore import QEvent, QObject, QSettings, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QPushButton

from sequoia.gui import theme
from sequoia.gui.start_screen import StartScreen, display_title, render_thumbnail
from sequoia.setup.io import load_setup

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = ROOT / "templates"


@pytest.fixture
def settings(tmp_path):
    return QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)


@pytest.fixture(params=[False, True], ids=["light", "dark"])
def themed(qapp, request):
    palette, sheet, mode = qapp.palette(), qapp.styleSheet(), qapp.property("sequoia_theme")
    t = theme.apply(qapp, dark=request.param)
    yield t
    qapp.setStyleSheet(sheet)
    qapp.setPalette(palette)
    qapp.setProperty("sequoia_theme", mode)


def screen_at(qtbot, settings, width, height):
    widget = StartScreen(TEMPLATES, settings)
    qtbot.addWidget(widget)
    widget.resize(width, height)
    widget.show()
    qtbot.wait(20)
    return widget


@pytest.mark.parametrize("tokens", [theme.LIGHT, theme.DARK], ids=["light", "dark"])
def test_neutrals_are_grey_and_accents_share_one_hue(tokens):
    for key in theme.NEUTRAL_KEYS:
        c = QColor(tokens[key])
        assert c.red() == c.green() == c.blue(), key
    hues = [QColor(tokens[key]).getHsvF()[0] * 360 for key in theme.ACCENT_KEYS]
    assert all(abs(h - theme.ACCENT_HUE) <= 8 for h in hues), hues


def test_type_scale_has_no_thin_small_text():
    assert min(theme.TYPE.values()) >= 11
    assert theme.TYPE["body"] >= 12
    assert set(theme.WEIGHT.values()) <= {400, 600}
    for name, size in theme.TYPE.items():
        if size < 14:
            assert theme.WEIGHT[name] >= 400


def test_focus_ring_in_stylesheet():
    for mode in (False, True):
        t = theme.tokens(mode)
        sheet = theme.stylesheet(t)
        for selector in (
            "QPushButton:focus",
            'QPushButton[variant="primary"]:focus',
            'QPushButton[variant="quiet"]:focus',
            "QLineEdit:focus",
            "QAbstractSpinBox:focus",
            "QComboBox:focus",
            "QTreeView:focus",
            "QTabBar::tab:selected:focus",
        ):
            assert selector in sheet
        assert f"2px solid {t['focus']}" in sheet
        assert "outline: none" not in sheet


def test_theme_applies_palette(themed, qapp):
    assert qapp.palette().color(qapp.palette().ColorRole.Window) == QColor(themed["window"])
    assert qapp.palette().color(qapp.palette().ColorRole.Highlight) == QColor(themed["accent"])
    assert qapp.property("sequoia_theme") == themed["mode"]
    assert theme.status_color("error", themed["mode"] == "dark")


def test_display_titles():
    assert display_title("heralded HBT with type-II PPKTP") == "Heralded HBT with type-II PPKTP"
    assert display_title("laser and power meter") == "Laser and power meter"
    assert display_title("fock_hom") == "Fock HOM"
    assert display_title("SPDC pair source, coincidence and CAR").endswith("CAR")


@pytest.mark.parametrize("size", [(1024, 700), (1440, 900), (1920, 1080)])
def test_no_sideways_scroll_and_no_clipped_buttons(themed, qtbot, settings, size):
    screen = screen_at(qtbot, settings, *size)
    assert screen.width() == size[0]
    assert not screen.scroll.horizontalScrollBar().isVisible()
    assert screen.scroll.widget().width() <= screen.scroll.viewport().width()
    assert screen.minimumSizeHint().width() <= 1024
    for card in screen.cards:
        assert card.isVisible()
        assert card.geometry().right() <= screen.scroll.viewport().width()
    buttons = [b for b in screen.findChildren(QPushButton) if b.isVisible()]
    assert len(buttons) >= 2 + len(screen.choices)
    for button in buttons:
        text = button.text() or button.accessibleName()
        label = getattr(button, "label", None)
        metrics = (label or button).fontMetrics()
        assert button.width() >= metrics.horizontalAdvance(text), text
        assert "\n" not in button.text()


def test_thumbnails_show_component_icons():
    for mode in (False, True):
        t = theme.tokens(mode)
        image = render_thumbnail(
            load_setup(TEMPLATES / "laser_power_meter.yaml"), colors=t
        ).toImage()
        ink = QColor(t["text"])
        inked = 0
        for x in range(image.width()):
            for y in range(image.height()):
                c = image.pixelColor(x, y)
                if (
                    c.alpha() > 200
                    and abs(c.red() - ink.red()) < 40
                    and abs(c.green() - ink.green()) < 40
                    and abs(c.blue() - ink.blue()) < 40
                ):
                    inked += 1
        assert inked > 200


def test_recent_entries_show_names(qtbot, settings):
    settings.setValue(
        "recent_files", [str(ROOT / "setups" / "mzi.yaml"), str(ROOT / "gone_project.yaml")]
    )
    screen = screen_at(qtbot, settings, 1024, 700)
    assert screen.recent_names() == ["Mach-Zehnder interferometer"]
    assert "mzi" not in screen.recent_names()[0]
    assert not screen.recent_missing.isHidden()
    assert "Missing" in screen.recent_missing.text()
    assert "gone_project.yaml" in screen.recent_missing.text()


def test_template_filter(qtbot, settings):
    screen = screen_at(qtbot, settings, 1440, 900)
    screen.search.setText("hom")
    shown = screen.visible_cards()
    assert 0 < len(shown) < len(screen.cards)
    assert all(card.isVisible() for card in shown)
    assert screen.template_count.text() == f"{len(shown)} of {len(screen.cards)}"
    screen.search.setText("no such experiment")
    assert screen.visible_cards() == []
    assert not screen.no_match.isHidden()
    screen.search.clear()
    assert len(screen.visible_cards()) == len(screen.cards)


def test_keyboard_actions(qtbot, settings):
    screen = screen_at(qtbot, settings, 1024, 700)
    assert screen.new_button.property("variant") == "primary"
    card = screen.cards[0]
    with qtbot.waitSignal(screen.template_requested) as blocker:
        qtbot.keyClick(card, Qt.Key.Key_Return)
    assert blocker.args == [str(card.template.path)]
    assert card.focusPolicy() & Qt.FocusPolicy.TabFocus


class TopLevelSpy(QObject):
    def __init__(self):
        super().__init__()
        self.shown = []

    def eventFilter(self, obj, event):
        if (
            event.type() == QEvent.Type.Show
            and hasattr(obj, "isWindow")
            and obj.isWindow()
            and not (int(obj.windowFlags()) & int(Qt.WindowType.Popup) == int(Qt.WindowType.Popup))
        ):
            self.shown.append(type(obj).__name__)
        return False


def test_no_stray_windows_on_show(qtbot, settings):
    settings.setValue("recent_files", [str(ROOT / "setups" / "mzi.yaml")])
    spy = TopLevelSpy()
    QApplication.instance().installEventFilter(spy)
    try:
        screen = screen_at(qtbot, settings, 1280, 800)
        screen.search.setText("bell")
        screen.resize(1024, 700)
        qtbot.wait(20)
    finally:
        QApplication.instance().removeEventFilter(spy)
    assert spy.shown == ["StartScreen"]
