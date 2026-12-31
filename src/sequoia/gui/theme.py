import sys
from pathlib import Path

from PySide6.QtCore import QAbstractAnimation, QEasingCurve, QPropertyAnimation, Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication, QPalette
from PySide6.QtWidgets import QApplication, QWidget

ASSETS = Path(__file__).resolve().parent / "assets"
ACCENT_HUE = 226

LIGHT = {
    "window": "#f0f0f0",
    "canvas": "#f9f9f9",
    "surface": "#ffffff",
    "raised": "#ffffff",
    "sunken": "#f5f5f5",
    "hover": "#e8e8e8",
    "pressed": "#dedede",
    "border": "#d9d9d9",
    "control_border": "#c4c4c4",
    "divider": "#e8e8e8",
    "border_strong": "#8d8d8d",
    "card_border": "#cbcbcb",
    "grid": "#dadada",
    "text": "#202020",
    "text_muted": "#646464",
    "text_disabled": "#a0a0a0",
    "accent": "#3d63dd",
    "accent_hover": "#3557c4",
    "accent_pressed": "#2d4cad",
    "accent_soft": "#edf1fd",
    "on_accent": "#ffffff",
    "focus": "#3d63dd",
    "success": "#2b7a3b",
    "success_bg": "#eaf5ec",
    "warning": "#8a5a00",
    "warning_bg": "#fff5db",
    "error": "#c4312f",
    "error_bg": "#fdecec",
}
DARK = {
    "window": "#191919",
    "canvas": "#111111",
    "surface": "#1e1e1e",
    "raised": "#2a2a2a",
    "sunken": "#222222",
    "hover": "#313131",
    "pressed": "#3a3a3a",
    "border": "#3a3a3a",
    "control_border": "#4a4a4a",
    "divider": "#2a2a2a",
    "border_strong": "#6e6e6e",
    "card_border": "#626262",
    "grid": "#2a2a2a",
    "text": "#eeeeee",
    "text_muted": "#b4b4b4",
    "text_disabled": "#606060",
    "accent": "#6e8ef5",
    "accent_hover": "#849ff7",
    "accent_pressed": "#5a7be6",
    "accent_soft": "#1e2540",
    "on_accent": "#111111",
    "focus": "#6e8ef5",
    "success": "#6fcf85",
    "success_bg": "#1c2b20",
    "warning": "#f0b849",
    "warning_bg": "#2e2614",
    "error": "#ff7b72",
    "error_bg": "#331a1a",
}
NEUTRAL_KEYS = (
    "window",
    "canvas",
    "surface",
    "raised",
    "sunken",
    "hover",
    "pressed",
    "border",
    "control_border",
    "divider",
    "border_strong",
    "card_border",
    "grid",
    "text",
    "text_muted",
    "text_disabled",
)
ACCENT_KEYS = ("accent", "accent_hover", "accent_pressed", "accent_soft", "focus")
_STATUS_KEYS = {"error": "error", "warning": "warning", "ok": "success", "success": "success"}
STATUS = {kind: (LIGHT[key], DARK[key]) for kind, key in _STATUS_KEYS.items()}
STATUS_BG = {kind: (LIGHT[f"{key}_bg"], DARK[f"{key}_bg"]) for kind, key in _STATUS_KEYS.items()}
BODY = 12 if sys.platform.startswith("win") else 13
TYPE = {
    "caption": 11,
    "section": 11,
    "body": BODY,
    "label": BODY,
    "title": 15,
    "heading": 17,
    "display": 24,
}
WEIGHT = {
    "caption": 400,
    "section": 600,
    "body": 400,
    "label": 600,
    "title": 600,
    "heading": 600,
    "display": 600,
}
SPACE = (4, 8, 12, 16, 24, 32, 48)
RADIUS = 6
RADIUS_POPOVER = 8
RADIUS_CARD = 8
FADE_MS = 200
_ACTIVE: dict[str, str] = {}


def system_is_dark() -> bool:
    scheme = QGuiApplication.styleHints().colorScheme()
    if scheme != Qt.ColorScheme.Unknown:
        return scheme == Qt.ColorScheme.Dark
    return QGuiApplication.palette().color(QPalette.ColorRole.Window).lightness() < 128


def tokens(dark: bool | None = None) -> dict[str, str]:
    dark = system_is_dark() if dark is None else dark
    return dict(DARK if dark else LIGHT, mode="dark" if dark else "light")


def current() -> dict[str, str]:
    app = QGuiApplication.instance()
    mode = app.property("sequoia_theme") if app is not None else None
    if mode and _ACTIVE.get("mode") == mode:
        return _ACTIVE
    if mode:
        return tokens(mode == "dark")
    window = QGuiApplication.palette().color(QPalette.ColorRole.Window)
    return tokens(window.lightness() < 128)


def status_color(kind: str, dark: bool = False) -> str:
    return STATUS[kind][1 if dark else 0]


def status_background(kind: str, dark: bool = False) -> str:
    return STATUS_BG[kind][1 if dark else 0]


def palette(t: dict[str, str]) -> QPalette:
    pal = QPalette()
    roles = QPalette.ColorRole
    for role, key in (
        (roles.Window, "window"),
        (roles.WindowText, "text"),
        (roles.Base, "surface"),
        (roles.AlternateBase, "sunken"),
        (roles.Text, "text"),
        (roles.Button, "surface"),
        (roles.ButtonText, "text"),
        (roles.Highlight, "accent"),
        (roles.HighlightedText, "on_accent"),
        (roles.PlaceholderText, "text_muted"),
        (roles.ToolTipBase, "raised"),
        (roles.ToolTipText, "text"),
        (roles.Link, "accent"),
        (roles.LinkVisited, "accent_pressed"),
        (roles.BrightText, "error"),
        (roles.Light, "surface"),
        (roles.Midlight, "hover"),
        (roles.Mid, "border"),
        (roles.Dark, "border_strong"),
        (roles.Shadow, "text"),
        (roles.Accent, "accent"),
    ):
        pal.setColor(role, QColor(t[key]))
    disabled = QPalette.ColorGroup.Disabled
    for role in (roles.WindowText, roles.Text, roles.ButtonText):
        pal.setColor(disabled, role, QColor(t["text_disabled"]))
    return pal


def stylesheet(t: dict[str, str]) -> str:
    down = (ASSETS / f"chevron_down_{t['mode']}.svg").as_posix()
    up = (ASSETS / f"chevron_up_{t['mode']}.svg").as_posix()
    return f"""
QToolTip {{ color: {t["text"]}; background: {t["raised"]};
  border: 1px solid {t["border"]}; border-radius: {RADIUS_POPOVER}px; padding: 6px 8px;
  max-width: 320px; }}
QPushButton {{ color: {t["text"]}; background: {t["surface"]};
  border: 1px solid {t["control_border"]}; border-radius: {RADIUS}px; padding: 5px 12px;
  min-height: 18px; }}
QPushButton:hover {{ background: {t["hover"]}; }}
QPushButton:pressed {{ background: {t["pressed"]}; }}
QPushButton:focus {{ border: 2px solid {t["focus"]}; padding: 4px 11px; }}
QPushButton:disabled {{ color: {t["text_disabled"]}; background: {t["window"]};
  border-color: {t["border"]}; }}
QPushButton[variant="primary"] {{ color: {t["on_accent"]}; background: {t["accent"]};
  border: 1px solid {t["accent"]}; font-weight: 600; }}
QPushButton[variant="primary"]:hover {{ background: {t["accent_hover"]};
  border-color: {t["accent_hover"]}; }}
QPushButton[variant="primary"]:pressed {{ background: {t["accent_pressed"]}; }}
QPushButton[variant="primary"]:focus {{ border: 2px solid {t["focus"]}; }}
QPushButton[variant="quiet"] {{ background: transparent; border: 1px solid transparent; }}
QPushButton[variant="quiet"]:hover {{ background: {t["hover"]}; }}
QPushButton[variant="quiet"]:pressed {{ background: {t["pressed"]}; }}
QPushButton[variant="quiet"]:focus {{ border: 2px solid {t["focus"]}; }}
QToolButton {{ color: {t["text"]}; background: transparent; border: 1px solid transparent;
  border-radius: {RADIUS}px; padding: 3px; }}
QToolButton:hover {{ background: {t["hover"]}; }}
QToolButton:pressed, QToolButton:checked {{ background: {t["pressed"]}; }}
QToolButton:focus {{ border: 2px solid {t["focus"]}; padding: 2px; }}
QLineEdit, QAbstractSpinBox, QComboBox {{ color: {t["text"]}; background: {t["surface"]};
  border: 1px solid {t["control_border"]}; border-radius: {RADIUS}px; padding: 4px 8px;
  selection-background-color: {t["accent"]}; selection-color: {t["on_accent"]}; }}
QLineEdit:hover, QAbstractSpinBox:hover, QComboBox:hover {{ border-color: {t["border_strong"]}; }}
QLineEdit:focus, QAbstractSpinBox:focus, QComboBox:focus {{ border: 2px solid {t["focus"]};
  padding: 3px 7px; }}
QLineEdit:disabled, QAbstractSpinBox:disabled, QComboBox:disabled {{
  color: {t["text_disabled"]}; background: {t["window"]}; border-color: {t["border"]}; }}
QAbstractSpinBox {{ padding-right: 22px; }}
QAbstractSpinBox:focus {{ padding-right: 21px; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{ subcontrol-origin: border;
  width: 20px; border: none; background: transparent; }}
QAbstractSpinBox::up-button {{ subcontrol-position: top right; }}
QAbstractSpinBox::down-button {{ subcontrol-position: bottom right; }}
QAbstractSpinBox::up-arrow {{ image: url("{up}"); width: 10px; height: 10px; }}
QAbstractSpinBox::down-arrow {{ image: url("{down}"); width: 10px; height: 10px; }}
QComboBox {{ padding-right: 26px; }}
QComboBox:focus {{ padding-right: 25px; }}
QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: center right;
  width: 24px; border: none; }}
QComboBox::down-arrow {{ image: url("{down}"); width: 12px; height: 12px; }}
QComboBox QAbstractItemView {{ background: {t["raised"]}; color: {t["text"]};
  border: 1px solid {t["border"]}; selection-background-color: {t["accent_soft"]};
  selection-color: {t["text"]}; padding: 4px; outline: 0; }}
QTabWidget::pane {{ border: none; border-top: 1px solid {t["divider"]}; top: -1px; }}
QTabWidget::tab-bar {{ alignment: left; }}
QTabBar {{ qproperty-drawBase: 0; }}
QTabBar::tab {{ color: {t["text_muted"]}; background: transparent; padding: 6px 12px;
  border: none; border-bottom: 2px solid transparent; }}
QTabBar::tab:hover {{ color: {t["text"]}; }}
QTabBar::tab:selected {{ color: {t["text"]}; border-bottom: 2px solid {t["accent"]}; }}
QTabBar::tab:selected:focus {{ background: {t["accent_soft"]}; color: {t["text"]};
  border-bottom: 2px solid {t["focus"]}; }}
QHeaderView::section {{ color: {t["text_muted"]}; background: {t["surface"]}; border: none;
  border-bottom: 1px solid {t["divider"]}; padding: 4px 8px; font-weight: 600; }}
QTreeView, QTableView, QListView {{ background: {t["surface"]};
  alternate-background-color: {t["sunken"]}; border: 1px solid {t["border"]};
  border-radius: {RADIUS}px; padding: 1px; gridline-color: {t["divider"]};
  selection-background-color: {t["accent_soft"]}; selection-color: {t["text"]}; }}
QTreeView:focus, QTableView:focus, QListView:focus {{ border: 2px solid {t["focus"]};
  padding: 0px; }}
QTreeView::item:hover, QListView::item:hover {{ background: {t["hover"]}; }}
QTreeView::item:selected, QListView::item:selected, QTableView::item:selected {{
  background: {t["accent_soft"]}; color: {t["text"]}; }}
QGroupBox {{ border: none; border-top: 1px solid {t["divider"]}; margin-top: 18px;
  padding-top: 10px; font-weight: 600; }}
QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; left: 0px;
  padding: 0px 4px 0px 0px; color: {t["text_muted"]}; }}
QDockWidget::title {{ background: {t["window"]}; padding: 8px 12px 6px 12px; text-align: left;
  border-bottom: 1px solid {t["divider"]}; }}
QMainWindow::separator {{ background: {t["divider"]}; width: 1px; height: 1px; }}
QMainWindow::separator:hover {{ background: {t["accent"]}; }}
QSplitter::handle {{ background: {t["divider"]}; }}
QSplitter::handle:horizontal {{ width: 1px; }}
QSplitter::handle:vertical {{ height: 1px; }}
QSplitter::handle:hover {{ background: {t["accent"]}; }}
QMenuBar {{ background: {t["window"]}; color: {t["text"]};
  border-bottom: 1px solid {t["divider"]}; }}
QMenuBar::item {{ padding: 4px 10px; background: transparent; border-radius: 4px; }}
QMenuBar::item:selected {{ background: {t["hover"]}; }}
QMenu {{ color: {t["text"]}; background: {t["raised"]}; border: 1px solid {t["border"]};
  border-radius: {RADIUS_POPOVER}px; padding: 4px; }}
QMenu::item {{ padding: 5px 24px 5px 12px; border-radius: 4px; }}
QMenu::item:selected {{ background: {t["hover"]}; color: {t["text"]}; }}
QMenu::item:disabled {{ color: {t["text_disabled"]}; }}
QMenu::separator {{ height: 1px; background: {t["divider"]}; margin: 4px 8px; }}
QStatusBar {{ background: {t["window"]}; color: {t["text_muted"]};
  border-top: 1px solid {t["divider"]}; }}
QStatusBar::item {{ border: none; }}
QProgressBar {{ background: {t["hover"]}; border: none; border-radius: 3px; height: 6px;
  color: transparent; }}
QProgressBar::chunk {{ background: {t["accent"]}; border-radius: 3px; }}
QCheckBox, QRadioButton {{ color: {t["text"]}; spacing: 6px; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle {{ background: {t["border"]}; border-radius: 3px; margin: 2px; }}
QScrollBar::handle:hover {{ background: {t["border_strong"]}; }}
QScrollBar::handle:vertical {{ min-height: 28px; }}
QScrollBar::handle:horizontal {{ min-width: 28px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; border: none; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}
"""


def app_font(app: QApplication) -> QFont:
    font = QFont(app.font())
    tnum = QFont.Tag.fromString("tnum") if hasattr(QFont, "Tag") else None
    if tnum is not None and hasattr(font, "setFeature"):
        font.setFeature(tnum, 1)
    return font


def apply(app: QApplication, dark: bool | None = None) -> dict[str, str]:
    t = tokens(dark)
    _ACTIVE.clear()
    _ACTIVE.update(t)
    if not app.property("sequoia_font"):
        app.setFont(app_font(app))
        app.setProperty("sequoia_font", True)
    app.setPalette(palette(t))
    app.setStyleSheet(stylesheet(t))
    if dark is None and not app.property("sequoia_theme"):
        app.styleHints().colorSchemeChanged.connect(lambda _scheme: apply(app))
    app.setProperty("sequoia_theme", t["mode"])
    return t


def fade_in(widget: QWidget) -> None:
    if QGuiApplication.platformName() in ("offscreen", "minimal"):
        return
    widget.setWindowOpacity(0.0)
    animation = QPropertyAnimation(widget, b"windowOpacity", widget)
    animation.setDuration(FADE_MS)
    animation.setStartValue(0.0)
    animation.setEndValue(1.0)
    animation.setEasingCurve(QEasingCurve.Type.OutCubic)
    animation.start(QAbstractAnimation.DeletionPolicy.DeleteWhenStopped)
