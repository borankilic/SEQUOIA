from pathlib import Path

from PySide6.QtCore import QAbstractAnimation, QEasingCurve, QPropertyAnimation, Qt
from PySide6.QtGui import QColor, QGuiApplication, QPalette
from PySide6.QtWidgets import QApplication, QWidget

ASSETS = Path(__file__).resolve().parent / "assets"
HUE = 196

LIGHT = {
    "window": "#ebf3f6",
    "surface": "#fcfeff",
    "sunken": "#e0ebee",
    "border": "#c5d7de",
    "border_strong": "#9db4bd",
    "text": "#102229",
    "text_muted": "#4d636b",
    "accent": "#145f7a",
    "accent_hover": "#1d708f",
    "accent_pressed": "#0c4a61",
    "accent_soft": "#deeef4",
    "on_accent": "#fafeff",
    "focus": "#128cb8",
}
DARK = {
    "window": "#141b1d",
    "surface": "#1c2326",
    "sunken": "#101618",
    "border": "#343e42",
    "border_strong": "#4b595e",
    "text": "#e1eaed",
    "text_muted": "#97a7ad",
    "accent": "#62b0cc",
    "accent_hover": "#79c5e0",
    "accent_pressed": "#4b97b3",
    "accent_soft": "#22343b",
    "on_accent": "#0d161a",
    "focus": "#6ac8eb",
}
STATUS = {
    "error": ("#a8322a", "#f08a80"),
    "warning": ("#8a5a00", "#e9b44c"),
    "ok": ("#2d6a3e", "#7fcf95"),
}
TYPE = {"caption": 12, "body": 13, "label": 13, "title": 15, "heading": 17, "display": 24}
WEIGHT = {"caption": 600, "body": 400, "label": 600, "title": 600, "heading": 600, "display": 650}
SPACE = (4, 8, 12, 16, 24, 32, 48)
RADIUS = 6
RADIUS_CARD = 10
FADE_MS = 200


def system_is_dark() -> bool:
    scheme = QGuiApplication.styleHints().colorScheme()
    if scheme != Qt.ColorScheme.Unknown:
        return scheme == Qt.ColorScheme.Dark
    return QGuiApplication.palette().color(QPalette.ColorRole.Window).lightness() < 128


def tokens(dark: bool | None = None) -> dict[str, str]:
    dark = system_is_dark() if dark is None else dark
    return dict(DARK if dark else LIGHT, mode="dark" if dark else "light")


def status_color(kind: str, dark: bool = False) -> str:
    return STATUS[kind][1 if dark else 0]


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
        (roles.ToolTipBase, "surface"),
        (roles.ToolTipText, "text"),
        (roles.Link, "accent"),
        (roles.LinkVisited, "accent_pressed"),
        (roles.Light, "surface"),
        (roles.Midlight, "sunken"),
        (roles.Mid, "border"),
        (roles.Dark, "border_strong"),
        (roles.Shadow, "text"),
        (roles.Accent, "accent"),
    ):
        pal.setColor(role, QColor(t[key]))
    disabled = QPalette.ColorGroup.Disabled
    for role in (roles.WindowText, roles.Text, roles.ButtonText):
        pal.setColor(disabled, role, QColor(t["text_muted"]))
    return pal


def stylesheet(t: dict[str, str]) -> str:
    down = (ASSETS / f"chevron_down_{t['mode']}.svg").as_posix()
    up = (ASSETS / f"chevron_up_{t['mode']}.svg").as_posix()
    return f"""
QToolTip {{ color: {t["text"]}; background: {t["surface"]};
  border: 1px solid {t["border_strong"]}; border-radius: {RADIUS}px; padding: 5px 8px; }}
QPushButton {{ color: {t["text"]}; background: {t["surface"]};
  border: 1px solid {t["border_strong"]}; border-radius: {RADIUS}px; padding: 5px 14px;
  min-height: 18px; }}
QPushButton:hover {{ background: {t["sunken"]}; }}
QPushButton:pressed {{ background: {t["border"]}; }}
QPushButton:focus {{ border: 2px solid {t["focus"]}; padding: 4px 13px; }}
QPushButton:disabled {{ color: {t["text_muted"]}; background: {t["window"]};
  border-color: {t["border"]}; }}
QPushButton[variant="primary"] {{ color: {t["on_accent"]}; background: {t["accent"]};
  border: 1px solid {t["accent_pressed"]}; font-weight: 600; }}
QPushButton[variant="primary"]:hover {{ background: {t["accent_hover"]}; }}
QPushButton[variant="primary"]:pressed {{ background: {t["accent_pressed"]}; }}
QPushButton[variant="primary"]:focus {{ border: 2px solid {t["focus"]}; }}
QPushButton[variant="quiet"] {{ background: transparent; border: 1px solid transparent; }}
QPushButton[variant="quiet"]:hover {{ background: {t["sunken"]}; }}
QPushButton[variant="quiet"]:pressed {{ background: {t["border"]}; }}
QPushButton[variant="quiet"]:focus {{ border: 2px solid {t["focus"]}; }}
QLineEdit, QAbstractSpinBox, QComboBox {{ color: {t["text"]}; background: {t["surface"]};
  border: 1px solid {t["border_strong"]}; border-radius: {RADIUS}px; padding: 4px 8px;
  selection-background-color: {t["accent"]}; selection-color: {t["on_accent"]}; }}
QLineEdit:focus, QAbstractSpinBox:focus, QComboBox:focus {{ border: 2px solid {t["focus"]};
  padding: 3px 7px; }}
QLineEdit:disabled, QAbstractSpinBox:disabled, QComboBox:disabled {{
  color: {t["text_muted"]}; background: {t["window"]}; border-color: {t["border"]}; }}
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
QComboBox QAbstractItemView {{ background: {t["surface"]}; color: {t["text"]};
  border: 1px solid {t["border_strong"]}; selection-background-color: {t["accent_soft"]};
  selection-color: {t["text"]}; padding: 4px; }}
QTabWidget::pane {{ border: 1px solid {t["border"]}; border-radius: {RADIUS}px; top: -1px; }}
QTabWidget::tab-bar {{ alignment: left; }}
QTabBar::tab {{ color: {t["text_muted"]}; background: transparent; padding: 6px 12px;
  border: none; border-bottom: 2px solid transparent; }}
QTabBar::tab:hover {{ color: {t["text"]}; }}
QTabBar::tab:selected {{ color: {t["text"]}; border-bottom: 2px solid {t["accent"]}; }}
QTabBar::tab:selected:focus {{ background: {t["accent_soft"]}; color: {t["accent"]};
  border-bottom: 2px solid {t["focus"]}; }}
QHeaderView::section {{ color: {t["text_muted"]}; background: {t["window"]}; border: none;
  border-bottom: 1px solid {t["border"]}; padding: 4px 8px; font-weight: 600; }}
QTreeView, QTableView, QListView {{ background: {t["surface"]};
  alternate-background-color: {t["window"]}; border: 1px solid {t["border"]};
  padding: 1px; }}
QTreeView:focus, QTableView:focus, QListView:focus {{ border: 2px solid {t["focus"]};
  padding: 0px; }}
QDockWidget::title {{ background: {t["window"]}; padding: 6px 8px; text-align: left; }}
QMenu {{ color: {t["text"]}; background: {t["surface"]}; border: 1px solid {t["border_strong"]};
  border-radius: {RADIUS}px; padding: 4px; }}
QMenu::item {{ padding: 5px 24px 5px 12px; border-radius: 4px; }}
QMenu::item:selected {{ background: {t["accent_soft"]}; color: {t["text"]}; }}
QMenu::item:disabled {{ color: {t["text_muted"]}; }}
QMenu::separator {{ height: 1px; background: {t["border"]}; margin: 4px 8px; }}
QScrollBar:vertical {{ background: transparent; width: 11px; margin: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 11px; margin: 0; }}
QScrollBar::handle {{ background: {t["border_strong"]}; border-radius: 3px; margin: 2px; }}
QScrollBar::handle:hover {{ background: {t["text_muted"]}; }}
QScrollBar::handle:vertical {{ min-height: 28px; }}
QScrollBar::handle:horizontal {{ min-width: 28px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; border: none; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}
"""


def apply(app: QApplication, dark: bool | None = None) -> dict[str, str]:
    t = tokens(dark)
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
