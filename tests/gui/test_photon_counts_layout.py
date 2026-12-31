import pytest
from PySide6.QtWidgets import QMainWindow, QPushButton

from sequoia.gui import theme
from sequoia.gui.fock_panel import FockTab


@pytest.fixture(params=[False, True], ids=["light", "dark"])
def themed(qapp, request):
    palette, sheet, mode = qapp.palette(), qapp.styleSheet(), qapp.property("sequoia_theme")
    theme.apply(qapp, dark=request.param)
    yield
    qapp.setStyleSheet(sheet)
    qapp.setPalette(palette)
    qapp.setProperty("sequoia_theme", mode)


@pytest.mark.parametrize("mode", [0, 1])
def test_photon_counts_fits_1280_with_the_app_theme(themed, qtbot, mode):
    win = QMainWindow()
    t = FockTab(lambda: (None, None), win)
    win.setCentralWidget(t)
    qtbot.addWidget(win)
    t.mode_box.setCurrentIndex(mode)
    win.resize(1280, 800)
    win.show()
    qtbot.waitExposed(win)
    assert win.width() == 1280 and t.minimumSizeHint().width() <= 1280
    for b in t.findChildren(QPushButton):
        if b.isVisible() and b.text():
            assert b.width() >= b.fontMetrics().horizontalAdvance(b.text()), b.text()
    t.seed.setValue(t.seed.maximum())
    t.shots.setValue(t.shots.maximum())
    for box in (t.seed, t.shots, t.duration, t.n_max_pairs):
        if box.isVisible():
            text = box.lineEdit().text()
            assert box.lineEdit().fontMetrics().horizontalAdvance(text) <= box.lineEdit().width()
    t.shutdown()
