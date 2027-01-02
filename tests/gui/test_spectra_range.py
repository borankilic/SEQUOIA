import numpy as np

from sequoia.gui.analysis_tabs import SpectraTab


def test_photon_spectrum_resets_range_after_single_line(qtbot):
    tab = SpectraTab()
    qtbot.addWidget(tab)
    tab.plot.setXRange(404.0, 406.0, padding=0)
    nu = 299792458.0 / (np.linspace(805, 815, 21) * 1e-9)
    coherency = np.zeros((21, 2, 2), complex)
    coherency[:, 0, 0] = 1.0
    tab.redraw_photons(None, "f_a", {"signal": {"nu": nu, "coherency": coherency}})
    assert all(tab.plot.getViewBox().autoRangeEnabled())


def test_axis_scale_stays_one_after_a_tiny_range(qtbot):
    tab = SpectraTab()
    qtbot.addWidget(tab)
    tab.plot.setYRange(0.0, 1e-14, padding=0)
    nu = 299792458.0 / (np.linspace(805, 815, 21) * 1e-9)
    coherency = np.zeros((21, 2, 2), complex)
    coherency[:, 0, 0] = 48.0
    tab.redraw_photons(None, "f_a", {"signal": {"nu": nu, "coherency": coherency}})
    assert tab.plot.getPlotItem().getAxis("left").autoSIPrefixScale == 1.0
