from pathlib import Path

import pytest
from PySide6.QtCore import QSettings

import sequoia.components.builtin  # noqa: F401
from sequoia.components.base import CATEGORIES, registered_types
from sequoia.gui.canvas.items import ComponentItem, ProbeItem
from sequoia.gui.inspector.fields import FieldRow
from sequoia.gui.main_window import MainWindow
from sequoia.gui.names import (
    CATEGORY_NAMES,
    TYPE_NAMES,
    analysis_label,
    field_label,
    humanize_id,
    part_title,
    problem_label,
)
from sequoia.gui.palette import Palette
from sequoia.library.store import Library
from sequoia.yamlio import load_yaml

ROOT = Path(__file__).resolve().parents[2]
WAIT = 60000


def test_every_registered_type_and_category_has_a_display_name():
    assert set(registered_types()) <= set(TYPE_NAMES)
    assert set(CATEGORIES) <= set(CATEGORY_NAMES)
    assert TYPE_NAMES["SPDCCrystal"][1] == "SPDC crystal"
    assert TYPE_NAMES["PBS"][1] == "Polarizing beam splitter"


def test_humanized_ids_have_no_underscores():
    ids = set()
    for path in [*ROOT.glob("templates/*.yaml"), *ROOT.glob("setups/*.yaml")]:
        data = load_yaml(path)
        ids |= {i["id"] for i in data.get("instances", [])}
        ids |= {p["id"] for p in data.get("probes") or []}
        ids |= {a["name"] for a in data.get("analyses") or []}
    assert ids
    assert all("_" not in humanize_id(i) for i in ids)
    assert humanize_id("collect_lens") == "Collect lens"
    assert humanize_id("cpl_signal") == "Signal coupler"
    assert humanize_id("spad_h") == "SPAD H"
    assert humanize_id("hwp_405_zero_order") == "HWP 405 zero order"
    assert humanize_id("m1") == "Mirror 1"
    assert humanize_id("cpl_at") == "Coupler AT"


def test_field_analysis_and_problem_labels():
    assert field_label("polarization_extinction_ratio") == "Polarization extinction ratio"
    assert field_label("waist_radius") == "Waist radius"
    assert field_label("m_squared") == "M²"
    assert field_label("d_eff") == "d<sub>eff</sub>"
    spec = {"name": "herald_a", "type": "coincidences", "channels": ["tagger.ch1", "tagger.ch2"]}
    assert analysis_label(spec) == "Herald A: coincidences, tagger ch 1 × ch 2"
    assert problem_label("low_coupling") == "Low fiber coupling"
    assert "_" not in problem_label("pump_polarization_mismatch")
    assert part_title("generic", "idealised source", "sources/x") == "Idealised source"
    assert part_title(None, None, "probes/power_meter") == "Power meter"


def test_palette_shows_proper_english(qtbot):
    palette = Palette(Library(ROOT / "library"))
    qtbot.addWidget(palette)
    texts = [item.text(0) for item in palette._all_items()]
    assert texts
    assert not any("_" in t or t.lower().startswith("generic") for t in texts)
    assert "Fock-state source" in texts and "Free-space optics" in texts


@pytest.fixture
def window(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    w = MainWindow(Library(ROOT / "library"), settings=settings)
    w.confirm_discard = lambda _w: "discard"
    w.show_error = lambda title, message: pytest.fail(f"{title}: {message}")
    qtbot.addWidget(w)
    w.show()
    return w


def test_hbt_canvas_and_inspector_labels_have_no_underscores(window, qtbot):
    assert window.open_path(ROOT / "templates" / "hbt_heralded.yaml")
    qtbot.waitUntil(lambda: window.controller.last_outcome is not None, timeout=WAIT)
    qtbot.waitUntil(lambda: not window.controller.busy, timeout=WAIT)
    items = [i for i in window.scene.items() if isinstance(i, ComponentItem | ProbeItem)]
    names = [i.display_name if isinstance(i, ComponentItem) else i.label for i in items]
    assert names and not any("_" in n for n in names)
    assert "Signal coupler" in names
    analyses = window.inspector.form.analyses.list
    shown = [analyses.item(i).text() for i in range(analyses.count())]
    assert shown and not any("_" in t for t in shown)
    window.scene.select("crystal")
    qtbot.wait(20)
    labels = [r.label.text() for r in window.inspector.findChildren(FieldRow)]
    assert labels and not any("_" in t for t in labels)
