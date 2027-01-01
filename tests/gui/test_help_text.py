import re
from pathlib import Path

import sequoia.components.builtin  # noqa: F401
from sequoia.components.base import CATEGORIES, registered_types
from sequoia.gui import help_text
from sequoia.gui.document import SetupDocument
from sequoia.gui.inspector.fields import HelpGlyph
from sequoia.gui.inspector.panel import InspectorPanel
from sequoia.library.store import Library
from sequoia.measurement import Measurement
from sequoia.setup.model import CableLink, FiberLink, FreeSpaceLink

REAL_LIBRARY = Path(__file__).resolve().parents[2] / "library"
SNAKE = re.compile(r"\b[a-z]+_[a-z_]+\b")


def _rows_ok(rows, glyph=True):
    for name, row in rows.items():
        assert row.tip, name
        assert row.label.toolTip() == row.tip, name
        assert row.editor.toolTip() == row.tip, name
        if not glyph:
            assert row.help is None, name
            continue
        assert isinstance(row.help, HelpGlyph), name
        assert row.help.toolTip() == row.tip, name
        assert row.help.width() <= 16 and row.help.height() <= 16


def test_every_component_parameter_is_explained():
    missing = []
    for name, cls in registered_types().items():
        assert help_text.explain_type(name), name
        for group, model in (("settings", cls.Settings), ("params", cls.Params)):
            for field in model.model_fields:
                if not help_text.explain(name, field, group):
                    missing.append(f"{name}.{field}")
    assert not missing, missing


def test_contexts_sections_categories_actions_are_explained():
    for model in (FreeSpaceLink, FiberLink, CableLink):
        for field in model.model_fields:
            if field not in ("id", "kind", "src", "dst"):
                assert help_text.explain("link", field), field
    for field in Measurement.model_fields:
        if field != "window_convention":
            assert help_text.explain("measurement", field), field
    for category in CATEGORIES:
        assert help_text.explain_category(category), category
    for section in ("settings", "overrides", "placement", "setup", "analyses", "measurement"):
        assert help_text.explain_section(section)
    for key in ("run", "sweep", "montecarlo", "fock", "gaussian", "save", "undo"):
        assert help_text.explain_action(key)


def test_explanations_read_as_plain_english():
    texts = [
        *help_text.GENERIC.values(),
        *(t for d in help_text.BY_TYPE.values() for t in d.values()),
        *(t for d in help_text.CONTEXTS.values() for t in d.values()),
        *help_text.SECTIONS.values(),
        *help_text.TYPES.values(),
        *help_text.ACTIONS.values(),
    ]
    for text in texts:
        assert 10 < len(text) < 420, text
        assert not SNAKE.search(text.replace("spad_s", "")), text


def test_specific_override_beats_generic():
    assert help_text.explain("Laser", "power", "settings") != help_text.explain(
        "Laser", "power", "params"
    )
    assert "Malus" in help_text.explain("Polarizer", "angle")
    assert help_text.explain("Mirror", "wavefront_error") == help_text.GENERIC["wavefront_error"]
    assert help_text.explain("Nothing", "no_such_field") is None


def test_inspector_rows_carry_help(qtbot):
    library = Library(REAL_LIBRARY)
    doc = SetupDocument(library)
    panel = InspectorPanel(doc)
    qtbot.addWidget(panel)
    seen = set()
    for info in library.index():
        if info.error is not None or info.category in (None, "probes") or info.type in seen:
            continue
        seen.add(info.type)
        iid = doc.add_instance(info.ref, [0, 0])
        panel.show_selection("instance", iid)
        form = panel.form
        _rows_ok({"id": form.id_row, **form.placement}, glyph=False)
        assert isinstance(form.placement_group.help, HelpGlyph)
        assert not form.placement_group.is_expanded()
        assert form.flip_box.toolTip()
        for sub in (form.settings_form, form.overrides_form):
            if sub is not None:
                _rows_ok(sub.rows)
        if form.overrides_group is not None:
            assert isinstance(form.overrides_group.help, HelpGlyph)
            assert "<b>Overrides</b>" in form.overrides_group.help.toolTip()
    assert len(seen) >= 25


def test_probe_link_setup_and_measurement_rows_carry_help(qtbot, doc):
    panel = InspectorPanel(doc)
    qtbot.addWidget(panel)
    laser = doc.add_instance("sources/laser", [0, 0])
    mirror = doc.add_instance("freespace/mirror", [4, 0])
    link = doc.add_link("free_space", f"{laser}.out", f"{mirror}.in")
    probe = doc.add_probe("probes/powermeter", link)
    panel.show_selection("probe", probe)
    _rows_ok({"id": panel.form.id_row}, glyph=False)
    panel.show_selection("link", link)
    _rows_ok({"id": panel.form.id_row}, glyph=False)
    _rows_ok(panel.form.form.rows)
    panel.show_selection(None)
    form = panel.form
    _rows_ok({k: v for k, v in form.rows.items() if k != "grid_cell"}, glyph=False)
    _rows_ok({"grid_cell": form.rows["grid_cell"]})
    _rows_ok(form.measurement.rows)
    assert isinstance(form.measurement_group.help, HelpGlyph)
    analysis = form.analyses
    analysis.start_add()
    assert analysis.form.helps and all(h.toolTip() for h in analysis.form.helps.values())


def test_tooltip_format():
    tip = help_text.tooltip_html("Focal length", help_text.GENERIC["focal_length"], "length")
    assert tip.startswith("<table width='320'>")
    assert "<b>Focal length</b>" in tip and "· length" in tip


def test_palette_and_actions_have_tips(qtbot, parts_library):
    from sequoia.gui.palette import Palette

    palette = Palette(parts_library)
    qtbot.addWidget(palette)
    tips = [item.toolTip(0) for item in palette._all_items() if item.data(0, 256)]
    assert tips and all("<b>" in t for t in tips)
    top = palette.tree.topLevelItem(0)
    assert top.toolTip(0)


JARGON = re.compile(
    r"docs/|\.md\b|\.py\b|\bspdcalc\b|\bdeg\b|\bdegC\b|\bum\b|<->|->|\^|\bsqrt|\blambda\b"
    r"|\bphi\b|\btheta\b|\|[A-Za-z_ ,]+>"
)


def test_part_and_setup_descriptions_read_as_plain_english():
    import yaml

    root = REAL_LIBRARY.parent
    files = [
        *REAL_LIBRARY.rglob("part.yaml"),
        *(root / "templates").glob("*.yaml"),
        *(root / "setups").rglob("*.yaml"),
    ]
    bad = []
    for path in files:
        data = yaml.safe_load(path.read_text())
        for key in ("name", "description"):
            text = data.get(key) or ""
            if JARGON.search(text) or (key == "description" and SNAKE.search(text)):
                bad.append(f"{path.relative_to(root)}: {key}")
    assert not bad, bad


def test_long_part_description_is_collapsed_with_more_link(qtbot):
    doc = SetupDocument(Library(REAL_LIBRARY))
    panel = InspectorPanel(doc)
    qtbot.addWidget(panel)
    panel.show_selection("instance", doc.add_instance("nonlinear/ppktp_type2_10mm", [0, 0]))
    header = panel.form.header
    assert "href='more'" in header.about.text()
    header.about.linkActivated.emit("more")
    assert "href='less'" in header.about.text() and "40%" in header.about.text()
    labels = header.findChildren(type(header.about))
    assert not any("nonlinear/" in label.text() for label in labels)
    row = panel.form.settings_form.rows["temperature"]
    assert "°C or K" in row.tip and "degC" not in row.tip
