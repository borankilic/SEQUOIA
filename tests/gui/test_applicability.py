import re
from pathlib import Path

import pytest

import sequoia.components.builtin  # noqa: F401
from sequoia.engines.outcome import SimulationOutcome, compute_outcome
from sequoia.gui.applicability import (
    AVAILABLE,
    JOINT_VIEW,
    LIMITED,
    NOT_APPLICABLE,
    assess,
)
from sequoia.gui.recipes import ALL_TOOLS, TASKS
from sequoia.library.store import Library
from sequoia.setup.io import load_setup, setup_from_dict

ROOT = Path(__file__).resolve().parents[2]
LIBRARY = Library(ROOT / "library")
SETUPS = sorted((ROOT / "templates").glob("*.yaml")) + sorted(
    (ROOT / "setups" / "literature").glob("*.yaml")
)
COUNTING_TOOLS = ("Rate counts", "Histograms", "Monte Carlo", "Gaussian", "Photon counts", "CHSH")


def template(name):
    return load_setup(ROOT / "templates" / f"{name}.yaml")


def literature(name):
    return load_setup(ROOT / "setups" / "literature" / f"{name}.yaml")


def status(setup, outcome=None):
    a = assess(setup, LIBRARY, outcome)
    return {k: v.status for k, v in a.tools.items()}, {k: v.status for k, v in a.tasks.items()}


@pytest.mark.parametrize("setup", [template("malus_law"), literature("malus_waveplates")])
def test_malus_law_has_no_photon_counting(setup):
    a = assess(setup, LIBRARY)
    for name in COUNTING_TOOLS:
        assert a.tool(name).status == NOT_APPLICABLE, name
    assert "photodiodes" in a.tool("Rate counts").reason
    assert "Readouts & probes" in a.tool("Rate counts").fix
    for name in ("Links", "Readouts && probes", "Polarization", "Caustic", "Spectra", "Budget"):
        assert a.tool(name).status == AVAILABLE, name
    assert a.tool(JOINT_VIEW).status == NOT_APPLICABLE
    assert a.task("Source characterisation").status == NOT_APPLICABLE
    assert a.task("Polarization correlations / CHSH").status == NOT_APPLICABLE
    assert a.task("Photon-number / heralding").status == NOT_APPLICABLE
    assert a.task("Build check").ok and a.task("Beam & alignment").ok


def test_laser_without_polarization_optics_is_limited():
    tools, _ = status(template("laser_power_meter"))
    assert tools["Polarization"] == LIMITED
    assert tools["Rate counts"] == NOT_APPLICABLE


@pytest.mark.parametrize("name", ["hom", "spdc_car", "hbt_heralded", "bell_test"])
def test_pair_setups_have_rate_counts(name):
    setup = template(name)
    for outcome in (None, compute_outcome(setup, LIBRARY, None, None)):
        tools, tasks = status(setup, outcome)
        assert tools["Rate counts"] == AVAILABLE
        assert tools["Monte Carlo"] == AVAILABLE
        assert tools["Gaussian"] == AVAILABLE
        assert tasks["Source characterisation"] == AVAILABLE


def test_histograms_need_a_correlation_analysis():
    assert status(template("hbt_heralded"))[0]["Histograms"] == AVAILABLE
    hom = assess(template("hom"), LIBRARY).tool("Histograms")
    assert hom.status == LIMITED and "Analyses" in hom.fix


def test_chsh_needs_analysed_arms():
    tools, tasks = status(template("bell_test"))
    assert tools["CHSH"] == AVAILABLE and tools[JOINT_VIEW] == AVAILABLE
    assert tasks["Polarization correlations / CHSH"] == AVAILABLE
    tools, _ = status(template("hbt_heralded"))
    assert tools["CHSH"] == LIMITED
    assert status(template("mach_zehnder"))[0]["CHSH"] == NOT_APPLICABLE


def test_hom_task_needs_a_beam_splitter():
    assert status(template("hom"))[1]["Two-photon interference"] == AVAILABLE
    assert status(template("spdc_car"))[1]["Two-photon interference"] == LIMITED
    assert status(template("laser_power_meter"))[1]["Two-photon interference"] == NOT_APPLICABLE


def test_fock_setups_point_to_photon_counts():
    a = assess(template("fock_hom"), LIBRARY)
    assert a.tool("Photon counts").ok
    assert a.task("Photon-number / heralding").ok
    assert a.task("Two-photon interference").ok
    assert a.tool("Monte Carlo").status == NOT_APPLICABLE
    assert "Photon counts" in a.tool("Monte Carlo").fix
    assert a.tool("Gaussian").status == NOT_APPLICABLE
    assert a.tool("Rate counts").status == LIMITED


def test_fiber_only_setup_has_no_caustic():
    setup = setup_from_dict(
        {
            "instances": [
                {"id": "fbs", "part": "fiber/beamsplitter_50_50_810"},
                {"id": "d1", "part": "detectors/spad_si_generic", "settings": {"input": "fiber"}},
                {"id": "d2", "part": "detectors/spad_si_generic", "settings": {"input": "fiber"}},
            ],
            "links": [
                {
                    "id": "f1",
                    "kind": "fiber",
                    "from": "fbs.out_a",
                    "to": "d1.in",
                    "fiber": "fiber/smf_810",
                    "length": "1 m",
                },
                {
                    "id": "f2",
                    "kind": "fiber",
                    "from": "fbs.out_b",
                    "to": "d2.in",
                    "fiber": "fiber/smf_810",
                    "length": "1 m",
                },
            ],
        }
    )
    caustic = assess(setup, LIBRARY).tool("Caustic")
    assert caustic.status == NOT_APPLICABLE and "fiber" in caustic.reason


def test_pair_photons_only_have_no_caustic():
    assert status(template("bell_test"))[0]["Caustic"] == NOT_APPLICABLE
    assert status(template("hom"))[0]["Caustic"] == AVAILABLE


def test_empty_canvas():
    a = assess(setup_from_dict({}), LIBRARY)
    assert a.tool("Diagnostics").ok
    assert a.tool("Compare").status == LIMITED
    for name in ("Links", "Caustic", "Rate counts", "Sweeps", "Photon counts"):
        assert a.tool(name).status == NOT_APPLICABLE
        assert "empty" in a.tool(name).reason
    assert a.task("Build check").ok and a.task(ALL_TOOLS).ok


def test_unpumped_crystal():
    setup = setup_from_dict(
        {"instances": [{"id": "crystal", "part": "nonlinear/ppktp_type2_10mm"}]}
    )
    a = assess(setup, LIBRARY)
    assert a.tool("Gaussian").status == LIMITED
    assert "pump laser" in a.tool("Gaussian").reason


def test_setup_errors_block_result_tools():
    setup = template("hom")
    broken = SimulationOutcome(revision=0)
    a = assess(setup, LIBRARY, broken)
    for name in ("Links", "Rate counts", "Caustic", "Budget"):
        assert a.tool(name).status == NOT_APPLICABLE and "Diagnostics" in a.tool(name).fix
    assert a.tool("Diagnostics").ok and a.tool("Compare").ok


@pytest.mark.parametrize("path", SETUPS, ids=lambda p: p.stem)
def test_every_verdict_explains_itself(path):
    setup = load_setup(path)
    a = assess(setup, LIBRARY, compute_outcome(setup, LIBRARY, None, None))
    assert set(a.tasks) == set(TASKS)
    for name, verdict in {**a.tools, **a.tasks}.items():
        if verdict.ok:
            continue
        assert verdict.reason and verdict.fix, name
        text = verdict.text()
        assert text.startswith(("Limited:", "Not available:")) and "To use it:" in text
        assert verdict.headline and len(verdict.headline) <= 70, verdict.headline
        assert not re.search(r"\b[a-z]+_[a-z0-9_]+\b", text), text


def test_results_dock_shows_banner(qtbot):
    from sequoia.gui.results import ResultsDock

    setup = template("malus_law")
    dock = ResultsDock()
    qtbot.addWidget(dock)
    dock.provider = lambda: (setup, LIBRARY)
    dock.set_outcome(compute_outcome(setup, LIBRARY, None, None))
    dock.resize(900, 320)
    dock.show()
    dock.show_tool(dock.links)
    links = dock.tool_pages[dock.links]
    assert not links.banner.isVisibleTo(dock)
    dock.show_tool(dock.counts)
    page = dock.tool_pages[dock.counts]
    assert dock.current_tool() is dock.counts
    assert page.banner.isVisibleTo(dock) and page.veil.isVisibleTo(dock)
    banner = page.banner.label.text()
    assert "Not available" in banner and "only photodiodes" in banner and "To use it:" in banner
    assert "classical power" in page.banner.toolTip()
    assert page.banner.animation.state() == page.banner.animation.State.Running
    tip = dock.tabs.tabToolTip(dock.tabs.indexOf(dock.counts))
    assert "Not available:" in tip
    assert dock.tabs.tabText(dock.tabs.indexOf(dock.counts)) == "Rate counts"
    assert page.scroll.widget() is page.body and page.scroll.widgetResizable()
    assert dock.counts.parent() is page.body and page.banner.parent() is page.body
    row = TASKS.index("Source characterisation")
    assert dock.task_list.item(row).toolTip().startswith("Not available:")
    assert dock.task_list.item(row).text() == "Source characterisation"
    dock.show_task("Source characterisation")
    assert dock.task_banner.isVisibleTo(dock)
    assert dock.task_tabs.widget(0) is dock.tools["Rate counts"]
    dock.show_task("Build check")
    assert not dock.task_banner.isVisibleTo(dock)


def test_results_dock_polarization_joint_view(qtbot):
    from sequoia.gui.results import ResultsDock

    setup = template("malus_law")
    dock = ResultsDock()
    qtbot.addWidget(dock)
    dock.provider = lambda: (setup, LIBRARY)
    dock.set_outcome(compute_outcome(setup, LIBRARY, None, None))
    page = dock.tool_pages[dock.polarization]
    dock.polarization.views.setCurrentIndex(0)
    assert page.banner.isHidden()
    dock.polarization.views.setCurrentIndex(1)
    assert not page.banner.isHidden()
    assert "pair source" in page.banner.label.text()


def test_results_dock_rechecks_after_edits(qtbot):
    from sequoia.gui.results import ResultsDock

    current = {"setup": template("malus_law")}
    dock = ResultsDock()
    qtbot.addWidget(dock)
    dock.provider = lambda: (current["setup"], LIBRARY)
    dock.refresh_applicability()
    assert dock.tool_verdict("Rate counts").status == NOT_APPLICABLE
    current["setup"] = template("hom")
    dock._document_edited()
    qtbot.waitUntil(lambda: dock.tool_verdict("Rate counts").ok, timeout=2000)
