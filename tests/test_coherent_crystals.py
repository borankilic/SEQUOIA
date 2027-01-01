import math
from pathlib import Path

import numpy as np
import pytest
import yaml

import sequoia.components.builtin  # noqa: F401
from sequoia.analysis.chsh import run_chsh
from sequoia.analysis.metrics import BELL, concurrence, fidelity
from sequoia.components.base import Context
from sequoia.components.polarization import PBS
from sequoia.engines.cache import RunCache
from sequoia.engines.gaussian import simulate_gaussian
from sequoia.engines.montecarlo import simulate_timetags
from sequoia.engines.rates import simulate_rates
from sequoia.fock.circuit import FockError
from sequoia.library.store import Library
from sequoia.light.gaussian import GaussianMode
from sequoia.light.state import Beam
from sequoia.setup.io import setup_from_dict

ROOT = Path(__file__).resolve().parents[1]
LIB = Library(ROOT / "library")
TEMPLATE = ROOT / "templates" / "sagnac_two_crystal.yaml"
ARMS = ("s_a0", "s_b0")


@pytest.fixture(scope="module")
def cache():
    return RunCache()


def sagnac(settings=None, overrides=None, extra=None):
    data = yaml.safe_load(TEMPLATE.read_text())
    for inst in data["instances"]:
        inst.setdefault("settings", {}).update((settings or {}).get(inst["id"], {}))
        inst.setdefault("overrides", {}).update((overrides or {}).get(inst["id"], {}))
    if extra is not None:
        extra(data)
    return setup_from_dict(data)


def run(cache, **kw):
    return simulate_rates(sagnac(**kw), LIB, cache=cache)


def arm_state(result):
    return result.pair_states[ARMS]


def codes(result):
    return {i.code for i in result.issues}


def test_pbs_second_input_is_unitary():
    pbs = PBS(PBS.Params(), PBS.Settings())
    mode = GaussianMode.from_waist(810e-9, 1e-3)
    beam = Beam("x", np.array([810e-9]), np.eye(2, dtype=complex)[None], 0.0, 0.0, mode)
    ctx = Context()
    u = np.zeros((4, 4), dtype=complex)
    for col, port in ((0, "in"), (2, "in_b")):
        for out, b in pbs.propagate(port, beam, ctx):
            row = 0 if out == "out_t" else 2
            u[row : row + 2, col : col + 2] = b.jones[0]
    assert np.allclose(u.conj().T @ u, np.eye(4))
    assert np.allclose(u[0:2, 0:2], np.diag([1, 0]))
    assert np.allclose(u[2:4, 0:2], np.diag([0, -1j]))
    assert np.allclose(u[2:4, 2:4], np.diag([1, 0]))
    assert np.allclose(u[0:2, 2:4], np.diag([0, -1j]))


def test_symmetric_sagnac_gives_psi_plus(cache):
    r = run(cache)
    assert "crystal_1+crystal_2" in r.sources
    s = arm_state(r)
    assert s["concurrence"] > 0.95
    assert s["bell_fidelity"]["psi+"] > 0.95
    assert not codes(r) & {"coherent_group_incompatible", "coherent_group_distinguishable"}


def test_singles_are_the_incoherent_sum_and_d_basis_coincidences_are_not(cache):
    diag = {"hwp_a": {"angle": "22.5 deg"}, "hwp_b": {"angle": "22.5 deg"}}
    both = run(cache, settings=diag)
    off = {"coherent_pumping": False}
    mixed = run(cache, settings=diag, overrides={"crystal_1": off, "crystal_2": off})
    assert set(mixed.sources) == {"crystal_1", "crystal_2"}
    for ch, data in both.channels.items():
        by = mixed.channels[ch]["pair_by_source"]
        assert data["incident_pair_hz"] == pytest.approx(sum(by.values()), rel=1e-9)
    tt, tr = both.analyses["tt"]["true_hz"], both.analyses["tr"]["true_hz"]
    mtt, mtr = mixed.analyses["tt"]["true_hz"], mixed.analyses["tr"]["true_hz"]
    assert mtt == pytest.approx(mtr, rel=0.05)
    assert (tt - tr) / (tt + tr) > 0.95
    assert tt + tr == pytest.approx(mtt + mtr, rel=0.02)
    assert arm_state(mixed)["concurrence"] < 0.05


def test_d_basis_visibility(cache):
    r = run(cache, settings={"hwp_a": {"angle": "22.5 deg"}, "hwp_b": {"angle": "22.5 deg"}})
    tt, tr = r.analyses["tt"]["true_hz"], r.analyses["tr"]["true_hz"]
    rt, rr = r.analyses["rt"]["true_hz"], r.analyses["rr"]["true_hz"]
    assert (tt + rr - tr - rt) / (tt + rr + tr + rt) > 0.95


@pytest.mark.parametrize("angle", [10.0, 15.0])
def test_concurrence_follows_the_pump_split(cache, angle):
    pump = {"hwp_pump": {"angle": f"{angle} deg"}}
    off = {"coherent_pumping": False}
    r = run(cache, settings=pump)
    split = run(cache, settings=pump, overrides={"crystal_1": off, "crystal_2": off})
    r1, r2 = (split.sources[k]["rate_hz"] for k in ("crystal_1", "crystal_2"))
    assert r1 / r2 == pytest.approx(math.tan(math.radians(2 * angle)) ** -2, rel=0.05)
    assert arm_state(r)["concurrence"] == pytest.approx(
        2 * math.sqrt(r1 * r2) / (r1 + r2), abs=1e-3
    )


def test_pump_phase_flips_psi_plus_to_psi_minus(cache):
    def shifter(data):
        data["instances"].append(
            {
                "id": "phase",
                "part": "polarization/phase_shifter_ideal",
                "position": [16, -3],
                "settings": {"phase": "180 deg"},
            }
        )
        links = data["links"]
        link = next(x for x in links if x["id"] == "p_1")
        link["to"] = "phase.in"
        link["length"] = "41 mm"
        links.append(
            {
                "id": "p_1b",
                "kind": "free_space",
                "from": "phase.out",
                "to": "crystal_1.in",
                "length": "41 mm",
            }
        )

    plain = run(cache)
    flipped = run(cache, extra=shifter)
    s = arm_state(flipped)
    assert s["bell_fidelity"]["psi-"] > 0.95
    assert s["concurrence"] > 0.95
    for ch, data in plain.channels.items():
        assert flipped.channels[ch]["singles_hz"] == pytest.approx(data["singles_hz"], rel=1e-6)

    def longer(data):
        link = next(x for x in data["links"] if x["id"] == "p_1")
        link["length"] = f"{82 + 405e-6 / 2} mm"

    shifted = run(cache, extra=longer)
    assert arm_state(shifted)["bell_fidelity"]["psi-"] > 0.95


def test_different_temperature_makes_the_crystals_distinguishable(cache):
    r = run(cache, settings={"crystal_2": {"temperature": "60 degC"}})
    assert "crystal_1+crystal_2" in r.sources
    assert "coherent_group_distinguishable" in codes(r)
    assert arm_state(r)["concurrence"] < 0.05


def test_different_lattice_is_incoherent_with_a_warning(cache):
    r = run(cache, overrides={"crystal_2": {"delay_window": "20 ns"}})
    assert "coherent_group_incompatible" in codes(r)
    assert set(r.sources) == {"crystal_1", "crystal_2"}
    assert arm_state(r)["concurrence"] < 0.05


def test_pair_state_matches_the_coincidence_tomography(cache):
    r = run(cache)
    rho = arm_state(r)["rho"]
    assert fidelity(rho, BELL["psi+"]) == pytest.approx(arm_state(r)["bell_fidelity"]["psi+"])
    assert concurrence(rho) == pytest.approx(arm_state(r)["concurrence"])


def test_chsh_reaches_tsirelson(cache):
    r = run_chsh(
        sagnac(),
        LIB,
        "settings:hwp_a.angle",
        "settings:hwp_b.angle",
        [0.0, 22.5],
        [-11.25, -33.75],
        quantity="true_hz",
        cache=cache,
    )
    assert abs(r.s) == pytest.approx(2 * math.sqrt(2), rel=0.03)


def test_monte_carlo_uses_the_coherent_pattern_probabilities(cache):
    setup = sagnac(settings={"hwp_a": {"angle": "22.5 deg"}, "hwp_b": {"angle": "22.5 deg"}})
    rates = simulate_rates(setup, LIB, cache=cache)
    tags = simulate_timetags(setup, LIB, duration=0.2, seed=3, cache=cache)
    model = tags.truth["sources"]["crystal_1+crystal_2"]
    prob = dict((tuple(k), v) for k, v in model["patterns"])
    tr = prob.get(("det_at", "det_br"), 0.0)
    tt = prob.get(("det_at", "det_bt"), 0.0)
    assert tt > 20 * max(tr, 1e-30)
    assert rates.analyses["tt"]["true_hz"] > 20 * rates.analyses["tr"]["true_hz"]


def test_gaussian_engine_uses_the_coherent_state(cache):
    setup = sagnac(settings={"hwp_a": {"angle": "22.5 deg"}, "hwp_b": {"angle": "22.5 deg"}})
    rates = simulate_rates(setup, LIB, cache=cache)
    g = simulate_gaussian(setup, LIB, cache=cache)
    singles = rates.channels["tagger.ch1"]["singles_hz"]
    assert g.rate("tagger.ch1") == pytest.approx(singles, rel=0.01)
    assert g.rate("tagger.ch1", "tagger.ch4") > 10 * g.rate("tagger.ch1", "tagger.ch3")


def test_fock_backend_refuses_the_coherent_group(cache):
    from sequoia.fock.setup_sources import _discover

    with pytest.raises(FockError, match="coherently"):
        _discover(sagnac(), LIB, None, None, cache)
