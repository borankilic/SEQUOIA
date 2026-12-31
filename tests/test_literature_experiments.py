import math
from pathlib import Path

import numpy as np
import pytest
import spdcalc

from sequoia.analysis import metrics as M
from sequoia.analysis.chsh import run_chsh
from sequoia.analysis.correlation import analyse_tags
from sequoia.analysis.sweep import with_values
from sequoia.engines.cache import RunCache
from sequoia.engines.gaussian import prepare_gaussian, simulate_gaussian
from sequoia.engines.montecarlo import simulate_timetags
from sequoia.engines.outcome import compute_outcome
from sequoia.engines.rates import _joint_survival
from sequoia.fock.from_setup import build_experiment_from_setup, run_setup_experiment
from sequoia.library.store import Library
from sequoia.setup.io import load_setup, setup_from_dict, setup_to_dict

ROOT = Path(__file__).resolve().parents[1]
LIT = ROOT / "setups" / "literature"
LIBRARY = Library(ROOT / "library")
C = 299792458.0


@pytest.fixture(scope="module")
def cache():
    return RunCache()


def load(name):
    return load_setup(LIT / f"{name}.yaml")


def run(setup, cache, *assignments):
    if assignments:
        setup = with_values(setup, list(assignments))
    out = compute_outcome(setup, LIBRARY, cache, None)
    assert not out.has_errors, [i.message for i in out.issues]
    return out


def codes(out):
    return {i.code for i in out.issues}


def hom_rate(setup, cache, length_mm, *extra):
    return run(setup, cache, ("link:delay_arm.length", length_mm, "mm"), *extra).rates.analyses[
        "hom"
    ]


def ktp_walkoff(length_m, temperature_c=27.4):
    def n(lam):
        return np.array(spdcalc.get_crystal_indices("KTP", lam, temperature_c + 273.15))

    h = 0.5
    ng = n(810.0) - 810.0 * (n(810.0 + h) - n(810.0 - h)) / (2 * h)
    return (ng[2] - ng[1]) * length_m / C


DIP_MM = 100.54


def test_hom_dip_triangle_centre_and_distinguishability(cache):
    s = load("hom_dip")
    top = np.mean([hom_rate(s, cache, x)["true_hz"] for x in (99.0, 102.4)])
    dip = hom_rate(s, cache, DIP_MM)
    assert dip["two_photon_visibility"] > 0.99
    left = [(x, hom_rate(s, cache, x)["true_hz"]) for x in (100.2, 100.3, 100.4)]
    right = [(x, hom_rate(s, cache, x)["true_hz"]) for x in (100.7, 100.8, 100.9)]
    edges = []
    for pts in (left, right):
        k, b = np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)
        edges.append((top - b) / k)
    base_s = (edges[1] - edges[0]) * 1e-3 / C
    assert base_s == pytest.approx(ktp_walkoff(10e-3), rel=0.03)
    centre_s = ((edges[0] + edges[1]) / 2 - 100.0) * 1e-3 / C
    assert centre_s == pytest.approx(ktp_walkoff(10e-3) / 2, abs=0.05e-12)
    marked = hom_rate(s, cache, DIP_MM, ("settings:hwp_idler.angle", 0, "deg"))
    assert abs(marked["two_photon_visibility"]) < 0.01
    assert marked["true_hz"] == pytest.approx(top, rel=0.01)


@pytest.mark.parametrize("length_mm", [10, 20])
def test_y_polarized_signal_leads_the_z_polarized_idler_by_half_the_walkoff(cache, length_mm):
    # Type2_e_eo of KTP at theta = 90 deg is pump y -> signal y (H) + idler z (V); z is slow
    s = load_setup(ROOT / "templates" / "spdc_car.yaml")
    peak = run(s, cache, ("overrides:crystal.length", length_mm, "mm")).rates.analyses["pairs"][
        "peak_s"
    ]
    assert peak == pytest.approx(-ktp_walkoff(length_mm * 1e-3) / 2, abs=0.05e-12)


def test_hom_dip_width_follows_gaussian_bandwidth(cache):
    s = load("hom_bandwidth")
    for bw in (0.5, 1.0):
        sb = with_values(s, [("overrides:source.bandwidth", bw, "nm")])
        off = hom_rate(sb, cache, 110)["true_hz"]
        dnu = C * bw * 1e-9 / 810e-9**2
        assert hom_rate(sb, cache, 100)["true_hz"] / off < 1e-6
        for tau in (0.5e-12, 1e-12):
            ratio = hom_rate(sb, cache, 100 + tau * C * 1e3)["true_hz"] / off
            expected = 1 - math.exp(-((2 * math.pi * dnu * tau) ** 2) / (4 * math.log(2)))
            assert ratio == pytest.approx(expected, abs=0.005)


def test_heralded_g2_pulsed_rates_and_gaussian(cache):
    s = load("heralded_g2_pulsed")
    rates = run(s, cache).rates.analyses
    g2_pulse = rates["g2_ab"]["g2_per_pulse"]
    bunching = rates["hbt"]["multimode_bunching"]
    assert g2_pulse - 1 == pytest.approx(bunching, abs=2e-3)
    assert 1.02 < g2_pulse < 1.2
    assert rates["hbt"]["g2_heralded"] < 0.05
    g = prepare_gaussian(s, LIBRARY, cache=cache)
    r1 = g.evaluate(1.0, None, 12)
    mu = r1.sources["crystal"]["pairs_per_window"]
    eta_h = r1.probability("tagger.ch1") / mu
    assert r1.analyses["g2_ab"]["g2_at_center"] == pytest.approx(g2_pulse, rel=0.005)
    predicted = mu * (2 - eta_h) * (1 + bunching)
    assert r1.analyses["hbt"]["g2_heralded"] == pytest.approx(predicted, rel=0.05)
    g2s = [g.evaluate(x, None, 12).analyses["hbt"]["g2_heralded"] for x in (1.0, 10.0, 100.0)]
    assert g2s[0] < g2s[1] < g2s[2] < 1.0
    assert g2s[2] > 0.8


@pytest.mark.parametrize("v", [1.0, 0.97, 0.5])
def test_chsh_werner(cache, v):
    s = with_values(load("chsh_bell"), [("overrides:source.visibility", v, "")])
    r = run_chsh(
        s,
        LIBRARY,
        "settings:hwp_a.angle",
        "settings:hwp_b.angle",
        [0, 22.5],
        [11.25, 33.75],
        cache=cache,
    )
    assert abs(r.s) == pytest.approx(2 * math.sqrt(2) * v, abs=2e-3)
    assert r.violates is (v > 0.75)


def test_chsh_product_state_obeys_local_bound(cache):
    r = run_chsh(
        load("chsh_product_state"),
        LIBRARY,
        "settings:hwp_a.angle",
        "settings:hwp_b.angle",
        [0, 22.5],
        [11.25, 33.75],
        cache=cache,
    )
    assert abs(r.s) == pytest.approx(math.sqrt(2), abs=2e-3)
    assert not r.violates


@pytest.mark.parametrize("state,phase,v", [("phi+", 0, 0.97), ("phi+", 90, 1.0)])
def test_two_qubit_tomography(cache, state, phase, v):
    d = setup_to_dict(load("two_qubit_tomography"))
    for i in d["instances"]:
        if i["id"] == "source":
            i["overrides"] = {"visibility": v, "state": state, "phase": f"{phase} deg"}
    s = setup_from_dict(d)
    settings = M.tomography_settings("hwp")
    counts = []
    for st in settings:
        out = run(
            s,
            cache,
            ("settings:hwp_a.angle", math.degrees(st.hwp_a), "deg"),
            ("settings:qwp_a.angle", math.degrees(st.qwp_a), "deg"),
            ("settings:hwp_b.angle", math.degrees(st.hwp_b), "deg"),
            ("settings:qwp_b.angle", math.degrees(st.qwp_b), "deg"),
        )
        counts.append(out.rates.analyses["tt"]["true_hz"] * 10)
    rho = M.mle_density_matrix(np.array(counts), settings)
    ket = np.array([1, 0, 0, np.exp(1j * math.radians(phase))]) / math.sqrt(2)
    target = v * np.outer(ket, ket.conj()) + (1 - v) * np.eye(4) / 4
    assert M.fidelity(rho, target) > 0.999
    assert M.concurrence(rho) == pytest.approx((3 * v - 1) / 2, abs=2e-3)


def test_malus_and_wave_plates(cache):
    s = load("malus_waveplates")
    p_v = 1 / 1001
    for theta in (0.0, 11.25, 22.5, 33.75, 45.0):
        out = run(
            s, cache, ("settings:hwp.angle", theta, "deg"), ("settings:qwp.angle", 2 * theta, "deg")
        )
        c2 = math.cos(math.radians(2 * theta)) ** 2
        s2 = 1 - c2
        expected = 5e-3 * 0.9 * ((1 - p_v) * (c2 + s2 / 1000) + p_v * (s2 + c2 / 1000))
        assert out.classical.readouts["pd"]["incident_power_W"] == pytest.approx(expected, rel=1e-6)
        assert out.classical.probes["pol_state"]["S1"] == pytest.approx(
            math.cos(math.radians(4 * theta)) * (1 - 2 * p_v), abs=1e-9
        )
    out = run(s, cache, ("settings:qwp.angle", 45, "deg"))
    stokes = out.classical.probes["pol_state"]
    assert stokes["S3"] == pytest.approx(-(1 - 2 * p_v), abs=1e-9)
    assert out.classical.readouts["pd"]["incident_power_W"] == pytest.approx(
        5e-3 * 0.9 * (0.5 + 0.5 / 1000), rel=1e-6
    )


def mzi_visibility(s, cache, dl_mm):
    lam = 780e-9
    p = [
        run(s, cache, ("link:a2.length", 100 + dl_mm + k * lam / 4 * 1e3, "mm")).classical.readouts[
            "pd1"
        ]["incident_power_W"]
        for k in range(4)
    ]
    return M.visibility_from_phases(*p)


def test_mzi_lorentzian_coherence(cache):
    s = load("mzi_coherence")
    for dl in (0.0, 1.0, 3.0):
        expected = math.exp(-math.pi * 100e9 * dl * 1e-3 / C)
        assert mzi_visibility(s, cache, dl) == pytest.approx(expected, rel=0.01)


def test_mzi_pulsed_gaussian_coherence(cache):
    T = 100e-15
    s = with_values(
        load("mzi_coherence"),
        [("overrides:laser.repetition_rate", 80e6, "Hz"), ("overrides:laser.pulse_width", T, "s")],
    )
    for dl in (0.01, 0.03):
        tau = dl * 1e-3 / C
        assert mzi_visibility(s, cache, dl) == pytest.approx(
            math.exp(-math.log(2) * (tau / T) ** 2), abs=0.03
        )
    assert mzi_visibility(s, cache, 1.0) < 5e-3


def coupling(f, d=0.0, dz=0.0, lam=780e-9, w0=0.5e-3, wf=2.5e-6, z0=0.1):
    q = complex(z0, math.pi * w0**2 / lam)
    q = q / (1 - q / f) + f + dz
    inv = 1 / q
    w1 = math.sqrt(-lam / (math.pi * inv.imag))
    eta = 4 / ((w1 / wf + wf / w1) ** 2 + (math.pi * w1 * wf / lam) ** 2 * inv.real**2)
    return eta * math.exp(-2 * d**2 / (w1**2 + wf**2))


def test_fiber_mode_matching(cache):
    s = load("fiber_mode_matching")

    def eff(*a):
        return run(s, cache, *a).classical.links["f1"].info["coupling_efficiency"]

    for f in (2.0, 5.0, 11.0, 15.0):
        assert eff(("overrides:launch.focal_length", f, "mm")) == pytest.approx(
            coupling(f * 1e-3), rel=1e-6
        )
    assert coupling(5e-3) > 0.99
    for d in (0.5, 2.0):
        assert eff(("settings:launch.lateral_offset", d, "um")) == pytest.approx(
            coupling(5e-3, d=d * 1e-6), rel=1e-6
        )
    for dz in (20.0, 50.0):
        assert eff(("settings:launch.defocus", dz, "um")) == pytest.approx(
            coupling(5e-3, dz=dz * 1e-6), rel=1e-6
        )


def test_spdc_car_scaling_with_pump(cache):
    s = with_values(
        load("spdc_car_vs_pump"),
        [("overrides:spad_s.dead_time", 0, "ns"), ("overrides:spad_i.dead_time", 0, "ns")],
    )
    rows = []
    for p in (0.1, 1.0, 10.0):
        out = run(s, cache, ("settings:pump.power", p, "mW"))
        a = out.rates.analyses["pairs"]
        pair_singles = out.rates.channels["tagger.ch1"]["pair_singles_hz"]
        rows.append((p, pair_singles, a["true_hz"], a["accidental_hz"], a["car"]))
        assert "detector_saturation" not in codes(out)
    for (p0, s0, c0, acc0, car0), (p1, s1, c1, acc1, car1) in zip(rows, rows[1:], strict=False):
        k = p1 / p0
        assert s1 / s0 == pytest.approx(k, rel=0.04)
        assert c1 / c0 == pytest.approx(k, rel=0.04)
        assert acc1 / acc0 == pytest.approx(k**2, rel=0.12)
        assert car0 / car1 == pytest.approx(k, rel=0.12)
    out = run(load("spdc_car_vs_pump"), cache, ("settings:pump.power", 1000, "mW"))
    assert "detector_saturation" in codes(out)
    g = prepare_gaussian(s, LIBRARY, cache=cache)
    low = g.evaluate(1.0, None, 12)
    mu = low.sources["crystal"]["pairs_per_window"]
    assert low.analyses["pairs"]["car"] * mu == pytest.approx(1.0, rel=0.06)
    high = g.evaluate(100.0, None, 12)
    assert high.analyses["pairs"]["car"] < 0.05


def test_quantum_eraser(cache):
    s = load("quantum_eraser_hom")

    def vis(*a):
        on = hom_rate(s, cache, DIP_MM, *a)["true_hz"]
        off = hom_rate(s, cache, 105, *a)["true_hz"]
        return 1 - on / off

    assert abs(vis(("settings:pol_1.angle", 0, "deg"), ("settings:pol_2.angle", 90, "deg"))) < 0.01
    erased_same = vis()
    erased_cross = vis(("settings:pol_2.angle", -45, "deg"))
    assert erased_cross > 0.99
    assert erased_same < -0.99
    assert vis(("settings:hwp_idler.angle", 45, "deg")) > 0.99


def test_fock_noon_and_single_photon_fringes(cache):
    s = load("fock_noon_mzi")
    for phi in (0, 30, 45, 60, 90):
        se = build_experiment_from_setup(
            with_values(s, [("settings:phase.phase", phi, "deg")]), LIBRARY, cache=cache
        )
        pn = run_setup_experiment(se).photon_numbers
        assert pn.get((1, 1), 0.0) == pytest.approx(math.cos(math.radians(phi)) ** 2, abs=1e-9)
    d = setup_to_dict(s)
    d["instances"] = [i for i in d["instances"] if i["id"] != "photon_b"]
    d["links"] = [lk for lk in d["links"] if lk["id"] != "s_b"]
    single = setup_from_dict(d)
    for phi in (0, 60, 90, 180):
        se = build_experiment_from_setup(
            with_values(single, [("settings:phase.phase", phi, "deg")]), LIBRARY, cache=cache
        )
        pn = run_setup_experiment(se).photon_numbers
        assert pn.get((0, 1), 0.0) == pytest.approx(math.cos(math.radians(phi) / 2) ** 2, abs=1e-9)


def test_fock_binomial_thinning_through_pbs(cache):
    se = build_experiment_from_setup(
        load("fock_loss_pbs"), LIBRARY, cache=cache, detectors_mode="pnr"
    )
    pn = run_setup_experiment(se).photon_numbers
    t = 10**-0.3
    for a in range(3):
        for b in range(3 - a):
            k = a + b
            expected = math.factorial(2) / (
                math.factorial(a) * math.factorial(b) * math.factorial(2 - k)
            )
            expected *= (t / 2) ** k * (1 - t) ** (2 - k)
            assert pn.get((a, b), 0.0) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("dead_s,dead_i", [(0, 0), (50, 50), (500, 500), (50, 500)])
def test_monte_carlo_matches_rates_with_dead_time(cache, dead_s, dead_i):
    s = with_values(
        load("spdc_car_vs_pump"),
        [
            ("overrides:spad_s.dead_time", dead_s, "ns"),
            ("overrides:spad_i.dead_time", dead_i, "ns"),
        ],
    )
    rate = run(s, cache).rates.analyses["pairs"]["total_hz"]
    tags = simulate_timetags(s, LIBRARY, 0.3, seed=7, cache=cache)
    specs = [a if isinstance(a, dict) else a.model_dump() for a in s.analyses]
    mc = analyse_tags(tags.channels, tags.duration, specs, tags.clock, tags.clock_ids)["pairs"]
    sigma = math.sqrt(mc["total_hz"] / tags.duration)
    assert abs(mc["total_hz"] - rate) < 4 * sigma


def test_pair_dead_time_survival_limits():
    def s(r, t):
        return 1 / (1 + r * t)

    for ra, rb in ((5e5, 5e5), (5e5, 8e5), (8e5, 5e5), (1e3, 1e8)):
        for t in (50e-9, 1e-6):
            assert _joint_survival(ra, rb, 0.0, t, t) == pytest.approx(
                s(ra, t) * s(rb, t), rel=1e-12
            )
            assert _joint_survival(ra, rb, 1e-3 * min(ra, rb), t, t) > s(ra, t) * s(rb, t)
    assert _joint_survival(5e5, 5e5, 5e5, 1e-6, 1e-6) == pytest.approx(s(5e5, 1e-6), rel=1e-12)
    small = _joint_survival(5e5, 7e5, 2e5, 1e-9, 1e-9)
    assert small / (s(5e5, 1e-9) * s(7e5, 1e-9)) == pytest.approx(1 + 2e5 * 1e-9, rel=1e-6)


def test_gaussian_fock_as_poisson_runs():
    r = simulate_gaussian(load("fock_loss_pbs"), LIBRARY, fock_as_poisson=True)
    assert r.probability("tagger.ch1") > 0


def test_long_window_accidentals_count_every_pair_as_the_tag_analysis_does(cache):
    d = setup_to_dict(load("spdc_car_vs_pump"))
    d["analyses"][0]["window"] = "1 us"
    for inst in d["instances"]:
        if inst["id"] == "pbs":
            inst["part"] = "polarization/pbs_ideal"
        if inst["id"].startswith("spad"):
            inst.setdefault("overrides", {})["dead_time"] = "0 ns"
    s = setup_from_dict(d)
    a = run(s, cache).rates.analyses["pairs"]
    assert a["accidental_hz"] == pytest.approx(
        a["singles_a_hz"] * a["singles_b_hz"] * 1e-6, rel=1e-9
    )
    tags = simulate_timetags(s, LIBRARY, 0.2, seed=4, cache=cache)
    specs = [x if isinstance(x, dict) else x.model_dump() for x in s.analyses]
    mc = analyse_tags(tags.channels, tags.duration, specs, tags.clock, tags.clock_ids)["pairs"]
    assert mc["total_hz"] == pytest.approx(a["total_hz"], rel=0.01)
    poisson = a["singles_a_hz"] * (1 - math.exp(-a["singles_b_hz"] * 1e-6)) + a["true_hz"]
    assert mc["total_hz"] > 1.1 * poisson
