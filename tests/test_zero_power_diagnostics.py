from pathlib import Path

import pytest

import sequoia.components.builtin  # noqa: F401
from sequoia.engines.classical import simulate
from sequoia.library.store import Library
from sequoia.setup.io import load_setup, setup_from_dict, setup_to_dict

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = Library(ROOT / "library")


def spdc_car(power):
    d = setup_to_dict(load_setup(ROOT / "templates" / "spdc_car.yaml"))
    for inst in d["instances"]:
        if inst["id"] == "pump":
            inst["settings"] = {"power": power}
    return setup_from_dict(d)


@pytest.mark.parametrize("fraction", [1e-6, 0.0])
def test_no_fiber_multimode_warning_for_light_without_power(fraction):
    for min_power in (0.0, 1e-9):
        r = simulate(
            spdc_car("0 mW"),
            LIBRARY,
            negligible_power_fraction=fraction,
            min_power_for_warnings=min_power,
        )
        assert "fiber_multimode" not in {i.code for i in r.issues}


def test_fiber_multimode_still_fires_for_real_light():
    r = simulate(spdc_car("10 mW"), LIBRARY, negligible_power_fraction=0.0)
    subjects = {i.subject for i in r.issues if i.code == "fiber_multimode"}
    assert subjects == {"link 'f_signal'", "link 'f_idler'"}
    assert "fiber_multimode" not in {i.code for i in simulate(spdc_car("10 mW"), LIBRARY).issues}


def test_fock_only_setups_do_not_warn_about_missing_pair_sources():
    from sequoia.engines.outcome import compute_outcome
    from sequoia.library.store import Library
    from sequoia.setup.io import load_setup

    root = Path(__file__).resolve().parents[1]
    outcome = compute_outcome(
        load_setup(root / "templates" / "fock_hom.yaml"), Library(root / "library"), None, None
    )
    codes = {i.code for i in outcome.issues}
    assert "no_pair_source" not in codes
    assert "fock_source_mean_flux" in codes
