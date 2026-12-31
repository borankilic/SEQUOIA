import math
from pathlib import Path

import numpy as np
import pytest

import sequoia.components.builtin  # noqa: F401
from sequoia.engines.gaussian import UnsupportedSourceError, prepare_gaussian, simulate_gaussian
from sequoia.engines.rates import simulate_rates
from sequoia.library.store import Library
from sequoia.setup.io import load_setup

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = Library(ROOT / "library")


def test_fock_source_as_poisson_matches_rate_engine_flux():
    setup = load_setup(ROOT / "templates" / "fock_hom.yaml")
    with pytest.raises(UnsupportedSourceError, match="fock_as_poisson=True"):
        simulate_gaussian(setup, LIBRARY)
    g = simulate_gaussian(setup, LIBRARY, fock_as_poisson=True)
    r = simulate_rates(setup, LIBRARY)
    assert g.channels == ["tagger.ch1", "tagger.ch2"]
    assert "fock_as_poisson" in {i.code for i in g.issues}
    for ch in g.channels:
        assert g.mean_photons[ch] / g.window == pytest.approx(
            r.channels[ch]["incident_hz"], rel=1e-9
        )
        assert g.probability(ch) == pytest.approx(1 - math.exp(-g.mean_photons[ch]))


def test_fock_poisson_background_is_independent_poisson_at_low_rate():
    setup = load_setup(ROOT / "templates" / "fock_hom.yaml")
    prepared = prepare_gaussian(setup, LIBRARY, fock_as_poisson=True)
    model = prepared.model
    assert prepared.channels == model.channels == ["tagger.ch1", "tagger.ch2"]
    background = model.background()
    assert background.shape == (2,)
    for lam in ([1e-9, 0.0], [0.0, 1e-9], [1e-9, 1e-9]):
        lam = np.array(lam)
        assert model.no_click(lam).real == pytest.approx(math.exp(-float(lam @ background)))
