# Literature experiments: physics stress test

Thirteen setups in `setups/literature/` reproduce common quantum-optics lab experiments. Each one is
checked against the analytic or literature result in `tests/test_literature_experiments.py` (18
tests pass, and 3 strict `xfail` tests record bugs; about 100 s on the 8 GB M1). Every file also
runs through `sequoia run FILE` without errors. Branch `fiber-collimator`, 2026-12-31.

## Summary

| # | Experiment (reference) | File | Engines | Key number: simulated vs expected | Verdict |
|---|---|---|---|---|---|
| 1 | HOM dip, type-II PPKTP (Hong, Ou, Mandel, PRL 59, 2044 (1987)) | `hom_dip.yaml` | rates, sweep | V = 0.9964 (expected ~1); triangle base 3.56 ps vs L·D = 3.58 ps (KTP Sellmeier); orthogonal polarizations: V < 1e-3 | agree, except the dip centre (bug 1) |
| 1b | HOM dip width vs bandwidth, Gaussian spectra | `hom_bandwidth.yaml` | rates | C(τ)/C∞ at 0.5 / 1 ps: 0.1697 / 0.5250 vs 0.1696 / 0.5244 (0.5 nm); width halves at 1 nm | agree (< 0.002 abs) |
| 2 | Heralded single photons, HBT (Grangier, Roger, Aspect, EPL 1, 173 (1986)) | `heralded_g2_pulsed.yaml` | rates, Gaussian | per-pulse g2 = 1.0648 (rates), 1.0646 (Gaussian), equal to 1 + 1/K with 1/K = 0.0649; heralded g2 at μ = 0.0162: 0.02594 vs μ(2−η_H)(1+1/K) = 0.0264; rises to 0.87 at gain 100, → 1 | agree |
| 3 | CHSH (CHSH 1969; Aspect 1982; Kwiat PRL 75, 4337 (1995)) | `chsh_bell.yaml`, `chsh_product_state.yaml` | `run_chsh` | S = 2.82837 / 2.74352 / 1.97986 / 1.41419 for V = 1 / 0.97 / 0.7 / 0.5 vs 2√2·V = 2.82843 / 2.74357 / 1.97990 / 1.41421; product |HH⟩: S = 1.41405 vs √2 | agree |
| 4 | Two-qubit tomography (James et al., PRA 64, 052312 (2001)) | `two_qubit_tomography.yaml` | rates + `metrics.mle_density_matrix` | Werner 0.97: F = 0.999999999999, C = 0.954999 vs 0.955; ψ−: F = 0.999999; (HH + iVV)/√2: F = 0.9999996 | agree |
| 5 | Malus's law and wave plates (Hecht, ch. 8) | `malus_waveplates.yaml` | classical | power within 1e-6 (relative) of T·[cos²2θ + sin²2θ/ER] with laser PER 1000; QWP at 45° on H: S3 = −0.998 = −DOP (R in the docs' convention); 780 nm light through the 810 nm HWP gives S3 = +0.046, as the 1/λ retardance predicts | agree |
| 6 | MZ fringe vs coherence (Mandel & Wolf, ch. 4) | `mzi_coherence.yaml` | classical | Lorentzian 100 GHz: V = 0.35059 / 0.043105 / 2.811e-5 at 1 / 3 / 10 mm vs exp(−πΔντ) = 0.35067 / 0.043120 / 2.811e-5. 100 fs Gaussian pulse: 0.919 / 0.480 / 0.132 vs 0.926 / 0.500 / 0.145 at 10 / 30 / 50 µm | agree (pulsed within 0.02; residual floor, note A) |
| 7 | Fiber coupling, mode overlap (Kogelnik 1965; Joyce & DeLoach 1984) | `fiber_mode_matching.yaml` | classical | η vs f, lateral offset and defocus equal the analytic ABCD + overlap result to 1e-12 (η = 0.9977 at f = 5 mm, 0.5727 at 11 mm; offset 1 µm: 0.8492) | agree |
| 8 | SPDC brightness / CAR vs pump (Kwiat 1995; Fedrizzi, Opt. Express 15, 15377 (2007)) | `spdc_car_vs_pump.yaml` | rates, Gaussian | pump 0.1 / 1 / 10 mW: CAR 71009 / 7536 / 758 (∝ 1/P); singles and true coincidences linear, accidentals quadratic (dead time 0); Gaussian CAR·μ = 0.97 at μ = 0.051 per window, CAR = 0.021 at μ = 5 | agree |
| 9 | Polarization quantum eraser in HOM (Walborn et al., PRA 65, 033818 (2002); Kwiat, Steinberg, Chiao, PRA 45, 7729 (1992)) | `quantum_eraser_hom.yaml` | rates | H/V-marked: V = 2e-5; 45/−45 analysers: V = +0.9963 (dip restored); 45/45: V = −0.9962 (peak) | agree, using the documented per-beam reflection frame (note B) |
| 10 | N00N fringe in a balanced MZI (Rarity et al., PRL 65, 1348 (1990)) | `fock_noon_mzi.yaml` | Fock backend | P(1,1) = cos²φ to 1e-15 (0.75 / 0.5 / 0.25 at 30 / 45 / 60°); one photon: P(0,1) = cos²(φ/2) | agree |
| 10b | Fock loss = binomial thinning, PBS split (Loudon, ch. 5) | `fock_loss_pbs.yaml` | Fock backend | photon-number distribution equals the multinomial (T = 10^−0.3) to 1e-15 | agree |
| — | Monte Carlo vs rate engine | `spdc_car_vs_pump.yaml` | MC | dead time 0: MC/rates = 0.997 ± 0.004; 50 ns: 1.010; 500 ns: 1.119 | agree only at low dead-time load (bug 3) |

## Bugs and questionable results (most important first)

### 1. The HOM dip centre and the signal–idler delay of `SPDCCrystal` have the wrong sign and are 25% too large

Reproduction (the shipped templates, nothing changed):

```
venv/bin/python - <<'EOF'
from pathlib import Path
from sequoia.library.store import Library
from sequoia.setup.io import load_setup
from sequoia.engines.outcome import compute_outcome
o = compute_outcome(load_setup("templates/spdc_car.yaml"), Library(Path("library")), None, None)
print(o.rates.analyses["pairs"]["peak_s"])
EOF
# -2.2467e-12  (peak_s = t_ch1 - t_ch2 = t_signal - t_idler, checked with a +1 ns cable on ch1)
```

- **Observed:** the H (extraordinary, z) signal arrives 2.25 ps *before* the V (ordinary, y) idler.
  So the HOM dip in `templates/hom.yaml` and `hom_dip.yaml` sits at +0.66 mm of *extra* signal path.
- **Expected:** in KTP the z-polarized photon is the slow one (group index 1.911 against 1.804 at
  810 nm, from spdcalc's own Sellmeier at 27.4 °C). Its delay is uniform over [0, L·D], so it
  arrives L·D/2 = 1.79 ps *after* the idler, and the dip needs about 0.54 mm *less* signal path.
- **Diagnosis:** the delay is the phase slope of spdcalc's JSA. Along ω_s + ω_i = ω_p it is
  dφ/dΩ = −2.247 ps (10 mm) and −4.494 ps (20 mm).
  - The magnitude exceeds L·D/2 by 0.457 ps. That equals the gap between spdcalc's automatic
    collection-waist positions (signal −2847 µm, idler −2711 µm, i.e. −L/2n with different n)
    divided by c (136 µm / c = 0.454 ps). The JSA phase seems to refer each photon to its own
    waist plane, and that phase becomes a real arrival-time difference in SEQUOIA.
  - The sign suggests spdcalc uses the opposite time convention to SEQUOIA's exp[i(kz − ωt)].
  - spdcalc's own `hom_rate_series` also puts the dip at +2.25 ps, so SEQUOIA matches spdcalc and
    the template text, but not the propagation physics.
- **What is right:** the dip width is correct (triangle base 3.56 ps against L·D = 3.58 ps).
- **Impact:** someone looking for the dip in the lab from the predicted delay moves the stage
  the wrong way by about 4 ps, more than the full dip width. Cross-crystal delay compensation in
  Sagnac or two-crystal sources would be affected the same way.
- `test_hom_dip_centre_is_half_the_walkoff` is a strict xfail.
- **Fix to consider:** remove the linear phase from the JSA (fit and subtract it, or set the
  waist position to 0) and add the physical delay of each photon from its birth point to the
  exit face: n_g(z)·(L − z)/c averaged over z, which gives L·D/2. Then check the time sign
  against SEQUOIA's own fiber group-delay convention.

### 2. Gaussian engine crashes with `fock_as_poisson=True`

The error message tells users to pass this option.

```
venv/bin/python -c "
from pathlib import Path; from sequoia.library.store import Library; from sequoia.setup.io import load_setup
from sequoia.engines.gaussian import simulate_gaussian
simulate_gaussian(load_setup('templates/fock_hom.yaml'), Library(Path('library')), fock_as_poisson=True)"
```

- **Observed:** `ValueError: shapes (22,) and (2,) not aligned` at `engines/gaussian.py:421`
  (`GaussianModel.no_click`: `np.dot(lam, self.background(gain_scale))`). With
  `setups/literature/fock_loss_pbs.yaml` the shapes are (9,) and (2,).
- **Expected:** Poisson-approximated clicks. Without the flag, `UnsupportedSourceError` says to
  "pass fock_as_poisson=True to accept the approximation explicitly".
- The Monte Carlo engine accepts the same flag and runs.
- The test is a strict xfail: `test_gaussian_fock_as_poisson_runs`.

### 3. The rate engine underestimates coincidences under dead time by more than the README says

The README says about 0.5% at 50 ns and 600 kHz.

- Setup: `spdc_car_vs_pump.yaml` with the dead time of both SPADs overridden (singles about 570 kHz).
- Monte Carlo (`simulate_timetags`, 0.3 s, two seeds) against the rate engine, `total_hz`:

| Dead time | MC / rates |
|---|---|
| 0 ns | 0.997 |
| 50 ns (shipped part) | 1.010 |
| 500 ns | 1.119 |

- The CLI `sequoia run setups/literature/spdc_car_vs_pump.yaml --engine mc --duration 0.2 --seed 1`
  flags the shipped 50 ns case at z = 3.3 (`!`).
- **Cause:** a pair kills both detectors together, so their dead times are correlated. The rate
  engine multiplies independent survival factors.
- The 500 ns case does raise `detector_saturation`, but CAR and coincidences are still 11% low.
  Either fix the dead-time model or correct the README number.

### 4. Accidentals are not bounded for long windows

- Setup: `spdc_car_vs_pump.yaml` (or `templates/spdc_car.yaml`) with the analysis `window: 1 s`.
- **Observed:** `accidental_hz = 3.3e11` while the singles are 5.7e5 Hz, so the coincidences
  exceed the singles. CAR = 7.7e-7. The only warning is `window_exceeds_period`.
- With `window: 1 us` (a realistic gate) the linear `S_a S_b W` gives 0.58·S_a, against the
  Poisson value `S_a (1 − e^(−S_b W)) = 0.44·S_a`: 30% too high.
- **Expected:** accidentals stay below the singles; use the Poisson form or warn when S·W > 0.1.
- The test is a strict xfail: `test_accidentals_never_exceed_singles`.

### 5. `sequoia fock FILE` rejects drawn setups with a cryptic message

- `venv/bin/sequoia fock templates/fock_hom.yaml` gives `error: invalid experiment document: 'circuit'`.
- The README section "Photon-number circuits" calls `templates/fock_hom.yaml` "a ready example"
  just after describing `sequoia fock FILE`. The command only reads circuit documents.
- **Expected:** run `build_experiment_from_setup` for setup files, or say "this is a setup file;
  use the Photon counts tab or a circuit document".

### 6. Misleading warning at zero pump power

- Setup: `templates/spdc_car.yaml` with `settings:pump.power = 0 mW`.
- It reports `fiber_multimode` for 405 nm light in `f_signal` and `f_idler`. The pump power is 0,
  so there is no light to warn about. At 10 mW the warning is correctly suppressed.
- The relative threshold `negligible_power_fraction` × total source power is 0 when the power is 0.

### 7. Minor observations (no fix needed or design choices)

- **Note A, pulsed coherence floor.** The 11-sample Gaussian spectrum gives a fringe visibility
  floor of about 3e-3 at path differences of 100× the coherence length (0.0031 at 0.3 mm, 0.0025
  at 5 mm, 100 fs pulse), and visibility 4–10% low around V ≈ 0.5. This comes from the sinc
  coherence of each rect bin. Harmless, but a user reading "V = 0.3%" might think it real.
- **Note B, quantum eraser sign.** With H/V photons and 45/45 analysers the app gives a
  coincidence *peak*, and 45/−45 gives the dip. Textbooks say the reverse. This follows from the
  per-beam reflection frame documented in `docs/conventions.md` and is self-consistent.
- **Pulsed lattice coarser than the detector timing.** A pulsed SPDC pump (1 ps, 80 MHz) forces
  the lattice period down to 0.135 ns, shorter than the 1 ns window and the 350 ps jitter
  (`pair_delay_window` and `window_exceeds_period` warn). Histograms and windows inside a pulse
  are therefore not resolved. Per-pulse statistics are fine.
- **No warning for multi-pair regimes in the rate engine.** At 10 W pump (about 1.3 pairs per
  1 ns window) the first-order rate engine reports CAR = 0.76 with only `detector_saturation`.
  It does not say that its first-order multi-pair model has left its validity range. The
  Gaussian engine handles this regime correctly.
- **SMF data at other wavelengths.** An SMF used far from its design wavelength (smf_405 at
  780 nm) keeps its 405 nm MFD for the overlap (documented: "fiber data at the design
  wavelength"), with no warning. smf_1550 at 780 nm does warn `fiber_multimode`.
- **Data, not bugs.**
  - The zero-order 780 nm plates carry a λ/300 retardance error and 0.995 transmission. The
    Malus file overrides both to test the ideal law.
  - `fiber/coupler_*` parts have wavefront_error 0.05 and transmission 0.98. Those were
    overridden for the mode-matching test.

## Edge combinations tried

| Case | Result |
|---|---|
| Nondegenerate crystal (signal 780 nm, idler 842 nm) behind an 810/10 nm band-pass | pairs suppressed (coincidences 1e-3 Hz). Only `pump_leakage` is reported. Pair singles of 2.7 kHz (filter edge) keep it above the `no_phase_matched_pairs` threshold, so this is consistent with the definition. |
| Crystal at 150 °C | `phase_matching_detuned`; the pairs still pass the 10 nm filter (807 / 813 nm). Sensible. |
| Coupler lateral offset 10 µm | coupling 2e-6, `low_coupling` warnings for the beam and both photons. Correct. |
| Zero-length free-space link or fiber | runs, no change. Fine. |
| Negative link length | validation error "length must not be negative". Fine. |
| Detector dead time 1 ms | singles 998 Hz, `detector_saturation` with a clear message. Fine. |
| Detector efficiency 0 | zero counts and no warning. Acceptable. |
| Pump 0 W | `no_pump`, `no_pair_source`, and the spurious `fiber_multimode` (bug 6). |
| Coincidence window 0 ps / 1 s | 0: error `bad_analysis` (good); 1 s: unbounded accidentals (bug 4). |
| 100 km fiber | coincidences 2.6e-30 Hz, no crash. |
| HOM with 3 m / 10 m extra delay | V = 0, `delay_aliasing` and aperture or coupling warnings. Correct. |
| Free-space link into a fiber port (and the reverse) | `kind_mismatch` errors with a clear hint. |
| Fock sources in the rate engine | `fock_source_mean_flux` warning (mean flux only), `detector_saturation`. Clear. |
| Fock sources in Gaussian / MC engines | refused with a clear message; Gaussian crashes with the suggested flag (bug 2). |
| Fock |2⟩ into ND + HWP + PBS (pnr and setup detectors) | exact multinomial. Correct. |
| Pulsed EntangledPairSource (80 MHz, pump bandwidth 0.1 nm) | rates and Gaussian agree (tt 28618 vs 28641 Hz). A pump bandwidth of 0.5 nm at 405 nm is refused ("pump_bandwidth cannot exceed twice the photon bandwidth"), which is correct in frequency. |
| Gaussian engine at gain 100–1000 (CW) | CAR → 0, heralded g2 → 1, no crash. |

## What the app cannot express (or only partly)

- **Franson / time-bin interference and cavities:** feed-forward networks only, so there are no
  unbalanced interferometer loops with post-selection on the central peak. Cavity-enhanced SPDC and
  ring resonators cannot be built.
- **Multi-pair HOM with photons from two independent sources** (Rarity 1997, Kaltenbaek 2006) is
  possible only with the Fock backend's FockSources or pulsed crystals on one lattice. Two
  independent CW sources on different lattices are added incoherently.
- **Grangier's 1986 cascade source:** no atomic-cascade source. The pulsed SPDC herald is the
  modern equivalent used here.
- **PNR heralding with real (non-ideal) PNR detectors in the rate engine:** threshold detectors
  only; use the Gaussian engine (`pnr=`) or the Fock backend.
- **Chromatic focal shift and GDD in fibers:** dispersion broadening of the HOM dip after long fibers
  cannot be studied.
- **`sequoia fock` on a drawn setup:** only through the GUI tab or Python (bug 5).
- **The HOM dip location relative to the geometric path** cannot be trusted until bug 1 is fixed.
  Shapes, widths and visibilities can be.
