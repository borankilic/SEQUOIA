# Literature experiments: physics stress test

Thirteen setups in `setups/literature/` reproduce common quantum-optics lab experiments. Each one is
checked against the analytic or literature result in `tests/test_literature_experiments.py` (26
tests, all passing after the fixes below; the three former strict xfails are now ordinary tests). Every file also
runs through `sequoia run FILE` without errors. Branch `fiber-collimator`, 2026-12-31.

## Summary

| # | Experiment (reference) | File | Engines | Key number: simulated vs expected | Verdict |
|---|---|---|---|---|---|
| 1 | HOM dip, type-II PPKTP (Hong, Ou, Mandel, PRL 59, 2044 (1987)) | `hom_dip.yaml` | rates, sweep | V = 0.996 (expected ~1); triangle base 3.56 ps vs L·D = 3.58 ps (KTP Sellmeier); dip centre +1.79 ps of signal delay vs L·D/2 = 1.792 ps; orthogonal polarizations: V < 1e-3 | agree (centre fixed, bug 1) |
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
| — | Monte Carlo vs rate engine | `spdc_car_vs_pump.yaml` | MC | MC/rates (coincidences) at dead time 0 / 50 / 500 / 50+500 ns: 0.997 / 0.996 / 1.002 / 0.999 (was 1.010, 1.119, 1.013 before the fix) | agree (bug 3 fixed) |

## Bugs and questionable results (most important first)

### 1. HOM dip centre: sign right, magnitude 0.45 ps too large (fixed)

The report claimed a wrong sign and 25% excess. Only the excess was real.

- **Which photon is slow.** spdcalc's `Type2_e_eo` for KTP at θ = 90°, φ = 0 uses n_y for `e`
  and n_z for `o`: its poling period is 10.04 µm (pump y → y + z, the d24 process; the y → z + z
  alternative would need 2.5 µm), and its automatic waist positions −L/2n give n = 1.7563 = n_y
  (signal) and 1.8445 = n_z (idler). With `extraordinary_axis: H` the H signal is the y photon and
  the V idler is the z photon. Group indices at 810 nm, 27.4 °C: n_g,y = 1.8037, n_g,z = 1.9111,
  so the V photon lags by L·D/2 = 1.792 ps (10 mm) on average, as in the type-II PPKTP sources of
  Kim, Fiorentino and Wong and Fedrizzi et al., which compensate the delay of the V photon.
  The report assumed H = z; the sign of SEQUOIA's peak (signal first) was already right.
- **The excess.** spdcalc multiplies each photon's amplitude by exp(i ω z_w / c), z_w its
  collection-waist position (fitted over the 2-D JSA: −3.338 ps/mm against 1/c = 3.336 ps/mm on the
  difference axis, −1.671 against −1.668 ps/mm on the sum axis). The automatic waist positions
  differ by 136 µm (−2847 vs −2711 µm), adding 0.454 ps.
- **Fix** (`components/nonlinear.py`): multiply the JSA by exp(−i(ω_s z_s + ω_i z_i)/c), with the
  positions of the same spdcalc object. The amplitude is then referred to the exit face with the
  pump timed at the entry face. Its phase slopes are −1.7928 ps (difference; expected −1.7924) and
  66.428 ps (mean photon time; expected L/2·(n_g,p + n̄_g,810)/c = 66.428 ps). At 20 mm:
  −3.5856 vs −3.5849 ps.
- **After the fix:** `templates/spdc_car.yaml` peak_s = −1.79 ps (was −2.247), −3.585 ps at 20 mm
  (was −4.493). Monte Carlo with zero jitter: mean t_signal − t_idler = −1.796 ± 0.003 ps. HOM dip
  centre from the triangle edges at +1.79 ps (0.537 mm) of extra signal path, within 0.05 ps of
  L·D/2. The HOM templates, `setups/hom.yaml` and the literature files now start at
  delay_arm = 100.54 mm.
- Tests: `test_y_polarized_signal_leads_the_z_polarized_idler_by_half_the_walkoff` (10 and 20 mm)
  and `test_hom_dip_triangle_centre_and_distinguishability` replace the strict xfail.

### 2. Gaussian engine crashes with `fock_as_poisson=True` (fixed)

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
- Fixed: a variable `names` was overwritten in `prepare_gaussian`. `test_gaussian_fock_as_poisson_runs`
  passes (xfail removed).

### 3. The rate engine underestimated coincidences under dead time (fixed)

- **Cause** (confirmed): a pair blanks both detectors at once, so their dead times are correlated;
  the engine multiplied the independent survivals 1/(1 + Rτ).
- **Derivation.** With Poisson arrivals (joint rate C, rates R_a, R_b) every moment both detectors
  are live is a regeneration point. For equal dead times the renewal equations for the time to the
  next both-live moment reduce to a linear two-point problem with a closed solution:
  P(both live) = s_a s_b / (1 − C F), F = (e^{(R_a−R_b)τ} − 1)/(R_a e^{(R_a−R_b)τ} − R_b)
  (τ/(1 + Rτ) for equal rates). It gives s_a s_b for C = 0 and s for C = R_a = R_b. A direct
  event simulation agrees: 0.1853 ± 0.0003 vs 0.1852 (R = 1 MHz, C = 0.6 MHz, τ = 2 µs) and
  0.4622 ± 0.0008 vs 0.4615 (unequal rates). Unequal dead times use the shorter one in F (exact to
  first order; 1% high at Rτ ≈ 1).
- **Fix** (`engines/rates.py`, `_joint_survival`): true coincidences, the pair rate, histograms and
  the distinguishable HOM rate use it.
- **After the fix**, MC/rates for total coincidences (0.6 s, two seeds): 50 ns 0.9963 (z = −1.5,
  was 1.0096, z = 3.7), 500 ns 1.0016 (z = 0.5, was 1.119, z = 35), 50/500 ns 0.9992 (z = −0.3, was
  1.0126, z = 4.3). Test: `test_monte_carlo_matches_rates_with_dead_time` (four cases).
- README updated.
- Unrelated, already documented in the README: with the leaky `pbs_cube_810` (R_p = 0.02) the
  engine's idler singles are 0.6% above the Monte Carlo clicks (pairs with both photons on one
  detector).

### 4. Accidentals for long windows: not a bug for this counting convention

- The tag analysis (`count_in_window`) counts every (a, b) pair inside the window, like
  histogram-based taggers. Its expectation is S_a S_b W, unbounded. With an ideal PBS and no dead
  time, at W = 1 µs: rates total 638.7 kHz, Monte Carlo 639.9 kHz; the Poisson form
  S_a(1 − e^(−S_b W)) + true would give 550 kHz. At 100 ns: 317.2 vs 317.1 kHz.
- S_a(1 − e^(−S_b W)) applies only to counters that register at most one coincidence per start
  event. Switching to it would put the engine 14% below its own Monte Carlo, so the linear form
  stays. docs/conventions.md now states the convention.
- At W = 1 s the count is literally 3e11 pairs/s; `window_exceeds_period` already flags it.
- **Real but separate:** for windows comparable to the dead time the engine overestimates the
  total, because the dead time empties ±τ around each true coincidence: 294.4 kHz vs Monte Carlo
  277.1 kHz (6%) at W = 100 ns, τ = 50 ns; 594.7 vs 570.1 kHz at 1 µs. Not fixed. It matters
  only for windows of tens of ns and more.
- The strict xfail is replaced by
  `test_long_window_accidentals_count_every_pair_as_the_tag_analysis_does`.

### 5. `sequoia fock FILE` rejected drawn setups with a cryptic message (fixed)

- `venv/bin/sequoia fock templates/fock_hom.yaml` gives `error: invalid experiment document: 'circuit'`.
- The README section "Photon-number circuits" calls `templates/fock_hom.yaml` "a ready example"
  just after describing `sequoia fock FILE`. The command only reads circuit documents.
- Fixed: `sequoia fock FILE` now runs drawn setup files the way the Photon counts tab does
  (README updated).
- **Expected:** run `build_experiment_from_setup` for setup files, or say "this is a setup file;
  use the Photon counts tab or a circuit document".

### 6. Misleading warning at zero pump power (fixed)

- Setup: `templates/spdc_car.yaml` with `settings:pump.power = 0 mW`.
- It reports `fiber_multimode` for 405 nm light in `f_signal` and `f_idler`. The pump power is 0,
  so there is no light to warn about. At 10 mW the warning is correctly suppressed.
- The relative threshold `negligible_power_fraction` × total source power is 0 when the power is 0.
- Fixed: the warning is no longer raised at zero pump power.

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
| Pump 0 W | `no_pump`, `no_pair_source` (the spurious `fiber_multimode` of bug 6 is fixed). |
| Coincidence window 0 ps / 1 s | 0: error `bad_analysis` (good); 1 s: 3e11 /s accidentals, every pair in the window counted, as the tag analysis does (bug 4). |
| 100 km fiber | coincidences 2.6e-30 Hz, no crash. |
| HOM with 3 m / 10 m extra delay | V = 0, `delay_aliasing` and aperture or coupling warnings. Correct. |
| Free-space link into a fiber port (and the reverse) | `kind_mismatch` errors with a clear hint. |
| Fock sources in the rate engine | `fock_source_mean_flux` warning (mean flux only), `detector_saturation`. Clear. |
| Fock sources in Gaussian / MC engines | refused with a clear message; the suggested flag now works in both (bug 2 fixed). |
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
