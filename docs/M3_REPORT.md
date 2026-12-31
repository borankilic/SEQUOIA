# M3 report: quantum sources, detectors, rate engine, integration

Status of the M3 integration: three example setups, a seed library, end-to-end tests
(`tests/test_m3_integration.py`, helper `tests/m3_helpers.py`). All numbers below are reproduced by
those tests unless marked otherwise.

## 1. What was built

| Item | Where |
|---|---|
| Seed parts (all generic placeholders, provenance `ideal-default` or `model`) | `library/sources/laser_405_cw`, `nonlinear/{ppktp_type2_10mm,entangled_810_generic}`, `filters/{lp_650_pumpblock,bp_810_10nm}`, `polarization/{hwp_810,qwp_810,pbs_ideal,pbs_cube_810}`, `freespace/lens_f200mm`, `fiber/{coupler_f11mm_810,smf_810,beamsplitter_50_50_810}`, `detectors/{spad_si_generic,snspd_generic}`, `electronics/tagger_generic_4ch` |
| Heralded HBT | `setups/hbt_heralded.yaml` |
| HOM | `setups/hom.yaml` |
| Bell/CHSH/tomography | `setups/bell_test.yaml` |
| Tests | `tests/test_m3_integration.py`, `tests/m3_helpers.py` |

Part conventions: curves are generic (LP 650 nm: OD 8 stop band, 0.95 pass band; BP 10 nm flat-top: OD 6
stop band, 0.93 peak; Si SPAD PDE 0.55 at 810 nm; SNSPD SDE 0.85 at 810 nm). The SPAD has 200 Hz dark
counts, 50 ns dead time, 350 ps jitter. The SNSPD has 100 Hz, 20 ns, 30 ps and polarization
extinction 1. The crystal's `d_eff` is the bulk d24 literature value (3.9 pm/V), not measured.
`delay_window` is 40 ns and `max_samples` 100000 in the crystal part (see 4).

Setup designs:

- `hbt_heralded`: 405 nm, 10 mW, w0 = 0.4 mm, f = 200 mm lens focusing to w = 64 um at the crystal;
  the collection lens (f = 200 mm, 197 mm from the crystal exit face) collimates the 50 um collection
  mode, so the 11 mm fiber collimators couple it with 99.1% overlap. LP + BP -> cube PBS (H = signal
  to the beam splitter, V = idler to the herald). Fiber lengths: herald 1 m, signal 2 m + 1 m.
- `hom`: same source optics, ideal PBS, HWP at 45 deg in the idler arm, link `delay_arm` is the
  adjustable delay, crystal held at 27.4 degC (degenerate; at 25 degC signal and idler spectra are
  centred 0.11 nm apart).
- `bell_test`: `EntangledPairSource` (phi+, V = 0.97 via override), per arm HWP -> QWP -> PBS ->
  both outputs to SNSPDs, so all four outcomes are recorded.

## 2. Physics model as implemented

Pair state (`SPDCCrystal`): spdcalc JSA along the phase-matching ridge for a CW pump (one sum-frequency
entry on the lattice `nu = n dnu`) or over a pump-bandwidth window (finite linewidth / pulsed).
Polarization labels come from the PM type (`Type2_e_eo`: signal H, idler V). Absolute rate: the
integral of spdcalc's joint spectral intensity (pairs/s/(rad/s)^2) for the pump waist at the crystal,
the collection waists and the incident pump power, linear in power and `d_eff^2`, **without**
spdcalc's `get_counts_correction` (see section 6; that factor made the rate 4-10x lower than the
first-principles calculation and was removed in wave 3).

Transport: signal and idler photons are launched as classical beams of the photon's wavelength set
and collection mode through the same network (`propagate_network`), giving a per-detector Jones
transfer with phase `nu*gpl/c + nu0*(opl - gpl)/c`; detector efficiency operators multiply on top.

Rates: coincidences `R * sum psi^dagger (E_A (x) E_B) psi` with the exchange term (HOM), singles
from the reduced polarization density matrices, dark counts + afterpulsing + classical leakage,
non-paralyzable dead time, correlation function by zero-padded FFT convolved with detector and
tagger jitter, accidentals `S_A S_B W`, heralded g2 from the uncorrelated-process formula.

## 3. Validation results

### 3.1 HBT (`test_hbt_*`)

Hand calculation from part data: spectral averages of LP x BP x PDE over the actual signal/idler
marginals, PBS T/R values, collimator transmission, fiber attenuation, beam splitter, and the
Gaussian-mode overlap computed with my own ABCD/overlap code (independent of `light/gaussian.py`) from
the apparent collection waist (waist position from spdcalc's `auto`).

| Quantity | Engine | Hand calculation |
|---|---|---|
| pair rate R (10 mW) | 2.5808e5 /s | 2.5839e5 /s (spdcalc `efficiencies`, ratio 0.9988) |
| herald pair singles (before dead time) | 1.2660e5 /s | 1.2660e5 /s |
| signal-arm detector pair singles | 5.837e4 /s | 5.837e4 /s |
| herald singles after dead time | 1.2601e5 /s | 1.2601e5 /s |
| all-time coincidence herald x a | 2.6982e4 /s | 2.6982e4 /s |
| window fraction (1 ns, 350 ps SPAD + 10 ps tagger jitter) | 0.98258 | 0.98258 (erf) |
| true coincidences | 2.6511e4 /s | 2.6512e4 /s |
| accidentals (`S_h S_a W`) | 7.362 /s | 7.362 /s |
| CAR | 3601 | 3601 |
| heralding efficiency, signal arm (a given herald) | 0.2104 | 0.2104 |
| heralded g2(0) (window 1 ns) | 5.6e-4 | formula, 1e-9 relative |
| classical leakage herald / signal arm | 2.84 / 26.7 /s | 2.84 / 26.7 /s |

The agreement is at the 1e-6 level because the hand calculation uses the same physical model with
independently written code; it validates the wiring (parts -> network -> detectors -> analyses),
not the model assumptions. Tolerances in the tests are 0.2-3 percent.

Coincidence peak position: -9.791 ns versus -n_g * 2 m / c = -9.793 ns (difference 2 ps, the
crystal's own signal-idler walk-off). The lattice period is 40 ns, so no aliasing; extra fiber of
1 m and 2 m is tracked linearly up to 4 m total difference (19.6 ns); 7 m triggers `delay_aliasing`.

Pump leakage: nominally 2.8 Hz, far below 1% of singles (no diagnostic). Without the LP filter
(instance removed) the engine reports `pump_leakage` at all three detectors with 2.84e8 /s (herald)
and 2.67e9 /s (signal arm) incident counts, equal to the hand value to 3% and a factor 1e8 = 1/T_LP
above nominal; the detectors saturate near 1/dead time = 2e7 /s (pair singles 8.8e3 /s at
the herald). That is the expected blinding of a Si SPAD by a few mW of 405 nm light behind a single
OD 6 band-pass.

### 3.2 HOM (`test_hom_*`)

The dip is centred at 1.79 ps extra signal-arm path, L*D/2 for the 10 mm crystal (originally
2.25 ps: spdcalc's JSA phase refers each photon to its own collection-waist plane, which added
0.45 ps; corrected 2026-12-31, see docs/LITERATURE_TESTS.md bug 1; the spdcalc references below
are shifted by the same 0.45 ps). Normalised coincidence rate versus delay:

| Comparison | Max abs difference | Dip floor (engine / reference) | FWHM (engine / reference) |
|---|---|---|---|
| CW engine vs spdcalc `jsa()` exchange integral, 25 degC | 0.020 | 0.0477 / 0.0478 | 2.052 / 2.058 ps |
| CW engine vs same, 27.4 degC (degenerate) | 0.020 | 1.1e-4 / 0.9e-4 | 2.015 / 2.017 ps |
| finite pump 0.0405 nm vs `hom_rate_series` | 0.0019 | 0.372 / 0.370 | 2.399 / 2.402 ps |
| finite pump 0.01 nm vs `hom_rate_series` | 0.0008 | 0.151 / 0.152 | 2.087 / 2.088 ps |

Normalisation: each curve divided by the mean of the points at least 4.5 ps from the dip centre.
The engine's finite-pump runs use a Gaussian pump spectrum (laser `pulse_width` override), the
spdcalc reference uses `hom_rate_series` with `optimum_range(300)`; 11 pump samples enter the engine.
Tolerances in the tests are 0.01 for the finite-pump series and 0.025 for the CW series. The CW series is
compared to the direct spdcalc `jsa()` exchange integral because `hom_rate_series` itself is not
converged for pump bandwidths below 0.01 nm (its dip floor keeps falling and the baseline ripples by
1 percent, with a result that depends on `optimum_range`), so it is no reference for the CW limit. The residual 0.02
is at the dip shoulders (+-0.25 ps from the centre), caused by the 1% spectral cutoff of the
crystal's grid; the dip floor itself agrees to 1e-4.

Physical checks: the dip visibility is 0.95 at 25 degC (signal and idler centred 0.054 nm either
side of 810 nm), 0.9999 at the degenerate 27.4 degC; rotating the idler HWP to 0 deg
(distinguishable photons) gives a flat curve to 1e-3; the dip depth decreases monotonically
0.37 -> 0.15 -> 0.05 for pump bandwidth 0.0405 nm, 0.01 nm and CW.

### 3.3 Bell test (`test_bell_*`, `test_tomography_*`)

- Absolute coincidence rate of the example (a = 0, b = 22.5 deg) equals
  `R eta_s eta_i (1 + V cos 45 deg)/4` with eta from the part data to 0.3%.
- E(a, 22.5 deg) for a = 0 ... 157.5 deg follows `V cos 2(a - b)` to 2e-3.
- CHSH (0, 45, 22.5, 67.5 deg) with the real HWP + PBS components gives S = 2.74357 versus
  `2 sqrt(2) V = 2.74357` (V = 0.97); with accidentals included S is lower by less than 0.005.
  V = 1 gives 2.8284; V = 0.5 gives 1.4142 (2e-3).
- Polarization conventions: the 16 `metrics.tomography_settings()` angle pairs, applied to the real
  `WavePlate` components, give rates proportional to `tr(P_k rho)` for rho = V|psi><psi| + (1-V) I/4 with
  psi = (|HH> + e^{i phi}|VV>)/sqrt2, phi = 0, +90, -60 deg, V = 0.92 (residual below 2e-3 of the scale).
  `mle_density_matrix` of the noiseless engine rates reproduces the state with fidelity > 0.9995
  (max element error 5e-3); the complex-conjugate state (flipped R/L) would have fidelity < 0.8 for
  the phase = 90 deg and -60 deg cases, so the test distinguishes the sign convention. With Poisson
  noise (rate scale x 1 s) the fidelity is > 0.99.

### 3.4 Lattice / delays (`test_hbt_fiber_*`, `test_hbt_with_short_lattice_*`)

With the library crystal (`delay_window` 40 ns, `dnu` = 25 MHz, 37 000 lattice points, about 1.5 s to
build) the 2 m fiber imbalance (9.79 ns) is far inside the unambiguous range of +-20 ns, and the
`delay_aliasing` diagnostic fires for none of the three examples (asserted). Added fiber length
(1 m, 2 m extra; total imbalance up to 19.6 ns) moves the reported peak linearly, window fraction
unchanged to 1e-6. With the crystal's default grid (`delay_window` 10 ns, period 10 ns) the same
2 m imbalance exceeds half a period: the engine raises `delay_aliasing`, reports the peak
unwrapped (-9.79 ns, from the nominal path delays) and the counts and CAR are unchanged to 1e-3.
7 m of fiber (34 ns > period/2 = 20 ns) is flagged the same way.

## 4. Defects found and changes made in `src/`

1. `src/sequoia/engines/rates.py`, `check_delays`: the `delay_aliasing` diagnostic only compared the
   spread of path-delay differences, so a single large offset (e.g. 2 m of fiber in one arm with a
   10 ns lattice period) passed silently and the correlation peak came out modulo the period.
   I added a second branch that warns when the largest absolute path-delay difference exceeds half
   the period. While I was integrating, the same file was extended concurrently (not by me) with
   unwrapping of the reported peak from the nominal path delays and `tests/test_rates.py` cases for
   it; my branch is still in place and the final message/behaviour there is theirs. My integration
   tests assert the combined behaviour.
2. Not a code change: the grid choice. The crystal's defaults (`delay_window` 10 ns,
   `max_samples` 20000) alias for imbalances above 5 ns; the `ppktp_type2_10mm` part therefore sets
   `delay_window: 40 ns` and `max_samples: 100000`. No change to `nonlinear.py` was needed for this.
3. Observed, not fixed: spdcalc's `hom_rate_series` is not converged for pump bandwidths below
   about 0.01 nm (it is not a valid CW-limit reference); see 3.2.

## 5. Known limitations and open points

- The pair rate depends on the collection waists in the part, not on the optics actually placed
  after the crystal; no back-propagation of the fiber mode is implemented (PLAN M3 item). The
  HBT example is built so the two agree (collimator overlap 99.1%).
- Pump leakage uses the same mode-overlap model at 405 nm as at 810 nm and the single-mode fiber's
  MFD; real leakage depends on chromatic mismatch and below-cutoff guiding. It is order-of-magnitude.
- `SPDCCrystal` cuts the JSA at 1% of its peak along the ridge: HOM dip shoulders are good to 0.02
  (absolute), the dip floor to 1e-3; lower `spectral_cutoff` costs lattice points.
- The collection-mode apparent waist position uses the mean of the three principal refractive
  indices. The effect on the waist position is below 0.02 mm.
- `d_eff` is a literature value; the absolute brightness is not validated against a measurement
  (planned, PLAN section 8) and carries the uncertainty of section 6. Use the part's `brightness`
  field (pairs/s/mW emitted into the collection modes, before filters, coupling and detector loss)
  for a measured number; do not enter a detected coincidence rate there.
- Heralded g2 is the uncorrelated-process estimate: no intrinsic multi-pair term of the SPDC
  source and no cross-talk pairs from a finite-extinction PBS (27 Hz of true a x b coincidences in
  the HBT example, from the T_s = 0.001 leakage of the idler into the signal arm, visible in the
  `g2_ab` histogram as an apparent g2 peak of 15).
- Fiber polarization is the identity (ideal); no paddles in the examples.
- `fiber_multimode` diagnostics for the 405 nm pump are de-duplicated (once per link).
- One setup run builds the crystal once (about 1.5-3 s); the spdcalc evaluation (about 50 us per
  JSA point) dominates. The integration tests cache it.

## 6. Absolute pair rate (wave 3 arbitration)

**Conclusion: the previous absolute rate was too low by 4.9x for the default PPKTP geometry (4-10x
over the crystals tested) and has been changed.** `SPDCCrystal` now integrates spdcalc's JSI
directly; spdcalc's `efficiencies()["coincidences_hz"]` multiplies the same integral by
`get_counts_correction` (0.2035 for ppKTP 405 -> 810 nm, 0.11 for LiNbO3) and the independent
calculation below does not support that factor. The old behaviour is available as
`spdcalc_counts_correction: true`. Consequence: every example setup now has 4.9x more pairs per mW
than in wave 2 (more singles, more dead time, lower CAR, g2 and heralding efficiency unchanged).

Conventions. `d_eff` is the bulk coefficient (d24 about 3.9 pm/V for KTP); the quasi-phase-matched
coefficient is `(2/pi) d_eff` and is applied once (verified: the spdcalc JSA peak of a poled crystal
is 2/pi of the bulk one at identical geometry, ratio 0.637). Waists are 1/e^2 intensity radii; the
collection modes are Gaussian beams whose waists sit at spdcalc's automatic positions.

Derivation (first order, CW pump, Gaussian pump and collection modes). The interaction
Hamiltonian is `H = 4 eps0 d E_p^+ E_s^- E_i^- + h.c.` (energy density `-(eps0 chi/3) E^3`,
`chi = 2 d`; it reproduces Boyd's coupled equations `dA_s/dz = 2 i w_s d A_p A_i^* / (n_s c)` for
`E = A e^{i(kz - wt)} + c.c.`). The mode field of a collection mode `u` (`int |u|^2 d^2r = 1`) is
`E^+ = i int dw sqrt(hbar w / (4 pi eps0 n c)) u a(w) e^{i(kz - wt)}`. Fermi's golden rule gives

    R = (2 d^2 / (pi c^2)) int dw_s (w_s w_i / (n_s n_i)) |J|^2,
    J = int d^3r A_p(r) u_s^*(r) u_i^*(r) exp[i (k_p - k_s - k_i - 2 pi/Lambda) z],

with `A_p^2 = P / (pi w_p^2 n_p eps0 c)` the peak pump amplitude. In the plane-wave limit this is
`R = int dw_s/(2 pi) g^2 L^2 sinc^2(dk L / 2)` with `g^2 = 4 w_s w_i d^2 |A_p|^2 / (n_s n_i c^2)`,
i.e. one amplified vacuum photon per mode, and the closed form is

    R = 4 d^2 w_s w_i P L I^2 / (c^2 n_s n_i pi w_p^2 n_p eps0 c |1/v_s - 1/v_i|),
    I = 2 / (w_s w_i (1/w_p^2 + 1/w_s^2 + 1/w_i^2)).

Where the reviews differed. The first review used `H = 2 eps0 d ...`, half the coupling above: that
is a factor 4 in the rate and exactly what made its estimate look 0.82x of spdcalc's corrected
figure (its note that spdcalc without the correction would be 4635 Hz was the correct reading: the
uncorrected integral agrees with the derivation). The second review's coupled-mode calculation is
this derivation (4.3x spdcalc's corrected value). The `pi^2/2 = 4.93` ratio is not a QPM
double count: the QPM factor is applied once on both sides, and the ratio to the corrected spdcalc
rate is `1/kappa`, which varies between 4.9 (ppKTP 405 -> 810) and 9.3 (LiNbO3 532 -> 900), so it is
close to `pi^2/2` for KTP only by accident.

Numbers (d_bulk = 1 pm/V, 1 mW, 10 mm ppKTP 405 -> 810 nm, values from
`tests/test_nonlinear.py::test_absolute_pair_rate_first_principles`):

| waists pump/collection | derivation | engine now | ratio | spdcalc corrected |
|---|---|---|---|---|
| 400/300 um (plane wave) | 208 Hz | 234 Hz | 1.12 | 47.6 Hz |
| 100/50 um | 4.11 kHz | 4.73 kHz | 1.15 | 0.96 kHz |
| 30/30 um | 20.4 kHz | 25.7 kHz | 1.26 | 5.2 kHz |

The plane-wave closed form agrees with the numerical overlap integral to 2% (test). The transverse
overlap used is checked against a brute-force (r, z) integration of explicit Gaussian beams to
0.5% (test). Other crystals (bulk non-critically phase-matched LiNbO3:MgO e -> o + o, 532 -> 900 nm;
periodically poled type-0 LiNbO3:MgO) gave engine/derivation of 0.89, 1.0 and 1.8 in wave 3. The
1.8 (775 -> 1550 nm, degenerate type-0) was not a model difference: it was the ordered-pair
double count of item "pair counting" below (a factor 2) on top of a +-3% scan window that clips
the broad degenerate ridge. Re-evaluated with a +-10% scan, the plain (ordered) integral is 0.99
of the first-principles photon flux (36.7 kHz vs 37.1 kHz per mW, d_bulk = 1 pm/V, 10 mm,
100/70/70 um), and the pair rate is half of it. So the uncorrected spdcalc integral reproduces
the first-principles flux within 1.12-1.26 for ppKTP and 0.9-1.0 for the other cases tried,
whereas the corrected one is 4-10x low in all cases.

Pair counting (same-polarisation sources). spdcalc's JSI is a density of ordered (signal,
idler) pairs. For type II the two roles are different polarizations, so the plane integral counts
every pair once. For type 0 and type I (signal and idler of the same polarization) in the same
collection mode, (w_s, w_i) and (w_i, w_s) are the same pair, and the full-plane integral counts
each pair twice: it equals the photon flux of the first-principles calculation (every photon of
the ridge), which is twice the pair rate. `SPDCCrystal` now gives lattice points whose mirror
point (w_i <-> w_s, at the same sum frequency) is also on the lattice weight 1/2 when the
polarizations and the collection modes of signal and idler coincide; `rate` is pairs per second,
each pair counted once. A non-degenerate type-0 source (775 -> 1300 + 1918 nm, only one ridge in
the signal band) is not halved; different collection waists (50/90 um) are different spatial
modes and are not halved either. Tests: `test_degenerate_same_polarisation_rate_counts_each_pair_once`
(rate / flux = 0.49 degenerate, 0.99 non-degenerate), `test_distinct_collection_modes_keep_ordered_counting`
and, through the rate engine with a 50/50 splitter and ideal detectors,
`tests/test_rates.py::test_degenerate_type0_crystal_singles_are_twice_the_pair_rate_and_match_photon_flux`
(summed singles = 2 x rate = the first-principles photon flux).

External cross-check (order of magnitude, noted by the reviewer; reproduced here with the repo's
model). Schneeloch et al., J. Opt. 21, 043501 (2019), arXiv:1807.10885, experiment 1: free-space
focus, 40 mm PPLN type 0, 782.09 -> 1564.18 nm, pump/collection waists quoted as 52.6/55.1 um,
measured raw pair rate 9.56e7 pairs/s/mW (their formula 9.49e7, d_eff = 23.95 pm/V). With
d_eff = 23.95 pm/V entered as the bulk coefficient (the QPM factor 2/pi is applied by spdcalc):
quoted waists read as 1/e^2 intensity radii give 1.57e8 pairs/s/mW (1.6x the measurement); the
quoted numbers read as sigma with w = 2 sigma (their xi = L / (4 k_p sigma_p^2) implies this)
give 5.5e7 (0.58x). The measurement lies between the two conventions, so the check supports the
absolute scale to about a factor 1.5-2 and nothing sharper, because I could not establish which
convention the quoted waists follow. Before the pair-counting fix the engine would have reported
3.1e8 (1/e^2 reading), 3.3x the measurement. spdcalc's corrected value would be about 9 times
lower than the uncorrected one for this crystal (kappa 0.109 as measured by the reviewer), i.e.
1.7e7 or 6e6, below the
measurement under both conventions. The same table's BiBO (type I, multimode, large-area
detectors) and PPKTP waveguide entries are not geometry-comparable to the Gaussian-focus model
and are not used.

Literature scale. With d24 = 3.9 pm/V the 10 mm ppKTP gives 7e4 pairs/s/mW at 100/50 um and up to
4e5 pairs/s/mW at the optimum (20-30 um) focus, i.e. 4e-11 to 2e-10 pairs per pump photon. That
sits inside the range of reported fibre-coupled ppKTP sources (1e4 to 1e6 pairs/s/mW generated,
depending on focusing and bandwidth); this is an order-of-magnitude statement and not a
validation (see the Schneeloch et al. cross-check above for the one quantitative comparison).

Main band only. The rate is the integral over the main phase-matching band of the JSA (the
signal band where |JSA|^2 along the ridge exceeds `spectral_cutoff` of its peak). The reviewer
found that spdcalc's JSA has secondary structure far from the main peak (for example 2.8% of the
peak height near 850 nm in the reviewer's case) that would add a large amount to an integral over
+-15% of the signal wavelength; those regions lie outside any realistic band-pass, I have not
established whether they are physical, and they are not counted. `brightness` is therefore
defined as pairs emitted into the collection modes within the main phase-matching band.

What remains uncertain. (1) The derivation and the engine disagree by 1.1-1.3 for ppKTP (paraxial
Gaussian beams without walk-off versus spdcalc's transverse model, which flattens at tight
focus): treat the model as +-40% for ppKTP; for other crystals or processes up to a factor 2.
(2) `d_eff` is a literature value good to about 15-20%, and the collection modes are idealised
(real fibre modes, aberrations and alignment lower it). (3) I could not read spdcalc's source in
this environment and do not know why its `counts_correction` was introduced; it may encode a
convention (for example a different definition of the collection mode or of the rate) that I have
not identified, which is why it is kept as an option. The decisive test is a measured pair rate
for a known crystal and geometry; until then `brightness` (measured, per mW, in the collection
modes) is the recommended way to set the absolute scale. The engine's relative quantities (CAR
scaling, heralding efficiency, window fraction, spectra) do not depend on this choice.

## 7. Engine wave 3 (rates, classical, report, CLI)

Changes to `engines/rates.py`, `engines/classical.py`, `engines/report.py`, `engines/cache.py`
(new), `cli.py`, `analysis/metrics.py` docstrings, `docs/conventions.md`. Tests:
`tests/test_rates.py` (new cases at the end) and `tests/test_engine_diagnostics.py`.
Statements in sections 3.4 and 4 about `delay_aliasing` for a single long path are superseded:
a single path per detector pair is never flagged, only interfering paths whose delays differ by
more than half a period are (conventions.md, "Lattice / delays").

- Pulsed heralded g2 includes herald saturation: `mu (2 - eta_H)(1 + B)` against the exact
  photon-number enumeration of a single-mode two-mode squeezed state (mu = 1e-3, eta_H = 0.05, 0.5,
  0.9: 1% agreement; the previous engine was 2/(2 - eta_H) too high, +82% at eta_H = 0.9).
- CW heralded g2 includes the thermal bunching term; for a 100 MHz Gaussian source and W = 1 ns the
  factor is 1 + B_W = 1.97 (the previous value was the Poisson one), matched to 1.5% by the closed
  form and to 0.5% in B by a direct double integral of the Gaussian-state triple density.
- B is conditional on the herald filter (member by member); the 50% K = 1 / 50% K = 2 mixture
  with a herald passing only the K = 1 member now equals the pure K = 1 value (it was 12.5% low).
- Histograms are clipped to the principal period like the window fractions; no aliased images.
- Pulsed accidentals: staircase count for W beyond the pulse period and the jitter window
  fraction of the same-pulse term.
- New diagnostics: `detector_saturation`, `leakage_saturation`, `no_phase_matched_pairs`,
  `ensemble_g2_model`, `memory_limit`, `detector_efficiency_not_psd`, `pair_table_truncated`;
  `delay_aliasing` only for interfering paths; `fiber_multimode` only for non-negligible light.
- GUI: `Cancelled`/`should_cancel`, `RunCache` (parts and emissions), thread-local warning capture.

Emission cache. `SPDCCrystal` and `EntangledPairSource` declare `emit_cache_key(lights)` and
`emit_rate_scale(lights)` (`components/nonlinear.py`), so `RunCache` now reuses `emit_pairs`.
The key is the component type, parameters JSON, settings JSON, the component's own part (pump
wavelengths and normalised spectrum, repetition rate, pump mode q parameters and M^2, fraction
of the power along the pump axis; rounded to 9 digits) and the context's
`min_power_for_warnings`. The rate scale is the pump power along the pump axis
(`EntangledPairSource`: `pump_power` when the rate comes from `brightness`, 1 for `pair_rate`;
the `pump_power` setting is left out of its key). A change of pump power therefore reuses the
joint spectrum and rescales `rate` exactly; a change of temperature, waist, wavelength, pump
polarization, `d_eff`, geometry or any part parameter misses (tests in
`tests/test_engine_diagnostics.py`: power change equals a fresh run to 1e-9 with the same issue
codes; temperature and waist changes miss). Issues replayed from a cached emission are
re-labelled with the subject of the current instance and cached entries are not shared between
runs with different warning thresholds (they were stale in the first implementation, which
replayed the first run's subject and threshold). A zero-scale entry is never rescaled. The cache
holds at most 16 emissions (FIFO), each lattice-sized, so a long GUI session can keep a few
hundred MB.

Benchmark. Reproduce with `uv run python scripts/benchmark_m3.py` (median of 3, wall clock of
`simulate_rates` including the classical pass, this machine, one process, otherwise idle):

| example | no cache | cold RunCache | warm parts only | warm emission | pump power x2, warm cache |
|---|---|---|---|---|---|
| hbt_heralded | 2.13 s | 2.07 s | 2.10 s | 0.86 s | 0.88 s |
| hom | 1.82 s | 1.76 s | 1.74 s | 0.55 s | 0.57 s |
| bell_test | 0.38 s | 0.32 s | 0.29 s | 0.29 s | 0.29 s |

(The "before wave 3" timings of earlier drafts, 2.39 / 1.96 / 0.40 s, came from the previous
commit and are not reproduced by the script.) A power change or any edit downstream of the
crystal costs the transfer and the analyses only (0.9 s for the HBT example instead of 2.1 s);
the part cache alone saves about 0.0-0.1 s here because the library is small.

YAML part parses per run (classical + rates + `has_rate_devices`): 58 before, 11 with a cold
`RunCache`, 0 with a warm one. The gain without cache comes from closed-form 2x2 operator square
roots (`_psd_sqrt` 0.29 s -> 0.01 s) and matrix products instead of three-operand einsums.

Warning recorder. `record_warnings` installs one process-wide `showwarning` hook and routes the
recorded categories to the recorder of the thread that raised them. It is re-installed at every
entry, so a `warnings.catch_warnings(record=True)` (or `pytest.warns`) entered before the run no
longer bypasses it, and its own "always" filter is moved in front of filters added since; a test
runs two threads through `simulate_rates` and checks that each sees only its own
`curve_extrapolation` issue. Known limit: a `catch_warnings(record=True)` entered inside a
recorded region in the same thread takes the warnings itself (they are not recorded as issues);
`catch_warnings` is not thread-safe, so concurrent use of it by user code in other threads is
likewise outside the guarantee.

Pulsed g2 / heralded g2 scaling (single pulsed source, asymmetric 1600 x 800 lattice, same script as
the review): before 16.7 s and 1.07 GB; now 9.1 s and 1.7 GB RSS (heralded), 7.9 s and 1.9 GB
(unheralded) including the coincidence analysis; 800 x 400 takes 2.1 s and 0.7 GB; 2400 x 1200
is refused with a `memory_limit` message (about 5 GiB estimated, limit 3 GiB) instead of running
for 40 s. The moments are evaluated in the smaller of the arm and partner spaces (one big
product per matrix).

Unit-type tightening (`data.py`, `units.py`). A NaN is never a quantity; `inf` is refused for
every typed quantity except a Length (an iris diameter is infinite by default). `Angle` accepts
only radian, degree, arcminute and arcsecond (with SI prefixes, so `mrad` and `mdeg` work) and
refuses `turn`, `grad` and `revolution`, which are dimensionally angles but easily mistaken for
degrees. U+2212 is normalised to '-' before parsing. `brightness` is a `Brightness` (a float in
pairs/s/mW as before, so library parts load unchanged; a quantity such as `1e5 Hz/mW` or
`1e8 1/(s W)` is dimension-checked and converted; negative and non-finite values are refused).
`Photodiode.responsivity` as a scalar must be in A/W (curves are not unit-checked).
