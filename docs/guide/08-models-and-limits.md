# 8. Models and limits

SEQUOIA has five calculation engines. They share the drawn setup and the part data, and differ in
what they model.

| Engine | Used by | Includes | Leaves out |
|---|---|---|---|
| Classical propagation | Links, Caustic, Budget, Spectra, Polarization, probes | per-wavelength Jones matrices, Gaussian beams (ABCD, M²), coherent addition of paths, fiber coupling as mode overlap, clipping, damage warnings | diffraction from clipping, cavities and back-reflections |
| Count-rate calculation | Rate counts, Histograms, CHSH, Sweeps | pair sources (spdcalc or a black-box entangled source) through the same network, detector efficiency, dark counts, non-paralyzable dead time, Gaussian jitter, coincidence windows | multi-pair terms beyond accidentals (first order in the pair rate) |
| Gaussian | Gaussian | exact multimode photon statistics per window, high gain | dead time, jitter |
| Monte Carlo | Monte Carlo | event-by-event time tags with dead time, jitter tails, afterpulsing, dark counts | thermal bunching of CW sources on the coherence-time scale |
| Fock backend | Photon counts | photon-number states through the drawn circuit and threshold detectors | timing, spectral shape, dead time |

The engines are cross-checked in the tests: Malus's law, wave-plate rotation, thin lenses,
Gaussian overlap, Mach-Zehnder visibility, CHSH S = 2√2·V, HOM against spdcalc, dead time against
the Monte Carlo, the Gaussian engine against the rate engine at low gain, and the native Fock
engine against Perceval. [LITERATURE_TESTS.md](../LITERATURE_TESTS.md) compares 13 published
experiments with the simulation.

## Known limits

- The absolute SPDC pair rate computed from the crystal data is uncertain by a factor of about 0.4
  to 2. For real experiments set a measured `brightness` on the part (see
  [Units](04-parts-and-library.md#units)).
- Collection modes come from the part data; they are not traced back through the optics.
- Lenses are thin lenses; the beam mode is tracked at the central wavelength; no group-delay
  dispersion or polarization-mode dispersion.
- Only feed-forward networks: no cavities or back-reflections.
- The shipped parts are generic placeholders. Results with them show the behaviour of a setup,
  not the numbers of your lab.

## Further reading

- [conventions.md](../conventions.md): polarization frames, signs and the approximations of the
  photon-pair layer.
- [M3_REPORT.md](../M3_REPORT.md): the physics model of the rate engine, its validation and limits.
- [FOCK.md](../FOCK.md): the Fock backend and circuit files.
- [PLAN.md](../PLAN.md): the development plan and milestones.
