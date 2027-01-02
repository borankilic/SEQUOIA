# Build check: Diagnostics, Links, Readouts & probes

These three tools are recomputed after every edit. Check them before trusting any other number.

## Diagnostics

![Diagnostics on the Fock-state HOM template](../../img/guide/tool_diagnostics.png)

Diagnostics lists the problems found in the setup and the warnings of every engine run, sorted by
severity and then by engine. The tab title shows their number.

| Column | Meaning |
|---|---|
| Engine | the model that produced the row; `setup` for checks of the drawn setup |
| Run | which run; `current` or `last run` for the latest one |
| Problem, Subject | the kind of problem and the part, link or detector it concerns |
| Message | what is wrong, usually with the numbers and a way to fix it |

Click a row to select the part or link on the canvas. Typical rows:

- **Pump leakage**: pump light reaches a single-photon detector (add a long-pass or band-pass
  filter).
- **Aperture clipping**: the beam is larger than the clear aperture of a part.
- **Fiber below cutoff**: a single-mode fiber guides more than one mode at this wavelength.
- **Curve extrapolation**: a part's curve is used outside the range of its data.
- **Coincidence outside window**: the correlation peak lies outside the coincidence window
  (check cable delays and the analysis centre).
- **Detector saturation**: the click rate times the dead time is large, so most photons are lost.

Zero rows is the aim.

## Links

![Links table on the heralded HBT template](../../img/guide/tool_links.png)

One row per link, giving the light at its end:

| Column | Meaning |
|---|---|
| Kind, From → To | free space, fiber or cable, and the ports it joins |
| Power at end | classical power in mW |
| Beam radius x, y | 1/e² intensity radius of the Gaussian beam |
| Wavefront radius | radius of curvature; `inf` for a flat wavefront (at a waist or in a fiber) |
| Degree of polarization | 1 for fully polarized light, 0 for unpolarized |
| Fiber coupling | the mode-overlap efficiency into the fiber, on links that enter a fiber |
| Pair photons | the photons of pair sources arriving per second, before detection |
| Pair-photon coupling | the fiber coupling of the pair photons, per role (signal, idler) |

Follow a beam down the table to see where light is lost. `n/a` means the light has no Gaussian
beam description there (for example after a multimode fiber); hover it for the reason.

In the example the pump power drops from 10 mW to 10⁻⁷ mW at the long-pass filter and to 10⁻¹³ mW
after the band-pass: the filters block the pump, as they should.

## Readouts & probes

![Readouts and probes on the fiber-coupling template](../../img/guide/tool_readouts.png)

What detectors and probes read:

- **Photodiode**: photocurrent, incident power and the collected fraction.
- **Power meter**: power on the link.
- **Beam profiler**: beam radii, wavefront radii, waist radii, distance past the waist,
  divergence and power.
- **Polarimeter**: Stokes parameters and DOP.
- **Spectrometer**: the spectrum on the link.

A probe does not change the light. Single-photon detectors are read in
[Rate counts](rate-counts.md).
