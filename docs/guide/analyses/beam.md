# Beam tools: Caustic, Budget, Spectra, Polarization

These tools use the classical engine: each wavelength is propagated with Jones matrices for
polarization and a Gaussian beam (ABCD matrices with M²) for the beam shape. Paths that meet
again are added coherently, so interferometer fringes, coherence length and mode mismatch follow
from the model. Fiber coupling is the overlap of the beam with the fiber mode.

## Caustic

![Caustic of the fiber-coupling template](../../img/guide/tool_caustic.png)

The beam radius along the path to the chosen link. The two curves are the x and y radii; the
labels mark the waists (w0). Grey vertical lines are parts, thick bars their clear apertures.

How to read it:

- A narrowing to a point is a focus. In the example the 2:1 telescope focuses the beam to a
  24.8 µm waist between the lenses and leaves a 1 mm collimated beam.
- The beam should stay well inside every aperture bar; otherwise light is clipped.
- For a fiber coupler, the waist at the fiber tip should match the fiber's mode radius.

Not available for all-fiber setups and for setups with only an entangled-pair source (see
[availability notes](../05-results.md#availability-notes)).

## Budget

![Budget of the signal arm of the heralded HBT template](../../img/guide/tool_budget.png)

**Left: loss along a path.** Choose a link and *classical power* or *pair photons*. The plot shows
log10 of the fraction left after each element; the table lists the input, output and
transmission of each element. In the example the signal photons lose half their number in the
fiber coupler (`s_signal`, 49 %) and half again at the fiber beam splitter (`f_a`, 49 %); 20.6 %
arrive at detector A.

**Right: ideal-parts budget.** Choose a result (Metric) and press *Ideal-parts budget*. Each part
is replaced in turn by an ideal one (unit transmission, unit detector efficiency, no dark counts)
and the result is recomputed. The list is sorted by the gain, so the part at the top limits the
result most. In the example the detector efficiencies of SPAD A and the herald SPAD cost the most.
The ideal budget does not change collection modes or alignment.

## Spectra

![Signal-photon spectrum on the heralded HBT template](../../img/guide/tool_spectra.png)

Choose a link and what to show:

- **classical field**: power against wavelength. A single-frequency laser is drawn as a line at
  its wavelength.
- **photons: *source role***: the photon-rate spectrum of the signal or idler photons of a pair
  source (or *all*). The example shows the sinc²-shaped phase-matching spectrum of the signal
  photons at 810 nm, cut by the 3 nm band-pass filter.

Filters show up as cut or narrowed spectra.

## Polarization

![Joint polarization view on the Bell-test template](../../img/guide/tool_polarization.png)

**Single link.** The polarization on a link as an ellipse and as a point on the Poincaré sphere
(drag the sphere to rotate it). For pair sources you can show the reduced state of one photon.
Linear states lie on the equator; +S3 is left-circular and −S3 right-circular (see
[conventions](../../conventions.md)).

**Joint (pairs).** For a photon-pair source: choose the links of photon a and photon b. The tool
shows

- the two-photon density matrix ρ in the H/V basis,
- purity, concurrence (0 for a product state, 1 for a maximally entangled state) and the fidelity
  with each Bell state,
- the state of photon b given that photon a passes a chosen analyser.

A single photon of an entangled pair is unpolarized (DOP 0, the centre of the sphere); the
correlation appears only in the joint view. The example shows a Φ+ state with Bell-state fidelity
0.98: when photon a passes H, photon b is H as well (S1 = +0.97).
