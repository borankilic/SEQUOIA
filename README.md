# SEQUOIA

**S**imulated **E**valuation of **QU**antum **O**ptics **I**nstruments and **A**nalysis (pronounced
se-KWOY-uh).

SEQUOIA is a desktop simulator for quantum-optics lab setups. You draw an experiment from a library
of characterized parts (lasers, SPDC crystals, lenses, wave plates, filters, fibers, single-photon
detectors, a time tagger), and SEQUOIA computes what the light does on every link and what the
detectors will count: power, beam size, polarization, spectra, singles, coincidences, CAR,
heralding efficiency, g2(0), HOM visibility and the CHSH parameter S.

![SEQUOIA with the heralded HBT template](docs/img/guide/main_window.png)

**User guide:** [docs/guide](docs/guide/README.md), also as one PDF:
[SEQUOIA_User_Guide.pdf](docs/SEQUOIA_User_Guide.pdf). One-page overview:
[docs/overview.pdf](docs/overview.pdf).

## Installation

SEQUOIA needs Python 3.12 or newer and runs on macOS, Windows and Linux. The simplest route is
[uv](https://docs.astral.sh/uv/), which also installs Python if needed.

1. Install uv.

   macOS and Linux:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   Windows (PowerShell):

   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

2. Get the code and install the dependencies:

   ```bash
   git clone https://github.com/borankilic/SEQUOIA.git
   cd SEQUOIA
   uv sync --all-extras
   ```

3. Start the program:

   ```bash
   uv run sequoia
   ```

   or open a setup directly with `uv run sequoia setups/hbt_heralded.yaml`.

4. Optionally run the tests: `uv run pytest`.

Troubleshooting (macOS synced folders, Linux Qt libraries, Windows PATH) is in
[Installation](docs/guide/01-installation.md#common-problems).

## A first look

The start screen offers a task-based start, your recent projects and twelve templates, from a
laser and power meter to a two-crystal polarization-entangled source.

![Start screen](docs/img/guide/start_screen.png)

Choose **Characterise a heralded source**. The heralded HBT template opens with the results panel
on *Source characterisation*: singles, coincidences, CAR (about 760), heralding efficiency and
heralded g2(0) (about 0.003). Change the pump power in the inspector and everything updates. See
[First steps](docs/guide/02-first-steps.md).

## What it does

- **Schematic editor.** Place parts drawn with optics-schematic symbols on a grid, connect them
  with free-space, fiber (SM, PM or MM, with an adjustable loss) or cable links. Links route
  around other parts. Undo/redo, copy/paste and auto layout.
  [Building a setup](docs/guide/03-building-a-setup.md)
- **Hover help and availability notes.** Every field, button and section explains itself on
  hover. A tool that does not apply to the drawn setup says why (for example, Rate counts on a
  setup with only photodiodes) and what to add.
- **Classical engine.** Per-wavelength Jones matrices and Gaussian beams (ABCD, M²), with coherent
  addition of paths, so interferometer fringes, coherence length and mode mismatch follow from
  the model. Fiber coupling is the overlap with the fiber mode.
- **Photon-pair engines.** A count-rate calculation (pair sources through the same network, then
  detector efficiency, dark counts, dead time, jitter and coincidence windows), a Gaussian engine
  for exact multimode statistics at high gain, a Monte Carlo time-tag engine, and a Fock backend
  for photon-number circuits (cross-checked against Perceval).
- **Analysis tools.** Beam caustic, loss budgets, spectra, polarization (ellipse, Poincaré sphere,
  two-photon density matrix), coincidence histograms, CHSH forecast, 1D/2D parameter sweeps, an
  optimizer, an ideal-parts budget and fits of measured data.
- **Parts as data.** A part is a `part.yaml` plus CSV curves, with the source of every value
  (datasheet, measured, model, ideal default). The Library Manager creates and edits parts and
  imports curves from CSV or XLSX. [Parts and the library](docs/guide/04-parts-and-library.md)
- **Diagnostics.** Pump leakage, aperture clipping, fiber below cutoff, curve extrapolation,
  coincidence peak outside the window, detector saturation, and more; each links back to the part.

## Analyses

The results panel groups the tools by task. Each has its own page in the guide.

| Tool | Shows | Guide |
|---|---|---|
| Diagnostics, Links, Readouts & probes | problems in the setup; power, beam and polarization on every link; detector and probe readings | [Build check](docs/guide/analyses/build-check.md) |
| Caustic, Budget, Spectra, Polarization | beam radius along the path; where light is lost and which part costs most; spectra; single-photon and two-photon polarization | [Beam tools](docs/guide/analyses/beam.md) |
| Rate counts, Histograms | singles, coincidences, CAR, heralding efficiency, g2(0), HOM visibility, polarization correlation; arrival-time histograms | [Rate counts](docs/guide/analyses/rate-counts.md) |
| Gaussian | photon statistics when several pairs per window matter | [Gaussian](docs/guide/analyses/gaussian.md) |
| Monte Carlo | a simulated time-tag record with dead time, jitter and afterpulsing | [Monte Carlo](docs/guide/analyses/monte-carlo.md) |
| Photon counts | output states, click patterns and heralded distributions of the circuit | [Photon counts](docs/guide/analyses/photon-counts.md) |
| CHSH | S and its counting error for four analyser settings | [CHSH](docs/guide/analyses/chsh.md) |
| Sweeps | a result against one or two settings; optimizer | [Sweeps](docs/guide/analyses/sweeps.md) |
| Compare | fits of measured data, or data against a sweep of the setup | [Compare](docs/guide/analyses/compare.md) |

<table>
<tr>
<td><img src="docs/img/guide/tool_caustic.png" alt="Caustic"></td>
<td><img src="docs/img/guide/tool_polarization.png" alt="Joint polarization view"></td>
</tr>
<tr>
<td align="center">Caustic of a fiber-coupling telescope</td>
<td align="center">Two-photon density matrix of a Bell pair</td>
</tr>
<tr>
<td><img src="docs/img/guide/tool_sweeps.png" alt="Sweep"></td>
<td><img src="docs/img/guide/tool_compare.png" alt="Compare"></td>
</tr>
<tr>
<td align="center">HOM dip from a delay sweep</td>
<td align="center">Fit of a measured HOM scan</td>
</tr>
</table>

## Command line

```bash
uv run sequoia run setups/laser_fiber_coupling.yaml    # link table and readouts
uv run sequoia run setups/hbt_heralded.yaml            # photon rates, CAR, heralding, g2
uv run sequoia run setups/hbt_heralded.yaml --engine mc --duration 10
uv run sequoia chsh setups/bell_test.yaml --a settings:hwp_a.angle --b settings:hwp_b.angle \
    --a-values 0,22.5 --b-values 11.25,33.75
uv run sequoia fock templates/fock_hom.yaml
```

All commands and the Python interface: [Command line and Python](docs/guide/07-command-line.md).

## Status and limits

All milestones of the [plan](docs/PLAN.md) are done (M0 to M8). The test suite (about 2000 tests)
includes analytic checks (Malus's law, wave-plate rotation, thin lens, Gaussian overlap,
Mach-Zehnder visibility, CHSH S = 2√2·V, HOM against spdcalc, dead time against Monte Carlo) and
13 experiments from the literature ([LITERATURE_TESTS.md](docs/LITERATURE_TESTS.md)).

Before trusting absolute numbers:

- The shipped parts are generic placeholders with no vendor numbers; replace them with your
  measured parts.
- The SPDC pair rate computed from crystal data is uncertain by a factor of about 0.4 to 2; set a
  measured `brightness` on the part.
- Thin lenses, the beam mode tracked at the central wavelength, no dispersion, and feed-forward
  networks only (no cavities or back-reflections).

Details: [Models and limits](docs/guide/08-models-and-limits.md),
[conventions.md](docs/conventions.md) and [M3_REPORT.md](docs/M3_REPORT.md).

## Project layout

```
src/sequoia/
  units.py data.py        unit parsing, Scalar/Curve/Surface/Provenance
  components/             one module per category; registry of types
  light/                  spectra, Gaussian modes, beam state, pair amplitudes, detection
  engines/                classical, rates, gaussian, Monte Carlo, cache and reports
  fock/                   photon-number circuits, native and Perceval backends
  analysis/               CAR, heralding, visibility, CHSH, tomography, sweeps, fits
  library/                part store, CSV/XLSX importer, calibration records
  setup/                  setup model, YAML I/O, validation
  gui/                    start screen, canvas, palette, inspector, results, main window
library/                  part library (data)
templates/                templates shown on the start screen
setups/                   example and literature setups
docs/                     user guide, plan, conventions, reports
```
