# 2. First steps

## The start screen

`uv run sequoia` without a file opens the start screen.

![Start screen](../img/guide/start_screen.png)

- **New project** opens an empty canvas. **Open project...** opens a setup file (`.yaml`).
- **Start with a task** (left) opens a matching template and selects the matching results task:

  | Choice | Template | Results task |
  |---|---|---|
  | Align a beam into a fiber | Laser to fiber coupling | Beam & alignment |
  | Characterise a heralded source | Heralded HBT with type-II PPKTP | Source characterisation |
  | Diagnose a HOM dip | Hong-Ou-Mandel interference | Two-photon interference |
  | Measure polarization correlations | Polarization entanglement and Bell (CHSH) test | Polarization correlations / CHSH |
  | Plan a photon-number experiment | Two-photon interference of Fock-state photons | Photon-number / heralding |
  | Compare with measured data | Malus's law polarization analysis | Compare & export |
  | Build a setup from scratch | empty canvas | Build check |

- **Recent projects** lists the files opened last.
- **Templates** shows every setup in the `templates/` folder with a preview of its layout. The
  filter box searches names, descriptions and tags.

A template opens as a new untitled project, so saving never overwrites the shipped file. Any setup
file you copy into `templates/` (with a `name` and a `description`) appears in the gallery.

### Shipped templates

| Template | What it shows |
|---|---|
| Laser and power meter | the smallest setup: laser, ND filter, photodiode and a power meter on the link |
| Malus's law polarization analysis | a half-wave plate and polarizer in front of a photodiode |
| Beam expander | a Keplerian two-lens telescope (f = 50 mm and 200 mm, 4x) |
| Mach-Zehnder interferometer | two-path interference with equal arms |
| Laser to fiber coupling | telescope, two steering mirrors, fiber coupler, single-mode fiber and collimator |
| SPDC pair source with coincidences and CAR | a 405 nm pump, type-II PPKTP, two detectors on a time tagger |
| Heralded HBT with type-II PPKTP | a heralded single-photon source tested with an HBT splitter |
| Hong-Ou-Mandel interference with type-II PPKTP | signal and idler meet on a fiber beam splitter after a variable delay |
| Polarization entanglement and Bell (CHSH) test | an entangled-pair source and two polarization analysers |
| Sagnac polarization-entangled source with CHSH analyzers | a Sagnac-loop source with analysers on both arms |
| Two-crystal (unfolded Sagnac) polarization-entangled source | two crystals whose pair amplitudes add coherently |
| Two-photon interference of Fock-state photons | two ideal single-photon sources on a beam splitter |

## The main window

![Main window with the heralded HBT template](../img/guide/main_window.png)

The window has four areas. Each panel can be moved, floated or closed; View > Reset layout
restores the default arrangement, and the layout is remembered between sessions.

| Area | Purpose |
|---|---|
| **Parts** (left) | the part library, grouped by category, with a search box |
| **Canvas** (centre) | the drawn setup; parts on a grid, connected by links |
| **Inspector** (right) | the settings of what is selected: a part, a link, or the setup itself when nothing is selected |
| **Results** (bottom) | the analyses, grouped into tasks on the left (see [Results](05-results.md)) |

The setup is simulated again in the background after every edit (Run > Auto-run, on by default).
The status bar shows the run time and the number of errors and warnings. Ctrl+Return runs the
simulation at once.

A dark theme follows the system setting:

![Main window, dark theme, Hong-Ou-Mandel template](../img/guide/main_window_dark.png)

## A first session

1. Start SEQUOIA and choose **Characterise a heralded source**.
2. The results panel opens on **Source characterisation > Rate counts**. Read the CAR, heralding
   efficiency and heralded g2(0) at the top.
3. Click the pump laser on the canvas. In the inspector, open **Overrides** and set the power to
   20 mW. The simulation reruns: the singles double and the CAR halves (from about 760 to 380),
   because accidental coincidences grow with the square of the pair rate.
4. Press Ctrl+Z to undo the change.
5. Open **Histograms** to see the coincidence peak between the herald and detector A.
6. Save a copy with File > Save As... .

The numbers of this template (10 mW pump, generic placeholder parts) are:

| Quantity | Value | Meaning |
|---|---|---|
| Herald singles | about 590 kHz | clicks per second of the herald detector |
| Signal singles (A or B) | about 283 kHz each | clicks per second of each signal detector |
| CAR (herald x A) | about 760 | true coincidences divided by accidentals in a 1 ns window |
| Heralding efficiency | about 0.22 (A given herald) | chance that a herald click is followed by a click in A |
| Heralded g2(0) | about 0.003 | close to 0 means single photons; 1 would be laser light |

## Saving and working on several setups

- **File > Save** (Ctrl+S) writes the setup to its `.yaml` file. A new or template-based setup
  asks for a file name first; shipped example files are never overwritten.
- **File > New Experiment in New Window...** (Ctrl+Shift+N) opens the start screen next to the
  current setup.
- **File > Close Experiment and Go to Start Screen** (Ctrl+Shift+W) asks to save and returns to
  the start screen.
- **File > Export Simulation Run...** writes the last run into a folder: the setup, copies of the
  library parts as they were, the measurement definition, the result tables as CSV, a `run.json`
  record and a short `summary.md`. The folder reruns without your library.
