# 3. Building a setup

A setup is a set of parts (instances of library parts) joined by links. It is stored as one YAML
file; the parts themselves stay in the library (see [Parts and the library](04-parts-and-library.md)).

## Placing parts

![Parts panel](../img/guide/palette.png)

- Drag a part from the **Parts** panel onto the canvas, or double-click it to place it in the
  middle of the view. The search box filters by name and type. Right-click a part in the panel
  to edit it in the Library Manager.
- Hover a part in the panel to see what it is and its main numbers.
- Parts snap to a grid (Edit > Snap to grid, Ctrl+G). **R** and **Shift+R** rotate by 90°,
  **F** flips, **Delete** removes, **Ctrl+C / Ctrl+V** copy and paste, **Ctrl+Z / Ctrl+Shift+Z**
  undo and redo.
- **Edit > Auto layout** (Ctrl+L) arranges the parts along the beam path.

The icons follow the usual optics-schematic symbols: a lens as a convex outline, a beam-splitter
cube with its diagonal, a periodically poled crystal as stripes, a detector with its photon
arrow, the time tagger as a clock. Fiber parts have diamond-shaped ports, free-space parts round
ports and electrical outputs square ports.

![Part of the two-crystal polarization-entangled source template](../img/guide/canvas_sagnac.png)

## Drawing links

Drag from one port to another to connect two parts. The link type follows the ports:

| Link | Between | Properties |
|---|---|---|
| Free space (air) | free-space ports | length |
| Fiber | fiber ports, or any ports when you choose fiber | fiber type (SM, PM, MM), length, loss in dB (default 0), polarization transform |
| Cable | a detector output and a time-tagger input | delay |

Select a link to change it in the inspector. Switching a free-space link to **Fiber** inserts the
launch and receive couplers for you. **Edit > Fiber type for new links** sets the default fiber
type (single-mode, polarization-maintaining or multimode).

![Link inspector](../img/guide/inspector_link.png)

Links are drawn with right-angle turns and go around parts placed on top of them. Free-space and
fiber links are coloured by wavelength (a 405 nm pump is violet, 810 nm light dark red); fibers
are drawn thicker with a light core, cables dashed and grey.

Hover a link to see its beam card: power, photon flux, beam radii, wavefront radius, waist,
polarization ellipse and spectrum at the end of the link.

## The inspector

The inspector shows what is selected.

- **A part**: its library name and description, its ID, the **Settings** you change in the lab
  (a wave-plate angle, a crystal temperature), **Placement** (position, rotation, flip) and
  **Overrides**, which replace a library value for this instance only (for example the pump
  power).
- **A link**: type, fiber, length, loss.
- **Nothing**: the setup itself, with its name, description, grid cell size (the length one grid
  step stands for), the list of **Analyses** and the **Measurement** definition.

Values are typed with their unit (`10 mW`, `45 deg`, `25 degC`). An invalid value is shown on its
row and not applied.

### Hover help

Every field, section and button has an explanation. Hover the field or the small **?** next to it:

![Hover help on the crystal temperature](../img/guide/hover_help.png)

The menus and the results tabs have the same help; the status bar repeats it for the item under
the mouse.

## Analyses

An analysis tells SEQUOIA which detector signals to correlate. Select nothing, then **Add** in the
Analyses list:

| Kind | Channels | Gives |
|---|---|---|
| Coincidences | two tagger channels | singles, coincidences, accidentals, CAR, heralding efficiency |
| Heralded g2 | a herald and two signal channels | heralded g2(0) |
| g2 | two channels | unheralded g2(0) and its histogram |
| Histogram | two channels | the arrival-time-difference histogram |

Each analysis has a coincidence window (full width) and a centre (`auto` finds the correlation
peak, or give a delay that includes cable delays).

## The measurement definition

Open **Measurement** in the setup inspector to define how the setup is read out. It is saved with
the setup (`measurement:` in the YAML), and every edit is undoable. Fields:

- purpose, acquisition duration per setting and number of repeats;
- the default coincidence window and the accidental estimator (singles product or sideband);
- the dead-time model and the pulse clock;
- the mapping from detectors to tagger channels and the centre of each analysis;
- named **conditions**: herald channels that must click and veto channels that must not. The
  Photon counts tab and the time-tag analysis use them for heralded (conditional) results.

*Remove measurement* deletes the definition; the card below the fields shows what the engines
will use.

**Sideband accidentals for CW light.** With the `sideband` estimator and every channel CW (no
pulse clock), the accidentals are the mean of two off-peak windows at ±max(10 × window, 20 ns,
5 × the analysis' correlation width). A record shorter than 100 offsets falls back to the singles
product, with a note.

## Probes

Probes measure without changing the light: **power meter**, **beam profiler**, **polarimeter** and
**spectrometer**. Drop one from the Parts panel onto a link, or select a link and use
Edit > Add probe. Their readings appear in **Readouts & probes**.

## Moving around the canvas

- Drag the empty background to pan; Space + drag or the middle mouse button also pans.
- Shift + drag selects several parts.
- Scroll or pinch to zoom (a mouse wheel zooms, a trackpad scrolls). Ctrl+= and Ctrl+- zoom,
  Ctrl+0 fits the whole setup. The buttons at the bottom left of the canvas do the same.
- Labels scale with the zoom and are hidden when they would be too small to read.

## Keyboard shortcuts

| Keys | Action |
|---|---|
| Ctrl+N, Ctrl+O, Ctrl+S, Ctrl+Shift+S | new, open, save, save as |
| Ctrl+Shift+N | new experiment in a new window |
| Ctrl+Shift+W | close the experiment and go to the start screen |
| Ctrl+Shift+L | Library Manager |
| Ctrl+Z, Ctrl+Shift+Z (or Ctrl+Y) | undo, redo |
| Delete, Ctrl+C, Ctrl+V | delete, copy, paste |
| R, Shift+R, F | rotate clockwise, counter-clockwise, flip |
| Ctrl+L, Ctrl+G | auto layout, snap to grid |
| Ctrl+=, Ctrl+-, Ctrl+0 | zoom in, zoom out, fit to content |
| Ctrl+Return | run the simulation now |

On macOS, Ctrl is the Command key.
