# Sweeps, optimizer and ideal-parts budget

## Sweeps

![HOM dip traced by sweeping the delay-arm length](../../img/guide/tool_sweeps.png)

Run > Sweep parameter... or the **Sweeps** tab. Vary one setting over a range (or two with
*second axis (2D)*) and plot a result. Every point is a full simulation of the edited setup.

| Field | Meaning |
|---|---|
| Parameter | what to vary: `settings:<part>.<name>` (a setting), `overrides:<part>.<name>` (a library value for this instance) or `link:<link>.<field>` (`length`, `delay`, `connector_loss_db`) |
| from, to, unit, points, log | the range; choosing a parameter fills in its default range |
| Output | the result to plot, for example `analysis:hom.true_hz`, `link:f1.power_W`, `readout:pd.photocurrent_A` |
| photon-number observables | also offer outputs of the Photon counts backend |

Each parameter states its physical range (efficiencies 0 to 1, lengths and powers ≥ 0, M² ≥ 1,
crystal temperature inside the calibrated range; plate angles repeat every 180°, phases every
360°). Values outside it are refused.

A recognised setup starts with a recommended sweep, and **Default sweep** restores it:

| Setup | Default sweep |
|---|---|
| HOM | delay-arm length over ±3 coherence lengths, against the coincidences |
| Bell test | half-wave plate 0° to 90°, against a coincidence rate |
| Malus's law | plate or polarizer angle, against the power |
| Pair source | pump power 0.1× to 10× (log), against heralded g2(0) or CAR |
| Fiber coupling | the link into the coupler, against the coupling |

The example sweeps the delay arm of the HOM template across 4.6 mm and traces the dip in the
true coincidences. **Export CSV** and **Export PNG** save the curve.

## Optimizer

**Optimize...** (or Run > Optimize parameters...) maximises or minimises any result by tuning
one or more parameters within bounds (SciPy). *Add variable* adds a parameter; *Apply to setup*
writes the best values into the setup.

## Ideal-parts budget

See [Budget](beam.md#budget): each part in turn is replaced by an ideal one to rank which part
limits a result.

## From Python

```python
from sequoia.analysis.sweep import linspace_axis, run_sweep
from sequoia.analysis.optimize import Variable, optimize
from sequoia.analysis.budget import ideal_budget

axis = linspace_axis("settings:hwp_a.angle", 0, 90, 37, "deg")
fringe = run_sweep(setup, library, [axis], ["analysis:tt.true_hz"])

best = optimize(setup, library, [Variable("link:s2.length", 100, 250, "mm")],
                "link:f1.coupling_efficiency")
budget = ideal_budget(setup, library, "analysis:herald_a.true_hz")
```
