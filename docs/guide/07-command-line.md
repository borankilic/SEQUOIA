# 7. Command line and Python

Everything the interface computes is also available without it. Parts are read from `library/`
unless `--library DIR` is given.

## Commands

| Command | What it does |
|---|---|
| `sequoia [SETUP]` | start the interface, optionally with a setup file |
| `sequoia run SETUP` | print the link table, detector readouts and, for photon experiments, the photon rates |
| `sequoia run SETUP --export-run DIR` | also write a run folder (setup, library parts, data, `run.json`) that reruns on its own |
| `sequoia run SETUP --engine mc --duration 10 --seed 1 [--tags out.npz]` | Monte Carlo time tags (`--schmidt K` for thermal pulse statistics), compared with the rate engine |
| `sequoia run SETUP --engine gaussian [--gain-scale 10]` | Gaussian multimode statistics |
| `sequoia analyze-tags FILE --setup SETUP [--rep-rate HZ \| --cw]` | analyse a recorded `.npz` or `channel,time_s` CSV tag file |
| `sequoia chsh SETUP --a PARAM --b PARAM --a-values A,A' --b-values B,B' [--time T]` | CHSH forecast |
| `sequoia fock FILE [--input 1,1,0] [--shots N] [--backend native\|perceval]` | photon-number statistics of a circuit or a drawn setup |

Prefix each with `uv run` when you use uv. `sequoia COMMAND --help` lists every option.

### Example: a photon-pair setup

```bash
uv run sequoia run setups/hbt_heralded.yaml
```

prints the classical link table, then a *Photon rates* section: per tagger channel the singles,
pair and background counts; coincidence rates for every channel pair; the analyses listed under
`analyses:` in the setup (`coincidences`, `heralded_g2`, `g2`, `histogram`); and rate diagnostics
such as `pump_leakage`, `delay_aliasing` or `coincidence_outside_window`.

## Example setups

Besides the templates, `setups/` holds example files:

| File | What it shows |
|---|---|
| `setups/laser_fiber_coupling.yaml` | laser, telescope, mirrors, fiber coupler, SMF: coupling efficiency |
| `setups/mzi.yaml` | Mach-Zehnder fringes and coherence-limited visibility |
| `setups/hbt_heralded.yaml` | type-II PPKTP, heralded HBT: singles, CAR, heralded g2(0) |
| `setups/hom.yaml` | HOM dip against delay |
| `setups/bell_test.yaml` | polarization correlations and CHSH |
| `setups/literature/*.yaml` | 13 experiments from the literature used as checks ([LITERATURE_TESTS.md](../LITERATURE_TESTS.md)) |

## Setup files

A setup is a YAML file with `instances` (parts placed on the grid), `links`, optional `probes`,
`analyses` and `measurement`:

```yaml
name: Laser to fiber coupling
instances:
  - {id: laser, part: sources/laser_780_cw, position: [0, 0]}
  - {id: launch, part: fiber/coupler_f11mm, position: [20, 0]}
links:
  - {id: s5, kind: free_space, from: m2.out, to: launch.in, length: 100 mm}
  - {id: f1, kind: fiber, from: launch.out, to: recv.in, fiber: fiber/smf_780, length: 2 m}
probes:
  - {id: fiber_power, part: probes/power_meter, link: f1}
```

`settings:` on an instance sets lab settings (angles, temperatures), `overrides:` replaces library
values for that instance.

## Python

```python
import sequoia.components.builtin
from sequoia.library.store import Library
from sequoia.setup.io import load_setup
from sequoia.engines.rates import simulate_rates

library = Library("library")
setup = load_setup("setups/hbt_heralded.yaml")
result = simulate_rates(setup, library)
result.analyses["herald_a"]["car"], result.channels["tagger.ch1"]["singles_hz"]
```

Other entry points:

| Module | Use |
|---|---|
| `sequoia.engines.classical.simulate` | classical propagation only |
| `sequoia.engines.gaussian.simulate_gaussian` | Gaussian multimode statistics |
| `sequoia.analysis.metrics` | CAR, CHSH S, tomography settings, maximum-likelihood density matrix |
| `sequoia.analysis.chsh.run_chsh` | CHSH forecast |
| `sequoia.analysis.sweep`, `.optimize`, `.budget` | sweeps, optimizer, ideal-parts budget ([Sweeps](analyses/sweeps.md)) |
| `sequoia.analysis.measured`, `.fitting` | measured data and fits ([Compare](analyses/compare.md)) |
| `sequoia.library.calibration` | calibration records and uncertainty propagation |
