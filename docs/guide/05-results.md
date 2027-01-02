# 5. Results, tasks and availability notes

SEQUOIA answers two questions about a setup: what the light looks like at every point (power,
beam, polarization, spectrum), and what the detectors will count. The results panel at the bottom
of the window holds the tools that answer them.

## Tasks

The list on the left of the results panel groups the tools by what you are trying to do. Pick a
task there, in View > Task, or through **Start with a task** on the start screen. The task is
remembered between sessions.

| Task | Tools | Default engine |
|---|---|---|
| Build check | Diagnostics, Links, Readouts & probes | beam propagation and count-rate calculation, after every edit |
| Beam & alignment | Caustic, Budget, Spectra, Polarization | classical propagation |
| Source characterisation | Rate counts, Histograms, Gaussian, Monte Carlo | count-rate calculation; Gaussian and Monte Carlo as checks |
| Two-photon interference | Rate counts, Photon counts, Sweeps | count-rate calculation (delay-dependent) |
| Polarization correlations / CHSH | CHSH, Polarization (joint view) | count-rate calculation at the four setting pairs |
| Photon-number / heralding | Photon counts | Fock backend through the setup's detectors |
| Compare & export | Compare, Sweeps | fits of measured data, sweeps of the setup |
| All tools (advanced) | every tool as a tab | - |

Each task starts with a short recipe: what to do, the default engine and its assumptions. The
tools are the same widgets in every task, so settings and results carry over when you switch.
In *All tools*, tabs that do not fit go into a **More** menu at the right.

The line under the results panel says what the current tool shows. Each engine tool also prints
its model (what is included and what is left out) and the approximations reported by its last
run.

## Availability notes

Some tools need something the setup does not have. A tool that cannot give a meaningful result
shows a grey **Not available** note; a tool that works with a caveat shows an amber **Limited**
note. Both say why and what to add.

![Not available note in Rate counts on the Malus's-law template](../img/guide/banner_not_available.png)

The same status is shown next to the tool's tab and next to the task in the task list: a hollow
dot for Not available, an amber dot for Limited. Hover the tab for the reason. Examples:

| Setup | Tool | Note |
|---|---|---|
| only photodiodes (Malus's law) | Rate counts, Histograms, Monte Carlo | Not available: needs single-photon detectors |
| detectors not cabled to a time tagger | Rate counts | Limited: singles only, no coincidences, CAR or g2(0) |
| only one detector on the tagger | Rate counts, Histograms | no coincidences |
| no photon-pair source | Rate counts, Histograms | Limited: only dark counts and leakage; CAR and g2(0) undefined |
| all-fiber setup | Caustic | Not available: the beam size in a fiber is fixed by the fiber mode |
| only an entangled-pair source | Caustic | Not available: photon pairs have no classical beam envelope |
| no wave plate, polarizer or PBS | Polarization | Limited: every link shows the state the source emits |
| a Fock-state source | Rate counts, Monte Carlo | Limited: Fock light is treated as Poisson or background light; use Photon counts |
| no light source | most tools | every result stays zero |

## The tools

Each tool has its own page:

| Tool | Page | Question it answers |
|---|---|---|
| Diagnostics, Links, Readouts & probes | [Build check](analyses/build-check.md) | Is the setup complete, and where does the light go? |
| Caustic, Budget, Spectra, Polarization | [Beam tools](analyses/beam.md) | Where does the beam focus, where is light lost, what is its spectrum and polarization? |
| Rate counts, Histograms | [Rate counts](analyses/rate-counts.md) | What do the detectors count: singles, coincidences, CAR, heralding, g2(0), visibility? |
| Gaussian | [Gaussian](analyses/gaussian.md) | What happens at high pump power, when several pairs are created at once? |
| Monte Carlo | [Monte Carlo](analyses/monte-carlo.md) | What does a real time-tag record look like, with jitter and dead time? |
| Photon counts | [Photon counts](analyses/photon-counts.md) | What are the photon-number statistics of the circuit? |
| CHSH | [CHSH](analyses/chsh.md) | What S value will a Bell test give, and how long must it run? |
| Sweeps | [Sweeps](analyses/sweeps.md) | How does a result change with one or two settings, and which setting is best? |
| Compare | [Compare](analyses/compare.md) | How do measured data compare with a fit or with the simulated setup? |

## Baselines and exported runs

Engine tools have **Pin as baseline** and **Compare with baseline**: pin a result, change the
setup, and compare the new result with the pinned one. **Export run...** writes the inputs and
results of that tool's run to a folder.
