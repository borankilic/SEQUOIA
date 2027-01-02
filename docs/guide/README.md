# SEQUOIA user guide

SEQUOIA simulates quantum-optics lab setups. You draw a setup from a library of characterized
parts, and SEQUOIA computes what the light does on every link and what the detectors will count.
This guide explains how to install the program, build a setup and read each analysis.

The same pages are collected in one PDF: [SEQUOIA_User_Guide.pdf](../SEQUOIA_User_Guide.pdf).

## Contents

1. [Installation](01-installation.md): Python, uv, the repository, first start, common problems
2. [First steps](02-first-steps.md): the start screen, templates and the main window
3. [Building a setup](03-building-a-setup.md): parts, links, the inspector, hover help, the
   measurement definition, saving
4. [Parts and the library](04-parts-and-library.md): part files, units, provenance, the Library
   Manager, calibration records
5. [Results, tasks and availability notes](05-results.md): how the results panel is organised
6. Analyses, one page per tool
   - [Build check: Diagnostics, Links, Readouts & probes](analyses/build-check.md)
   - [Beam tools: Caustic, Budget, Spectra, Polarization](analyses/beam.md)
   - [Rate counts and Histograms](analyses/rate-counts.md)
   - [Gaussian multimode statistics](analyses/gaussian.md)
   - [Monte Carlo time tags](analyses/monte-carlo.md)
   - [Photon counts (Fock backend)](analyses/photon-counts.md)
   - [CHSH forecast](analyses/chsh.md)
   - [Sweeps, optimizer and ideal-parts budget](analyses/sweeps.md)
   - [Compare with measured data](analyses/compare.md)
7. [Command line and Python](07-command-line.md)
8. [Models and limits](08-models-and-limits.md): what each engine includes and leaves out

## Abbreviations used in the guide

| Abbreviation | Meaning |
|---|---|
| SPDC | spontaneous parametric down-conversion: a pump photon splits into a signal and an idler photon in a nonlinear crystal |
| PPKTP | periodically poled potassium titanyl phosphate, the crystal used in the examples |
| SPAD, SNSPD | single-photon avalanche diode, superconducting nanowire single-photon detector |
| PBS | polarizing beam splitter |
| HWP, QWP | half-wave plate, quarter-wave plate |
| SM, PM, MM | single-mode, polarization-maintaining and multimode fiber |
| CAR | coincidence-to-accidental ratio: true coincidences divided by chance coincidences |
| g2(0) | second-order correlation at zero delay; near 0 for single photons, 1 for laser light |
| HBT | Hanbury Brown and Twiss test: one beam on a 50:50 splitter with a detector on each output |
| HOM | Hong-Ou-Mandel interference: two identical photons on a 50:50 splitter leave together |
| CHSH | the Clauser-Horne-Shimony-Holt form of the Bell inequality, with the parameter S |
| DOP | degree of polarization |
| M² | beam quality factor; 1 for an ideal Gaussian beam |
