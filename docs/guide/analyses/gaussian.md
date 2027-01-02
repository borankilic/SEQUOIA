# Gaussian multimode statistics

![Gaussian tab on the heralded HBT template](../../img/guide/tool_gaussian.png)

Run > Gaussian multimode statistics... or the **Gaussian** tab. *Run Gaussian engine* computes the
exact photon-number statistics of the pair sources at the detectors, including high pump power,
where several pairs in one time window matter. With *sweep pump power* checked it repeats the
calculation over a range of pump powers and plots CAR and heralded g2(0) against the pump.

## What it does

The pair amplitude of each source is split into independent two-mode squeezers (its Schmidt
modes; for CW sources one small problem per frequency pair). Detector efficiency and the optical
paths of the rate engine act as loss and linear optics. Click probabilities, coincidences,
heralded g2(0) and photon-number distributions then follow from the Gaussian generating function.

*pump ×* multiplies the pump power: the pair gain and the pump leakage scale with it, dark counts
do not. *List sources* shows the time window and Schmidt number of each source; the pump factor
can be set per source.

## How to read it

- Statistics are per window: one pulse for pulsed sources, and 1/Δν (the frequency spacing of the
  pair source's spectral grid) for CW sources. Coincidences are clicks in the same window, so CAR
  and g2(0) depend on that window.
- At low gain it agrees with Rate counts (coincidence rates within 0.5 % for the HBT, Bell and HOM
  templates).
- At higher pump power CAR falls as 1/(pairs per window) and the heralded g2(0) rises: the
  multi-pair contamination that keeps these experiments at low pump power.
- Photon-number distributions report the retained probability and the tail above the cutoff; a
  warning appears when the calculation did not converge.

## Limits

- No dead time and no timing jitter (use [Monte Carlo](monte-carlo.md) for those).
- All sources must share one time window (the same repetition rate, or the same CW bandwidth);
  otherwise the engine stops with an error.
- Sources whose signal and idler leave through the same port are not supported.
- No extra packages are needed; `thewalrus` is used only in the tests as an independent check.

Command line: `sequoia run SETUP --engine gaussian [--gain-scale 10]`.
