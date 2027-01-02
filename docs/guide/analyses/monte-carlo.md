# Monte Carlo time tags

![Monte Carlo tab on the heralded HBT template](../../img/guide/tool_montecarlo.png)

Run > Monte Carlo time tags... or the **Monte Carlo** tab. It simulates the stream of time tags a
time tagger would record, event by event, and analyses it with the setup's analyses. The results
are listed next to the Rate counts values with z = (Monte Carlo − rate engine) / σ, where σ is
the Poisson counting error of the simulated record.

## Settings

| Setting | Meaning |
|---|---|
| Duration | simulated acquisition time |
| Seed | random seed; *random* gives a new record each run, a number repeats it |
| Pairs per pulse, K | *Poisson* for Poissonian pair numbers, or a Schmidt number K ≥ 1 for thermal (negative-binomial) statistics of K modes in pulsed sources |
| freeze centres from last search | reuse the coincidence-peak centres found in the previous run, for a confirmatory analysis |

*Save tags...* writes the record (`.npz`) so it can be analysed again, for example with
`sequoia analyze-tags`. *Plan acquisition* estimates the time needed for a target uncertainty.

## What is included

The pair detection patterns and delays come from the same pair amplitudes as the rate engine,
so interference and polarization correlations are included. On top of that the Monte Carlo adds
Poisson emission, dark counts, pump leakage, afterpulsing, jitter with an exponential tail, and
detector and tagger dead times.

## How to read it

- At low rates |z| should stay below about 3. A larger z points to a model difference, not an
  error: for example the rate engine treats dead times of different detectors as independent.
- The rate engine's singles are detected photons; the Monte Carlo counts clicks. It is lower by the
  rate of pairs with both photons on one detector (a few percent for a leaky PBS, about 10 % in a
  HOM dip). The comparison table takes this into account.
- Thermal bunching of CW sources on the coherence-time scale is not simulated (the rate engine
  includes it, so the heralded g2 can differ slightly).
- A CAR with zero true and zero accidental coincidences is reported as undefined (NaN).

## Recorded data

The same analysis runs on measured tag files: `sequoia analyze-tags FILE --setup SETUP` reads a
`.npz` file or a `channel,time_s` CSV. Files without a pulse clock need `--rep-rate HZ` (pulsed) or
`--cw`; otherwise the accidentals use the CW singles product and a note says so.

Command line: `sequoia run SETUP --engine mc --duration 10 --seed 1 [--tags out.npz]`.
