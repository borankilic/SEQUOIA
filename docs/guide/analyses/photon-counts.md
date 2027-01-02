# Photon counts (Fock backend)

![Photon counts on the Fock-state HOM template](../../img/guide/tool_photon_counts.png)

Run > Photon counts... or the **Photon counts** tab. It computes the photon-number statistics of
the drawn circuit: which output states occur, how often each detector pattern clicks, and
heralded (conditional) distributions.

## Steps

1. **Import from setup** finds the photon inputs:
   - `FockSource` parts: exactly N photons per pulse, with a distinguishability tag;
   - SPDC and entangled-pair sources: thermal pair-number statistics with mean μ pairs per window
     from the pump power, and Schmidt number K.
   *Components and inputs* lists what was found.
2. Choose the detectors (*Setup detectors* uses the setup's SPAD and SNSPD models, with efficiency
   and dark clicks per window), the duration, the maximum number of pairs, the engine (*Native*,
   or *Perceval* if installed) and the number of samples.
3. **Run**.

The circuit is built from the drawn beam splitters, wave plates, phase shifters, PBSs, fibers and
filters. Path length adds a phase 2π·OPL/λ (OPL is the optical path length).

## Results

| Tab | Content |
|---|---|
| Output states | probability per window of each output state, the potential click rate (no dead time), expected counts in the duration and the binomial σ |
| Detector clicks | click patterns of the threshold detectors |
| Marginals | photon-number distribution per detector |
| Conditional | distributions given a condition (typed, e.g. `spad_1=1`, or a named condition of the measurement definition) with its success probability |
| Samples | sampled events |
| Plot | the chosen distribution as a bar chart |
| Notes | the approximations used, and the omitted weight when inputs were truncated |

In the example two single photons meet on a 50:50 beam splitter, where they leave together (HOM
bunching), pass a phase shifter in one arm and are recombined on a second 50:50 splitter. The
probability that both detectors see a photon is cos²φ of the phase φ: 1 at 0°, 0 at 90°. The
template has φ = 0, and the table shows the detector pattern |1,1⟩ with probability 0.30 = 0.55²:
each SPAD detects an 810 nm photon with efficiency 0.55. Set a source's *Distinguishability tag* to make the
photons distinguishable and the fringe loses its full contrast.

**Extract to circuit editor** converts the drawn circuit into editable circuit elements. Circuits
can be saved, opened, and imported from the Perceval GUI (version 2 JSON).

## Limits

Timing, spectral shape and dead time are not modelled: rates are potential clicks before dead
time, and a diagnostic appears when click rate × dead time is large. For a HOM delay scan use
[Rate counts](rate-counts.md) and [Sweeps](sweeps.md). More detail: [FOCK.md](../../FOCK.md).

Command line: `sequoia fock FILE [--input 1,1,0] [--shots N] [--backend native|perceval]`.
