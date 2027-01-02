# Rate counts and Histograms

These tools use the count-rate calculation (the rate engine): pair sources are pushed through the
same optical network as the classical light, then through the detector, dead-time, jitter and
coincidence-window models. It needs single-photon detectors (SPAD or SNSPD) cabled to a time
tagger, and analyses that name the tagger channels (see
[Analyses](../03-building-a-setup.md#analyses)).

## Rate counts

![Rate counts on the heralded HBT template](../../img/guide/tool_rate_counts.png)

The tab has three parts, from top to bottom.

**Key metrics.** Each row gives a value, the analysis it comes from and its definition with the
denominator:

| Metric | Definition | Good values |
|---|---|---|
| CAR | true coincidences / accidental coincidences in the window | high; falls as 1/pump power |
| Heralding efficiency | true coincidences / singles of the herald channel | the total transmission and detection of the heralded arm |
| Heralded g2(0) | triple coincidences × herald singles / (double coincidences A × double coincidences B) | near 0 for a single-photon source |
| g2(0) | coincidences / (singles A × singles B × window) | 1 for laser light, 2 for thermal light |
| Two-photon interference visibility | 1 − C / C_distinguishable | 1 for a perfect HOM dip, 0 for no interference |
| Polarization correlation E | (C++ − C+− − C−+ + C−−) / sum | ±1 for perfect correlation; shown when four analyses form a 2 × 2 set |

An undefined value says why, for example "undefined: no accidental estimate".

**Per detector channel:**

| Column | Meaning |
|---|---|
| Potential clicks | detected photons plus dark counts per second, before dead time |
| Recorded singles | clicks per second after dead time (detector, then tagger channel) |
| of which pairs / background | the part from pair photons, and from dark counts, leakage and afterpulses |
| Dead-time survival | recorded / potential clicks |
| Dead time, Delay | the detector dead time and the channel delay |

**Per analysis:** true, accidental and total coincidence rates, the window and centre used, and
the derived metrics above.

**How this is computed** opens the model description and the caveats of the last run.

The model is first order in the pair rate: multi-pair events enter only through the accidental
coincidences of uncorrelated singles. Dead time is non-paralyzable (detector, then tagger), and
the jitter is Gaussian. At high pump power use [Gaussian](gaussian.md); to check dead-time and
timing effects use [Monte Carlo](monte-carlo.md).

## Histograms

![Histogram of the g2 analysis on the heralded HBT template](../../img/guide/tool_histograms.png)

The arrival-time difference between two tagger channels, for an analysis of kind g2 or histogram.

- A peak at zero delay comes from photons created together. Its width is set by the detector
  jitter and the coherence time of the photons.
- The flat floor is the accidental coincidences. The peak height over the floor relates to the
  CAR; the tool prints the peak value of g2.
- A peak away from zero means the channel delays differ (cables or path lengths).

The example shows the unheralded g2 between detectors A and B of the HBT template. The peak of
about 3.9 is not thermal bunching (the photons' coherence time of a few ps is far below the 100 ps
bins, which gives a g2 near 1). It comes from idler photons that leak through the real PBS into
the signal arm: such a pair can split at the 50:50 splitter and click A and B together. With an
ideal PBS the peak falls to 1.005.
