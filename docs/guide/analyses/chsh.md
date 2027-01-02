# CHSH forecast

![CHSH forecast on the Bell-test template](../../img/guide/tool_chsh.png)

The **CHSH** tab forecasts a Bell test with the count-rate calculation. It runs the setup at the
four pairs of analyser settings and computes

E(a, b) = (C++ + C−− − C+− − C−+) / (C++ + C−− + C+− + C−+),

S = E(a, b) − E(a, b′) + E(a′, b) + E(a′, b′),

where C+− is the coincidence rate between the transmitted (+) output of arm a and the reflected
(−) output of arm b. Local models give |S| ≤ 2; quantum mechanics allows up to 2√2 ≈ 2.83.

## Steps

1. **Arm a / Arm b analyser parameter**: the setting that rotates each analyser, for example
   `settings:hwp_a.angle`. The values are those of the parameter: a half-wave plate at angle h in
   front of a PBS analyses linear polarization at 2h. For the standard settings 0°, 45°, 22.5° and
   67.5° of the polarizer, the plate angles are a = 0°, a′ = 22.5°, b = 11.25°, b′ = 33.75°.
2. **Coincidence analyses**: map the four analyses (in the template `tt`, `tr`, `rt`, `rr`) to
   a+b+, a+b−, a−b+, a−b−.
3. Choose raw coincidences or accidental-subtracted ones, the time per setting pair and the
   number of sideband windows for the accidental estimate.
4. **Forecast CHSH**.

## Results

- S raw and accidental-subtracted, and the anticipated counting σ for the chosen time per setting
  pair (four pairs in total).
- E for the four setting pairs and a table of predicted counts.
- |S| − 2 in units of σ: how clearly the forecast would exceed the local bound.
- *Plan acquisition* finds the time needed for a target σ(S). *Export plan...* writes the labelled
  acquisition plan.

The example forecasts S = 2.744 with σ = 0.002 for 10 s per setting pair.

## Assumptions

Coincidences are post-selected on two detections (the fair-sampling assumption). A forecast is
not a measured rejection of local models. For the two-photon state itself, use the joint view of
[Polarization](beam.md#polarization).

Command line: `sequoia chsh setups/bell_test.yaml --a settings:hwp_a.angle --b
settings:hwp_b.angle --a-values 0,22.5 --b-values 11.25,33.75 [--time 10]`.
