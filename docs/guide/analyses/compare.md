# Compare with measured data

![A measured HOM scan fitted with a Gaussian dip](../../img/guide/tool_compare.png)

The **Compare** tab loads measured data, fits a model to it or compares it with a sweep of the
drawn setup, and exports the result. The file itself is never changed.

## Loading data

*Load data...* reads a CSV, TSV or XLSX file. Map the columns:

- **x** and **y** with their units. Units in headers such as `delay (ps)` are read automatically.
- **y uncertainty** (optional), **y kind** (counts, rate or other).
- an **acquisition time**, as a column or one value for all rows; it turns a rate into counts for
  Poisson weights.
- a **background** (sideband) column; *subtract background column* makes a derived curve. The
  background is the mean of the given number of sideband windows, so its variance B/n is added.

Rows with missing values are dropped and listed. The preview shows the first rows.

## Models

| Fit | Parameters | Notes |
|---|---|---|
| Polarization fringe | amplitude, phase, offset; visibility = amplitude / offset | cos 2x for a polarizer angle, cos 4x for a half-wave-plate angle |
| Coincidence peak | centre, width (Gaussian σ), background, area (+ exponential tail) | x must be a time |
| HOM dip (Gaussian or sinc) | delay offset, visibility, width, baseline | x is a time or a stage length |
| Singles vs pump | brightness, efficiency, dark counts | brightness and efficiency are reported as not separable |
| Compare with a SEQUOIA sweep | an optional loss-budget scale factor | sweeps the drawn setup at the x values of the data |

Weights: the given uncertainties; otherwise Poisson weights from counts (or a rate and its
acquisition time), using the model's expected counts and iterated to the maximum-likelihood fit;
otherwise an unweighted fit with a warning (then errors come from the scatter and χ² is not a
test).

## Results

- The plot shows data, model and residuals in units of σ.
- **Parameters**: each value with its standard error and a status: fitted, fixed, derived or
  **not identifiable**. A fit is flagged when only a combination of parameters is constrained,
  when a standard error exceeds its value, or when two parameters correlate with |r| > 0.95.
- **Correlation**: the correlation matrix of the fitted parameters.
- **Notes & provenance**: the file hash, mapping, dropped rows and derived operations.

To hold a parameter at an independently calibrated value, type `name=value` (in data units) in the
fixed-parameters field.

The example fits a simulated HOM scan (41 points, Poisson noise) and finds a visibility of
0.810 ± 0.006 and a width of 245 ± 3 ps, with χ²/dof = 0.89.

**Export...** writes the data, model and residuals (CSV) and a JSON record of the fit.

From Python: `sequoia.analysis.measured` (`load_measured`, `compare`, `compare_sweep`) and
`sequoia.analysis.fitting` (`fit`, `fringe`, `peak`, `hom_dip`, `scale_model`, `singles`).
