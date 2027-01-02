# 4. Parts and the library

## What a part is

A part is a folder in `library/` with a `part.yaml` file and, where needed, CSV curves. Example,
`library/filters/bp_810_3nm/part.yaml`:

```yaml
type: SpectralFilter
manufacturer: generic
model: 810 nm band-pass filter, 3 nm FWHM, OD 5 blocking
description: Typical-class thin-film band-pass; shifts to shorter wavelengths with angle.
params:
  damage_threshold_cw: 500.0
  transmission:
    curve: transmission.csv
    x: wavelength (nm)
    y: transmission (1)
    provenance: {source: model, note: 'typical class value, not a specific catalogue item'}
```

Every value can carry its **provenance**: where it comes from (`datasheet`, `measured`, `model`
or `ideal-default`), the date, who entered it, a reference and a note.

The shipped library has a generic part for every type, with ideal or typical-class values and no
vendor numbers. Replace them with the parts of your lab before trusting absolute numbers.

## Component types

| Category | Types |
|---|---|
| Sources | `Laser` (CW or pulsed), `FockSource` (exactly N photons per pulse) |
| Nonlinear | `SPDCCrystal`, `EntangledPairSource` |
| Free-space optics | `Lens`, `Objective`, `Mirror`, `BeamSplitter`, `DichroicMirror`, `Iris`, `BeamDump` |
| Polarization | `WavePlate`, `Polarizer`, `PBS`, `PhaseShifter`, `FiberPaddleController` |
| Filters | `SpectralFilter`, `NDFilter` |
| Fiber | `OpticalFiber`, `FiberCoupler` (free space into fiber), `FiberCollimator` (fiber into free space), `FiberBeamSplitter` |
| Detectors | `SPAD`, `SNSPD`, `Photodiode` |
| Electronics | `TimeTagger` |
| Probes | `PowerMeter`, `BeamProfiler`, `Polarimeter`, `Spectrometer` |

## Units

Every physical value is written with its unit (`810 nm`, `10 mW`, `45 deg`, `25 degC`,
`100 Hz`, `3.9 pm/V`) and is checked for the right dimension; the error message names the field.
A bare number is accepted only for dimensionless values (extinction ratio, split ratio, optical
density, retardance in waves, visibility) and a bare `0` for an angle. `25 mW` for a temperature,
`45 mm` for an angle or `-300 degC` are rejected.

**`brightness`** on `SPDCCrystal` and `EntangledPairSource` is the pair rate in pairs/s per mW of
pump **emitted into the collection modes, before any loss** (filters, fiber coupling, detector
efficiency). It is not a detected coincidence rate; entering a measured coincidence rate there
counts the losses twice. When given, it replaces the rate SPDCCrystal computes, which is uncertain
by a factor of about 0.4 to 2 (see [Models and limits](08-models-and-limits.md)).

## Quality properties that are modelled

| Property | Parts | Effect |
|---|---|---|
| `wavefront_error` (RMS waves at 633 nm) | lenses, mirrors, splitters, plates, filters, couplers | raises the beam's M², so focusing and fiber coupling get worse |
| `damage_threshold_cw` (W/cm²), `damage_threshold_pulsed` (J/cm²) | same optics | warning at 50 % and when exceeded, from the beam size on the part |
| `clear_aperture` | lenses, mirrors, couplers, iris | clipping loss and a warning |
| `focal_length_curve` | lenses | chromatic focal shift (N-BK7 or fused-silica Sellmeier curve for singlets) |
| `order`, `retardance_error` | wave plates | multi-order plates are much more sensitive to wavelength; as-built tolerance such as λ/300 |
| `beat_length`, `polarization_extinction_db` | PM fibers | the fiber acts as a long retarder with polarization crosstalk |
| `transmission`, `reflectance`, ... curves | filters, mirrors, splitters | full spectral dependence; `angle_of_incidence` shifts filter edges to shorter wavelengths |

A splitter whose transmitted and reflected fractions add up to more than 1 is rejected.

## The Library Manager

**File > Library Manager...** (Ctrl+Shift+L) browses and edits the library.

![Library Manager](../img/guide/library_manager.png)

- **New..., Duplicate..., Rename..., Delete** manage parts. The form of each part is generated
  from the schema of its type, with hover help for every parameter.
- A curve can be imported from a CSV or XLSX file or typed into a table. The importer converts %,
  OD, dB and responsivity into SI curves.
- **provenance...** next to a value records its source, date, author, reference and note.
- Datasheets (PDF) can be attached to a part.
- **reset** returns a value to the type's default. **Save** writes the part; it appears in the
  Parts panel at once.

**File > Open Library...** switches to another library folder. By default SEQUOIA uses
`./library`, or a `library/` folder next to the setup file or in one of its parents; on the
command line `--library DIR` overrides it.

## Calibration records

A part folder may hold a `calibration.yaml` next to `part.yaml`: measured values kept apart from
the nominal ones.

```yaml
records:
  - {id: od_2026_10, parameter: optical_density, value: 1.05, std: 0.02, date: 2026-10-01,
     method: power ratio at 633 nm, local_id: ND-17, measured_by: BK}
```

Each record names the `parameter`, a `value` with `std` or a `curve` CSV (a third column is the
per-point std; `covariance` names an n × n CSV), and optionally `date`, `conditions`, `local_id`,
`measured_by`, `method`, `validity` and `note`. A record replaces the nominal value only when it
ranks higher (measured > vendor nominal or datasheet > model > ideal default); the newest record
of the highest rank wins. The Library Manager shows the records read-only, with the part
fingerprint (a hash of the part's files).

From Python:

- `sequoia.library.calibration.placeholder_report(setup, library)` lists which critical values of
  a setup are measured, vendor nominal, model, ideal default, untraced or a setup override.
- `propagate_uncertainty(setup, library, "probe:pm.power_W", ["nd.optical_density"], n=200,
  seed=1)` draws the declared calibration uncertainties and returns the spread of the result and
  the contribution of each parameter. Counting noise is not included.

## Regenerating the generic parts

`scripts/make_catalog.py` regenerates the typical-class parts (filters, lenses, mirrors, wave
plates, polarizers, fibers, detectors, lasers) with the quality properties above.
