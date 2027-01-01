import html

GENERIC = {
    "wavefront_error": "RMS wavefront error of the optic, in waves at 633 nm. 0 is a perfect "
    "surface; λ/10 (0.1) is typical for standard optics, λ/20 for precision ones. Larger values "
    "raise the beam's M², which lowers fiber coupling and the smallest reachable focus.",
    "damage_threshold_cw": "Continuous-wave laser damage threshold in W/cm². Leave it unset if "
    "unknown. Only used to warn you when the beam intensity gets close to it.",
    "damage_threshold_pulsed": "Pulsed laser damage threshold (fluence) in J/cm² for the pulse "
    "length of your source, often 0.5–10 J/cm² for ns pulses. Only used for warnings.",
    "transmission": "Fraction of the power that passes through (0–1), either one number or a "
    "curve versus wavelength. 1 is lossless; AR-coated optics are typically 0.99–0.995. Every "
    "power and photon rate downstream is scaled by it.",
    "reflectance": "Fraction of the power reflected (0–1), either one number or a curve versus "
    "wavelength. The rest is transmitted or absorbed.",
    "absorption": "Fraction of the power lost inside the optic (0–1). Usually close to 0 for "
    "dielectric optics; it is subtracted from both outputs.",
    "transmittance": "Fraction of the power transmitted (0–1), a number or a curve versus "
    "wavelength.",
    "clear_aperture": "Diameter of the usable aperture. A beam larger than this is clipped and "
    "loses power at its edges. Leave unset for no limit; a 1-inch optic has about 22 mm.",
    "focal_length": "Focal length of the lens, e.g. 50 mm. Positive values focus, negative "
    "values diverge. Sets where the beam focuses and the focused waist (w₀ ≈ λf / πw).",
    "angle_of_incidence": "Angle between the incoming beam and the surface normal, in degrees. "
    "0° is normal incidence; 45° is the usual fold-mirror angle.",
    "polarization_angle": "Direction of the emitted linear polarization, measured from "
    "horizontal: 0° = H, 90° = V, 45° = diagonal.",
    "angle": "Rotation angle of the optic's axis, measured from horizontal in degrees. Rotate "
    "it to change how polarization is analysed or transformed.",
    "wavelength": "Vacuum wavelength of the emitted light, e.g. 810 nm.",
    "power": "Optical output power, e.g. 10 mW.",
    "repetition_rate": "Pulse repetition rate, e.g. 80 MHz for a mode-locked Ti:sapphire. "
    "Leave unset for continuous-wave (CW) light. Sets the pulse clock used for coincidence "
    "accidentals.",
    "pulse_width": "Pulse duration (FWHM), e.g. 100 fs or 1 ps. Only used for pulsed light; "
    "sets the spectral bandwidth and the time spread of each pulse.",
    "waist_radius": "1/e² radius of the beam at its waist (focus), e.g. 0.5 mm. Give either "
    "this or the divergence; together with the wavelength and M² it fixes the whole Gaussian "
    "beam.",
    "divergence": "Far-field half-angle divergence of the beam, e.g. 1 mrad. Alternative to the "
    "waist radius: θ = M² λ / (π w₀).",
    "m_squared": "Beam-quality factor M². 1 is a perfect Gaussian (TEM₀₀); diode lasers are "
    "often 1.1–2. Higher values focus worse and couple less into single-mode fiber.",
    "waist_offset": "Distance from the source output to the beam waist. 0 puts the waist at the "
    "output; positive values put it further downstream.",
    "efficiency": "Detection efficiency: probability that an arriving photon gives a click "
    "(0–1), a number or a curve versus wavelength. Si SPADs ≈ 0.6 at 700 nm, SNSPDs 0.8–0.95. "
    "Scales count and coincidence rates.",
    "dark_count_rate": "Clicks per second with no light, e.g. 100 Hz for a Si SPAD, below 1 Hz "
    "for an SNSPD. Adds background counts and accidental coincidences.",
    "dead_time": "Time after a click during which the device cannot register another one, e.g. "
    "22 ns for a Si SPAD. Causes saturation (count rate below the photon rate) at high flux.",
    "jitter_fwhm": "Timing jitter (FWHM) of the click time, e.g. 350 ps for a Si SPAD, 20–50 ps "
    "for an SNSPD. Broadens coincidence peaks; a coincidence window much wider than the jitter "
    "captures them all.",
    "jitter_tail_fraction": "Fraction of clicks (0–1) in the slow exponential tail of the "
    "timing response, typical of Si SPADs at red wavelengths. 0 = pure Gaussian jitter.",
    "jitter_tail_tau": "Decay time of the slow timing tail, e.g. 200 ps. Only used when the tail "
    "fraction is above 0.",
    "afterpulse_probability": "Probability (0–1) that a click triggers a spurious second click, "
    "e.g. 0.01 for a Si SPAD. Modelled as extra background counts.",
    "afterpulse_tau": "Typical delay of afterpulses after the real click. Kept with the part "
    "data; the rate model treats afterpulses as uniform background.",
    "active_diameter": "Diameter of the detector's light-sensitive area, e.g. 180 µm for a Si "
    "SPAD. In free-space mode, light falling outside it is lost.",
    "input": "How light reaches the detector: through a fiber (fiber-coupled, no clipping) or "
    "as a free-space beam (clipped by the active area). Changes the detector's input port type.",
    "signal_waist": "1/e² waist of the collected signal mode, e.g. 50 µm at the crystal centre. "
    "Sets which part of the emission is counted and how well it matches the coupler.",
    "idler_waist": "1/e² waist of the collected idler mode, e.g. 50 µm at the crystal centre.",
    "brightness": "Pair rate per pump power in pairs/s/mW, emitted into the collection modes "
    "before any filter, fiber or detector loss (not a detected rate). When given it overrides "
    "the computed rate; a bare number means pairs/s/mW.",
    "delay_window": "Longest signal–idler time delay the simulation can represent without "
    "wrap-around, e.g. 10 ns. It sets the frequency grid spacing Δν = 1/window; longer windows "
    "need more samples and memory.",
    "max_samples": "Upper limit on the frequency grid size, e.g. 20 000. Larger values are more "
    "accurate but use more memory and time; when it is hit the grid is coarsened and a warning "
    "tells you the resulting period.",
    "dnu": "Explicit frequency grid spacing Δν. Leave unset to use 1 / delay window. A smaller "
    "spacing resolves longer delays but needs more samples.",
    "phase": "Phase shift in degrees.",
    "design_wavelength": "Wavelength the plate was designed for, e.g. 810 nm. Away from it the "
    "retardance changes, which leaks light into the wrong polarization.",
    "numerical_aperture": "Numerical aperture NA = sin θ of the acceptance cone.",
    "effective_index": "Effective refractive index.",
    "position": "Where the probe looks along its link, measured from the link start, e.g. "
    "50 mm. Leave unset to measure at the end of the link. Only matters for free-space links.",
}

BY_TYPE = {
    "Laser": {
        "params.power": "Rated output power from the datasheet, e.g. 10 mW. Used unless you set "
        "an operating power or a drive current in the settings.",
        "settings.power": "Power you are running the laser at, e.g. 2 mW. Replaces the rated "
        "power; all downstream powers and photon rates scale with it.",
        "current": "Drive current of the laser diode, e.g. 40 mA. Used with the part's power vs "
        "current curve to compute the output power. Ignored if an operating power is set.",
        "power_vs_current": "Measured output power versus drive current (L–I curve). Lets you "
        "set the laser by current instead of power.",
        "linewidth": "Spectral linewidth (FWHM), as a wavelength (e.g. 1 pm) or frequency (e.g. "
        "1 MHz). Matters for interference visibility and filter transmission; CW diodes are "
        "MHz-wide, free-running Fabry–Perot diodes nm-wide.",
        "polarization_extinction_ratio": "Ratio of power in the intended polarization to the "
        "orthogonal one, e.g. 1000 (30 dB). Lower values leave some unpolarized light.",
        "pulse_shape": "Temporal pulse shape: Gaussian or sech², which fixes the time–bandwidth "
        "product (0.441 vs 0.315). Mode-locked Ti:sapphire lasers are close to sech².",
    },
    "FockSource": {
        "wavelength": "Wavelength of the emitted single photons, e.g. 810 nm.",
        "photons_per_pulse": "Exact number of photons in every pulse (a Fock state |n⟩), e.g. "
        "1 for an ideal single-photon source, 2 for a two-photon state.",
        "repetition_rate": "Rate at which pulses (Fock states) are emitted, e.g. 80 MHz. The "
        "photon rate is photons per pulse × repetition rate.",
        "pulse_width": "Duration (FWHM) of each photon's wave packet, e.g. 1 ps. Sets its "
        "spectral width and how well photons from two sources overlap in time (HOM).",
        "distinguishability_tag": "Integer label: photons from sources with the same tag are "
        "perfectly indistinguishable and interfere (HOM dip); different tags never interfere.",
    },
    "SPDCCrystal": {
        "material": "Nonlinear crystal material, e.g. KTP, BBO or LiNbO3. Its dispersion fixes "
        "the phase matching and the emitted spectrum.",
        "pm_type": "Phase-matching type, read as pump → signal idler polarizations with "
        "e = extraordinary and o = ordinary. Type-0 (e→ee): all parallel; Type-I (e→oo): "
        "both photons share a polarization; Type-II (e→eo): signal and idler orthogonal, "
        "as in ppKTP sources.",
        "length": "Crystal length along the beam, e.g. 10 mm. Longer crystals give more pairs "
        "and a narrower bandwidth (≈ 1/L).",
        "theta": "Angle between the pump and the crystal's optic axis, or 'auto' to solve for "
        "phase matching. 90° for non-critical (periodically poled) crystals.",
        "poling_period": "Period of the periodic poling for quasi-phase matching, e.g. 10 µm, or "
        "'auto' to compute it for the design wavelengths. Leave unset for bulk birefringent "
        "phase matching.",
        "design_temperature": "Temperature the poling period / phase matching is designed for, "
        "e.g. 25 °C.",
        "temperature": "Operating temperature of the crystal, e.g. 25 °C. Tuning it away from "
        "the design temperature shifts the signal and idler wavelengths (temperature tuning).",
        "d_eff": "Bulk nonlinear coefficient in pm/V, e.g. 3.9 pm/V for KTP d₂₄ at 405→810 nm. "
        "Do not pre-multiply by 2/π for periodic poling; it is applied automatically. Needed "
        "unless brightness is given.",
        "signal_wavelength": "Signal photon wavelength the crystal is set up for, e.g. 810 nm. "
        "The idler follows from energy conservation; unset means degenerate (2× pump).",
        "extraordinary_axis": "Lab axis (H or V) that the crystal's extraordinary polarization "
        "points along. Sets which output photon is H and which is V.",
        "pump_transmission": "Fraction of the pump (0–1) that leaves the crystal and continues "
        "downstream, a number or a curve. Block it with a long-pass filter before detectors.",
        "spectral_cutoff": "Part of the joint spectrum kept, as a fraction of its peak. 0.01 "
        "drops the sinc side lobes and loses about 2% of the pair rate; smaller is more exact "
        "but slower.",
        "integration_degree": "Number of quadrature points used along the crystal length, e.g. "
        "100. Higher is more accurate but slower; rarely needs changing.",
        "coherent_pumping": "When on, crystals pumped by the same laser emit coherently, so "
        "their pair amplitudes add with the pump phase (two-crystal or Sagnac entangled "
        "sources). Off treats this crystal as an independent source.",
        "spdcalc_counts_correction": "Multiply the pair rate by SPDCalc's counts correction "
        "(about 0.2 for ppKTP). Off by default because the uncorrected rate agrees better with "
        "an independent calculation.",
    },
    "EntangledPairSource": {
        "pair_rate": "Total emitted pair rate, e.g. 1 MHz, independent of pump power. Overrides "
        "the brightness when given.",
        "center_wavelength": "Central wavelength of the signal photon, e.g. 810 nm.",
        "idler_wavelength": "Central wavelength of the idler photon. Leave unset for degenerate "
        "pairs (same as the signal).",
        "bandwidth": "Spectral width (FWHM) of each photon, e.g. 0.5 nm. Narrower bandwidth "
        "means longer photons in time and a wider HOM dip.",
        "pump_bandwidth": "Spectral width (FWHM, as a wavelength) of the pump. Leave unset for a "
        "CW pump; set it for pulsed pumping, which gives frequency anticorrelation.",
        "repetition_rate": "Pump pulse repetition rate for a pulsed source, e.g. 80 MHz. Leave "
        "unset for CW.",
        "state": "Polarization Bell state emitted: Φ⁺ = (HH+VV)/√2, Φ⁻ = (HH−VV)/√2, "
        "Ψ⁺ = (HV+VH)/√2, Ψ⁻ = (HV−VH)/√2.",
        "visibility": "Entanglement visibility (0–1). 1 is a pure Bell state; below 1 mixes in "
        "white noise, lowering polarization-correlation fringes and the CHSH value.",
        "phase": "Extra relative phase between the two terms of the Bell state, e.g. 0 or "
        "3.14 rad. A phase of π turns Φ⁺ into Φ⁻.",
        "signal_waist": "1/e² waist of the signal output beam, e.g. 1 mm.",
        "idler_waist": "1/e² waist of the idler output beam, e.g. 1 mm.",
        "samples": "Upper limit on signal frequency grid points for CW pumping. Leave unset to "
        "use max samples.",
        "pump_power": "Pump power driving the source, e.g. 1 mW. Pair rate = brightness × pump "
        "power (unless a fixed pair rate is given).",
    },
    "Photodiode": {
        "responsivity": "Photocurrent per optical power in A/W, a number or a curve versus "
        "wavelength, e.g. 0.5 A/W for Si at 800 nm, ~1 A/W for InGaAs at 1550 nm.",
        "active_diameter": "Diameter of the photodiode's sensitive area, e.g. 1 mm.",
        "dark_current": "Current with no light, e.g. 1 nA. Added to the photocurrent and sets "
        "the smallest power you can measure.",
    },
    "SNSPD": {
        "polarization_extinction": "Ratio of efficiency for light polarized along the nanowire "
        "to light across it, e.g. 1.5. 1 means polarization-independent.",
        "polarization_axis": "Direction, from horizontal, of the polarization that is detected "
        "best.",
        "efficiency_vs_bias": "Measured efficiency versus wavelength and bias current. Used with "
        "the bias current setting.",
        "bias_current": "Bias current through the nanowire, e.g. 10 µA. With an efficiency-vs-"
        "bias surface it sets the efficiency; higher bias means higher efficiency but more dark "
        "counts.",
    },
    "SpectralFilter": {
        "transmission": "Transmission (0–1) versus wavelength. Defines the filter: band-pass, "
        "long-pass, short-pass or notch. Light outside the pass band is removed.",
        "effective_index": "Effective index of the filter coating, e.g. 2.0. Tilting the filter "
        "shifts its pass band to shorter wavelengths by a factor √(1 − sin²θ / n²).",
        "angle_of_incidence": "Tilt of the filter from normal incidence. Tilting shifts the pass "
        "band to shorter wavelengths (angle tuning).",
    },
    "NDFilter": {
        "optical_density": "Optical density OD, a number or a curve: transmission T = 10⁻ᴼᴰ. "
        "OD 1 passes 10%, OD 3 passes 0.1%. Use it to bring laser light down to single-photon "
        "levels.",
    },
    "Lens": {
        "focal_length_curve": "Focal length versus wavelength (chromatic focal shift). When "
        "given, it replaces the single focal length.",
    },
    "Objective": {
        "effective_focal_length": "Effective focal length of the objective, e.g. 2 mm for a "
        "100×. Shorter means a tighter focus.",
        "numerical_aperture": "Numerical aperture, e.g. 0.9 for an air objective. Sets the "
        "smallest focal spot (≈ λ / 2NA) and the light-collection cone.",
        "back_aperture": "Diameter of the entrance (back) aperture. A larger input beam than "
        "this is clipped; filling it gives the tightest focus.",
        "working_distance": "Distance from the front of the objective to the focus, e.g. 0.3 mm.",
    },
    "Mirror": {
        "reflectance": "Fraction of the power reflected (0–1), a number or a curve, e.g. 0.99 "
        "for a dielectric mirror, 0.97 for protected silver.",
        "radius_of_curvature": "Radius of curvature of a curved mirror; focuses like a lens "
        "with f = R/2. Leave unset for a flat mirror.",
    },
    "BeamSplitter": {
        "reflectance": "Fraction of the power sent to the reflected port (0–1), a number or a "
        "curve; 0.5 is a 50:50 splitter. Sets the HOM dip depth for non-50:50 splitters.",
        "reflectance_v": "Reflectance for V polarization if it differs from H (polarization-"
        "dependent splitter). Leave unset when both are equal.",
    },
    "DichroicMirror": {
        "transmittance": "Transmission (0–1) versus wavelength; the rest is reflected. Use it "
        "to separate pump from SPDC photons, or two colours.",
        "reflectance": "Reflectance (0–1) versus wavelength. Leave unset to use 1 − transmittance.",
    },
    "Iris": {
        "diameter": "Opening diameter of the iris, e.g. 2 mm. Clips the beam's outer part, "
        "lowering power; leave it large (∞) to have no effect.",
    },
    "WavePlate": {
        "retardance": "Phase delay between fast and slow axes, in waves: 0.5 for a half-wave "
        "plate (rotates linear polarization by 2× the angle), 0.25 for a quarter-wave plate "
        "(linear ↔ circular).",
        "retardance_curve": "Retardance versus wavelength (in waves), e.g. for achromatic "
        "plates. Replaces the single retardance when given.",
        "order": "Whole waves of extra retardance in a multi-order plate; 0 = zero-order. "
        "Higher orders are more sensitive to wavelength and temperature.",
        "retardance_error": "Manufacturing error of the retardance in waves, e.g. 0.0033 for "
        "a λ/300 tolerance. Causes slight polarization leakage.",
        "angle": "Angle of the plate's fast axis from horizontal. A half-wave plate at θ rotates "
        "linear polarization by 2θ; 22.5° turns H into diagonal.",
    },
    "PhaseShifter": {
        "phase": "Extra optical phase added, in degrees. Use it to scan an interferometer "
        "fringe or to set the phase of one polarization.",
        "axis": "Which polarization gets the phase: both (a plain path delay), only H or only V "
        "(a birefringent phase, e.g. turning Φ⁺ into Φ⁻ at 180°).",
    },
    "Polarizer": {
        "extinction_ratio": "Ratio of transmitted power for the pass versus the blocked "
        "polarization, e.g. 1000 for film, 10⁵ for Glan–Taylor. Sets how dark crossed "
        "polarizers get (Malus' law minimum).",
        "transmission": "Transmission (0–1) for light along the pass axis.",
        "angle": "Angle of the pass axis from horizontal. Transmitted power follows Malus' law, "
        "I = I₀ cos²(θ − θ_pol).",
    },
    "PBS": {
        "transmittance_p": "Fraction of p (horizontal) light transmitted, e.g. 0.95–0.99.",
        "transmittance_s": "Fraction of s (vertical) light transmitted; leakage of the wrong "
        "polarization, e.g. 0.001. Lower is a better splitter.",
        "reflectance_s": "Fraction of s (vertical) light reflected, e.g. 0.99.",
        "reflectance_p": "Fraction of p (horizontal) light reflected; leakage, e.g. 0.05.",
        "angle": "Rotation of the PBS about the beam, from horizontal. 0° transmits H and "
        "reflects V; 45° splits diagonal from antidiagonal.",
    },
    "FiberPaddleController": {
        "loops": "Number of fiber loops on each paddle, e.g. 1, 2, 1. Retardance grows with "
        "the number of loops and falls with wavelength and loop diameter; the classic "
        "λ/4–λ/2–λ/4 set needs the right loop counts for your wavelength.",
        "loop_diameter": "Diameter of the fiber loops on the paddles, e.g. 56 mm. Smaller loops "
        "bend the fiber more and add more retardance.",
        "cladding_diameter": "Fiber cladding diameter, usually 125 µm.",
        "bend_coefficient": "Material constant of bend birefringence in silica, about 0.133. "
        "Rarely changed.",
        "angle_1": "Tilt of the first paddle in degrees. Turning the paddles transforms the "
        "polarization leaving the fiber.",
        "angle_2": "Tilt of the second paddle in degrees.",
        "angle_3": "Tilt of the third paddle in degrees.",
    },
    "TimeTagger": {
        "channels": "Number of input channels, e.g. 4 or 8. Each connected detector cable "
        "needs one channel.",
        "jitter_fwhm": "Timing jitter (FWHM) of the tagger itself, e.g. 10–40 ps. Adds to the "
        "detector jitter.",
        "dead_time": "Minimum time between two tags on the same channel, e.g. 2 ns.",
        "input_delays": "Extra electronic delay per channel (e.g. ch1 → 5 ns). Use it to "
        "centre coincidence peaks, like setting delays in the tagger software.",
    },
    "OpticalFiber": {
        "kind": "Fiber type: single-mode (SM, one spatial mode, needs mode matching), "
        "polarization-maintaining (PM, keeps linear polarization along an axis) or multimode "
        "(MM, easy to couple, many modes).",
        "mode_field_diameter": "Diameter of the guided mode, e.g. 5 µm for 810 nm SM fiber. A "
        "free-space beam couples best when focused to this size.",
        "cutoff_wavelength": "Below this wavelength a single-mode fiber guides more than one "
        "mode, e.g. 700 nm for 780HP fiber.",
        "numerical_aperture": "Fiber NA, e.g. 0.13 for SM, 0.22 for MM. Sets the acceptance "
        "angle and the divergence of the light leaving the fiber.",
        "core_diameter": "Diameter of the fiber core, e.g. 50 µm or 105 µm for multimode fiber.",
        "attenuation_db_per_km": "Propagation loss in dB/km, a number or a curve, e.g. 0.2 dB/km "
        "at 1550 nm, ~3.5 dB/km at 810 nm. Matters for long fibers.",
        "effective_index": "Effective (phase) index of the guided mode, about 1.46.",
        "group_index": "Group index, about 1.468; sets the travel time (≈ 4.9 ns per metre).",
        "beat_length": "PM fibers: polarization beat length, e.g. 2–5 mm. Shorter means "
        "stronger birefringence.",
        "polarization_extinction_db": "PM fibers: crosstalk between the two polarization axes, "
        "in dB, e.g. 20–30 dB.",
    },
    "FiberCoupler": {
        "focal_length": "Focal length of the coupling lens, e.g. 11 mm. Choose it so the focused "
        "spot matches the fiber mode field diameter; a mismatch lowers coupling.",
        "mode": "Direction of the coupler: free-space beam into a fiber, or fiber out to a "
        "free-space beam.",
        "defocus": "Fiber tip distance from the lens focus, e.g. 10 µm. Non-zero values "
        "mismatch the mode and lower coupling, like a misaligned coupler.",
        "lateral_offset": "Sideways offset of the beam from the fiber core, e.g. 1 µm. Lowers "
        "coupling efficiency like a walk-off misalignment.",
    },
    "FiberCollimator": {
        "focal_length": "Focal length of the collimating lens, e.g. 11 mm. The output beam "
        "radius is about λf / (π · mode radius).",
        "defocus": "Distance of the fiber tip from the lens focus. 0 gives a collimated beam; "
        "non-zero values make the output converge or diverge.",
    },
    "FiberBeamSplitter": {
        "split_ratio": "Fraction of power sent to the first output (0–1), a number or a curve; "
        "0.5 for a 50:50 coupler, 0.9 for a 90:10 tap.",
        "transmission": "Overall transmission (0–1) of the coupler (excess loss).",
    },
    "PowerMeter": {},
    "BeamProfiler": {},
    "Polarimeter": {},
    "Spectrometer": {},
    "BeamDump": {},
}

CONTEXTS = {
    "instance": {
        "id": "The short identifier of this item, used in links, probes and analyses. The canvas "
        "and the title above show it as a readable name (pbs → PBS). Renaming it updates "
        "them all.",
        "x": "Horizontal position on the canvas, in grid cells.",
        "y": "Vertical position on the canvas, in grid cells.",
        "rotation": "Rotation on the canvas in degrees (multiples of 90° are cleanest). Only "
        "changes the drawing, not the physics.",
        "flipped": "Mirror the drawing so the ports swap sides. Only changes the drawing.",
    },
    "link": {
        "id": "The short identifier of this link, used by probes and diagnostics. Renaming it "
        "updates them.",
        "length": "Physical path length of the link, e.g. 100 mm or 0.5 m. Free-space beams "
        "diffract over it; fibers add loss and delay (≈ 4.9 ns/m).",
        "lock_to_canvas": "Use the distance between the two ports on the canvas (one grid cell "
        "= the setup's grid cell size) instead of a typed length.",
        "medium": "What the free-space path goes through: air or vacuum. Air slightly changes "
        "the optical path and delay.",
        "fiber": "Library fiber part this link is made of. Its mode size, NA and loss set the "
        "coupling and transmission.",
        "connector_loss_db": "Extra loss of the fiber link in dB from connectors, splices and "
        "bends, e.g. 0.3 dB per mated connector. Fiber attenuation per length comes from the "
        "fiber part.",
        "polarization": "Polarization change in the fiber: identity (none), a fixed rotation "
        "you enter, or a random but reproducible one (seeded), like an untwisted lab fiber.",
        "delay": "Signal delay of the electrical cable, e.g. 5 ns (about 5 ns per metre of "
        "coax). Shifts where coincidence peaks appear.",
        "link_type": "Carry the beam through air or through an optical fiber. Switching an air "
        "link to fiber inserts launch and receive fiber couplers; switching back removes them.",
    },
    "setup": {
        "name": "Name of the experiment, shown in the title bar and run records.",
        "description": "Free-text notes about the experiment: goal, alignment notes, anything "
        "you want to remember.",
        "grid_cell": "Physical size of one canvas grid cell, e.g. 25 mm. Links locked to the "
        "canvas get their length from it.",
    },
    "measurement": {
        "purpose": "What this measurement is for, in your own words. Shown on the measurement "
        "card and in run records.",
        "coincidence_window": "Full width of the coincidence window, e.g. 1 ns: two clicks "
        "closer than half of it count as a coincidence. Wider windows catch more true pairs but "
        "more accidentals. Used by every analysis that sets none. Needs single-photon detectors "
        "and a time tagger.",
        "acquisition_duration": "Counting time per setting, e.g. 10 s. Longer times reduce the "
        "statistical (Poisson) error. Used by Monte Carlo, CHSH and measurement plans.",
        "repeats": "How many times each setting is acquired; repeats give error bars.",
        "accidentals": "How accidental coincidences are estimated. Auto: neighbouring pulse "
        "peaks for pulsed light, else the singles product. Sideband: off-peak windows. Singles: "
        "S₁ × S₂ × window.",
        "dead_time": "Whether detector and tagger dead times are applied (non-paralyzable "
        "model) or ignored (none).",
        "pulse_clock": "The pulse clock the time-tag analysis assumes: taken from the sources, "
        "continuous (CW), one source for every channel, or an explicit repetition rate.",
        "channels": "Map a detector to a tagger channel (e.g. spad_s → tagger.ch1) without "
        "drawing a cable. Analyses can then name the detector.",
        "centers": "Fixed delay centre per analysis, e.g. 0.5 ns, instead of finding the peak "
        "automatically.",
        "conditions": "Heralding conditions: herald channels must click and veto channels must "
        "not. Each gives a conditional view in Photon counts, and analyses can count only "
        "events that pass it.",
    },
    "analysis": {
        "name": "Short name for this analysis, shown in the results.",
        "type": "What to compute from the time tags. Coincidences: pair counts in a window. "
        "Heralded g²: single-photon purity conditioned on a herald. g²: correlation histogram. "
        "Histogram: arrival-time differences.",
        "channels": "Time-tagger inputs (detectors) whose clicks are correlated.",
        "herald": "Tagger input of the heralding detector (e.g. the idler arm).",
        "a": "First tagger input after the beam splitter of the HBT setup.",
        "b": "Second tagger input after the beam splitter of the HBT setup.",
        "window": "Full width of the coincidence window, e.g. 1 ns. Should exceed the combined "
        "timing jitter; wider windows add accidentals.",
        "range": "Delay span covered by the histogram around its centre, e.g. 10 ns. Choose it "
        "larger than the delays you expect between the two detectors.",
        "bins": "Number of histogram bins. More bins give finer time resolution but fewer "
        "counts per bin.",
        "center": "Delay where the coincidence window is centred, e.g. 0 ns, or empty for "
        "auto (found from the cable and path delays).",
    },
}

SECTIONS = {
    "settings": "Things you adjust on the bench for this item: angles, powers, positions. "
    "They are saved with the setup.",
    "overrides": "Change a property of this one item without editing the library part, e.g. a "
    "measured efficiency. Bold rows are overridden; 'reset' restores the part value.",
    "placement": "Where the item sits on the canvas. Only affects the drawing, not the physics.",
    "setup": "General properties of the whole experiment.",
    "analyses": "Time-tag analyses (coincidences, g², histograms) computed from the detector "
    "clicks. They need single-photon detectors cabled to a time tagger.",
    "measurement": "How the detector clicks are counted: coincidence window, acquisition time, "
    "accidentals and heralding conditions. Only relevant with single-photon detectors and a "
    "time tagger.",
    "measurement_card": "A summary of the measurement definition as it will be used by the "
    "engines.",
    "link": "A connection between two ports: a free-space beam path, an optical fiber or an "
    "electrical cable.",
}

TYPES = {
    "Laser": "Coherent light source (CW or pulsed). Use it to pump SPDC crystals, to align "
    "optics, or as attenuated laser light (coherent state).",
    "FockSource": "Ideal source of exactly n photons per pulse (Fock state). Use it to study "
    "single-photon or two-photon interference without SPDC details.",
    "SPDCCrystal": "Nonlinear crystal that splits pump photons into signal–idler pairs "
    "(spontaneous parametric down-conversion). The heart of heralded and entangled sources.",
    "EntangledPairSource": "Black-box source of polarization-entangled photon pairs (a Bell "
    "state), e.g. a Sagnac source. Use it for CHSH and state tomography.",
    "Photodiode": "Linear detector that converts optical power into current. For bright light "
    "only; it cannot count single photons.",
    "SPAD": "Single-photon avalanche diode: clicks on single photons with some efficiency, dark "
    "counts and dead time. Use it for counting and coincidences.",
    "SNSPD": "Superconducting nanowire single-photon detector: high efficiency and low jitter, "
    "especially in the telecom band.",
    "SpectralFilter": "Wavelength filter (band-pass, long-pass, short-pass, notch). Use it to "
    "block the pump and select the photons' bandwidth.",
    "NDFilter": "Neutral-density attenuator: reduces power equally at all wavelengths.",
    "Lens": "Thin lens that focuses or collimates a beam.",
    "Objective": "Microscope objective: a high-NA lens for tight focusing or collecting light "
    "from emitters.",
    "Mirror": "Mirror that folds or steers the beam.",
    "BeamSplitter": "Non-polarizing beam splitter: splits light into two outputs. Used in HBT, "
    "HOM and interferometers.",
    "DichroicMirror": "Wavelength-selective mirror: transmits some colours and reflects others, "
    "e.g. to separate pump and SPDC light.",
    "Iris": "Adjustable aperture that clips the beam; used for alignment and spatial filtering.",
    "BeamDump": "Absorbs a beam safely; terminates unused ports.",
    "PowerMeter": "Probe that reads the optical power and photon rate on a link, without "
    "disturbing the beam.",
    "BeamProfiler": "Probe that reads the beam size, waist and divergence on a link.",
    "Polarimeter": "Probe that reads the polarization state (Stokes parameters) on a link.",
    "Spectrometer": "Probe that reads the spectrum of the light on a link.",
    "WavePlate": "Birefringent plate (half- or quarter-wave) that rotates or converts "
    "polarization.",
    "PhaseShifter": "Adds an adjustable optical phase, for scanning interferometers or setting "
    "Bell-state phases.",
    "Polarizer": "Passes one linear polarization and blocks the orthogonal one (Malus' law).",
    "PBS": "Polarizing beam splitter: transmits H and reflects V. Used for polarization "
    "analysis and in entangled-photon setups.",
    "FiberPaddleController": "Fiber loops on rotatable paddles that adjust the polarization in "
    "a fiber.",
    "TimeTagger": "Electronics that time-stamp detector clicks; needed for coincidences, g² and "
    "any photon-correlation analysis.",
    "OpticalFiber": "Optical fiber (single-mode, PM or multimode) used for fiber links.",
    "FiberCoupler": "Lens that couples a free-space beam into a fiber (or out of it). Coupling "
    "depends on matching the focused spot to the fiber mode.",
    "FiberCollimator": "Lens at a fiber end that turns the fiber output into a collimated "
    "free-space beam.",
    "FiberBeamSplitter": "Fused fiber coupler that splits light between two fibers, e.g. 50:50.",
}

CATEGORIES = {
    "sources": "Lasers and single-photon (Fock) sources.",
    "nonlinear": "SPDC crystals and entangled-pair sources that create photon pairs.",
    "freespace": "Lenses, mirrors, beam splitters and apertures for free-space beams.",
    "polarization": "Wave plates, polarizers, PBSs and fiber paddles that set or analyse "
    "polarization.",
    "filters": "Spectral and neutral-density filters.",
    "fiber": "Fibers, couplers, collimators and fiber beam splitters.",
    "detectors": "Photodiodes for power and SPADs / SNSPDs for single photons.",
    "electronics": "Time taggers that time-stamp detector clicks.",
    "probes": "Non-invasive probes that read power, beam shape, polarization or spectrum on a "
    "link.",
}

ACTIONS = {
    "new": "Start a new, empty experiment in this window.",
    "new_window": "Open a new window to start another experiment alongside this one.",
    "start": "Close this experiment and return to the start screen with templates.",
    "open": "Open a saved setup file.",
    "open_library": "Choose a different parts library folder.",
    "library_manager": "Browse, edit and create library parts and their measured data.",
    "save": "Save the setup to its file.",
    "save_as": "Save the setup to a new file.",
    "export_run": "Save the latest simulation results with the setup and settings used, for "
    "your records.",
    "quit": "Quit the application.",
    "undo": "Undo the last change.",
    "redo": "Redo the last undone change.",
    "delete": "Delete the selected items from the canvas.",
    "copy": "Copy the selected items.",
    "paste": "Paste copied items onto the canvas.",
    "rotate": "Rotate the selected items 90° clockwise.",
    "rotate_back": "Rotate the selected items 90° counter-clockwise.",
    "flip": "Mirror the selected items so their ports swap sides.",
    "remove_probe": "Remove the selected probes from their links.",
    "add_probe": "Attach a probe (power meter, beam profiler, polarimeter, spectrometer) to the "
    "selected link.",
    "add_instance": "Add a component from the library at this position.",
    "layout": "Arrange the components automatically into a tidy layout.",
    "snap": "Snap items to the canvas grid while moving them.",
    "zoom_in": "Zoom into the canvas.",
    "zoom_out": "Zoom out of the canvas.",
    "fit": "Zoom so the whole setup fits the view.",
    "reset_layout": "Restore the default arrangement of the panels.",
    "run": "Run the simulation now with the current setup.",
    "autorun": "Re-run the simulation automatically after each change.",
    "sweep": "Scan one parameter over a range and plot how the results change.",
    "optimize": "Search for parameter values that maximise or minimise a result, e.g. fiber "
    "coupling.",
    "montecarlo": "Simulate individual detector clicks and time tags, with counting noise. "
    "Needs single-photon detectors and a time tagger.",
    "gaussian": "Photon statistics of multimode Gaussian states (squeezing, SPDC with many "
    "modes, multi-pair emission).",
    "fock": "Exact photon-number calculation for few-photon experiments (HOM, heralding, "
    "Fock sources) with click probabilities and counts.",
    "fiber_smf": "New fiber links use single-mode fiber.",
    "fiber_pm": "New fiber links use polarization-maintaining fiber.",
    "fiber_mmf": "New fiber links use multimode fiber.",
}

LITERALS = {
    "to_fiber": "Free space → fiber",
    "to_free": "Fiber → free space",
    "fiber": "Fiber",
    "free_space": "Free space",
    "Type0_e_ee": "Type 0 (e → e + e)",
    "Type0_o_oo": "Type 0 (o → o + o)",
    "Type1_e_oo": "Type I (e → o + o)",
    "Type2_e_eo": "Type II (e → e + o)",
    "Type2_e_oe": "Type II (e → o + e)",
    "phi+": "Φ⁺ = (HH + VV)/√2",
    "phi-": "Φ⁻ = (HH − VV)/√2",
    "psi+": "Ψ⁺ = (HV + VH)/√2",
    "psi-": "Ψ⁻ = (HV − VH)/√2",
    "gaussian": "Gaussian",
    "sech2": "sech²",
    "smf": "Single-mode (SM)",
    "pm": "Polarization-maintaining (PM)",
    "mmf": "Multimode (MM)",
    "both": "Both polarizations",
    "auto": "Auto",
    "singles": "Singles product",
    "sideband": "Sidebands",
    "non-paralyzable": "Non-paralyzable",
    "none": "None",
}


def literal_label(value) -> str:
    return LITERALS.get(value, str(value)) if isinstance(value, str) else str(value)


def explain(component_type: str | None, param_name: str, group: str | None = None) -> str | None:
    own = BY_TYPE.get(component_type or "", {}) or CONTEXTS.get(component_type or "", {})
    if group and f"{group}.{param_name}" in own:
        return own[f"{group}.{param_name}"]
    return own.get(param_name) or GENERIC.get(param_name)


def explain_section(name: str) -> str | None:
    return SECTIONS.get(name)


def explain_type(component_type: str | None) -> str | None:
    return TYPES.get(component_type or "")


def explain_category(category: str) -> str | None:
    return CATEGORIES.get(category)


def explain_action(name: str) -> str | None:
    return ACTIONS.get(name)


def tooltip_html(title: str, text: str, unit: str = "") -> str:
    head = f"<b>{title}</b>"
    if unit:
        head += f" &nbsp;<span style='font-weight:normal'>· {html.escape(unit)}</span>"
    width = " width='320'" if len(text) + len(unit) > 48 else ""
    return f"<table{width}><tr><td>{head}<br>{html.escape(text)}</td></tr></table>"
