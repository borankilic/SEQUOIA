import re

CATEGORY_NAMES = {
    "sources": "Light sources",
    "nonlinear": "Nonlinear optics",
    "freespace": "Free-space optics",
    "polarization": "Polarization optics",
    "filters": "Filters",
    "fiber": "Fiber optics",
    "detectors": "Detectors",
    "electronics": "Electronics",
    "probes": "Probes",
}

TYPE_NAMES = {
    "Laser": ("Laser", "Laser"),
    "FockSource": ("Fock source", "Fock-state source"),
    "SPDCCrystal": ("SPDC crystal", "SPDC crystal"),
    "EntangledPairSource": ("Entangled source", "Entangled-pair source"),
    "Photodiode": ("Photodiode", "Photodiode"),
    "SPAD": ("SPAD", "Single-photon avalanche diode (SPAD)"),
    "SNSPD": ("SNSPD", "Superconducting nanowire detector (SNSPD)"),
    "SpectralFilter": ("Spectral filter", "Spectral filter"),
    "NDFilter": ("ND filter", "Neutral-density filter"),
    "Lens": ("Lens", "Lens"),
    "Objective": ("Objective", "Microscope objective"),
    "Mirror": ("Mirror", "Mirror"),
    "BeamSplitter": ("Beam splitter", "Beam splitter"),
    "DichroicMirror": ("Dichroic", "Dichroic mirror"),
    "Iris": ("Iris", "Iris"),
    "BeamDump": ("Beam dump", "Beam dump"),
    "PowerMeter": ("Power meter", "Power meter"),
    "BeamProfiler": ("Beam profiler", "Beam profiler"),
    "Polarimeter": ("Polarimeter", "Polarimeter"),
    "Spectrometer": ("Spectrometer", "Spectrometer"),
    "WavePlate": ("Wave plate", "Wave plate"),
    "PhaseShifter": ("Phase shifter", "Phase shifter"),
    "Polarizer": ("Polarizer", "Polarizer"),
    "PBS": ("PBS", "Polarizing beam splitter"),
    "FiberPaddleController": ("Fiber paddles", "Fiber paddle polarization controller"),
    "TimeTagger": ("Time tagger", "Time tagger"),
    "OpticalFiber": ("Fiber", "Optical fiber"),
    "FiberCoupler": ("Fiber coupler", "Fiber coupler"),
    "FiberCollimator": ("Fiber collimator", "Fiber collimator"),
    "FiberBeamSplitter": ("Fiber BS", "Fiber beam splitter"),
}

_WORDS = {
    "hwp": "HWP",
    "qwp": "QWP",
    "pbs": "PBS",
    "bs": "BS",
    "lp": "Long-pass filter",
    "sp": "Short-pass filter",
    "bp": "Band-pass filter",
    "cpl": "Coupler",
    "spad": "SPAD",
    "snspd": "SNSPD",
    "fbs": "Fiber BS",
    "det": "Detector",
    "pm": "Power meter",
    "pd": "Photodiode",
    "nd": "ND filter",
    "pol": "Polarizer",
    "tele": "Telescope",
    "recv": "Receiver",
    "m": "Mirror",
    "p": "Probe",
    "hbt": "HBT",
    "hom": "HOM",
    "chsh": "CHSH",
    "car": "CAR",
    "spdc": "SPDC",
    "ppktp": "PPKTP",
    "cw": "CW",
    "fwhm": "FWHM",
    "na": "NA",
    "mfd": "MFD",
    "db": "dB",
    "km": "km",
    "g2": "g²",
    "spdcalc": "SPDCalc",
    "ch": "ch",
    "id": "ID",
    "tau": "τ",
}
_IDS = {"pol_state": "Polarization state"}
_SMALL = {"in", "at", "to", "of", "on", "by", "per", "vs", "out"}
_ROLES = {"signal", "idler", "pump", "herald", "launch"}
_FIELD_NAMES = {
    "d_eff": "d<sub>eff</sub>",
    "m_squared": "M²",
    "dnu": "Frequency spacing Δν",
    "attenuation_db_per_km": "Attenuation (dB/km)",
    "polarization_extinction_db": "Polarization extinction (dB)",
    "connector_loss_db": "Connector loss (dB)",
    "pm_type": "Phase-matching type",
    "theta": "Angle θ",
    "efficiency_vs_bias": "Efficiency vs bias",
    "power_vs_current": "Power vs current",
    "lock_to_canvas": "Lock length to canvas",
}
_PROBLEMS = {
    "low_coupling": "Low fiber coupling",
    "no_pump": "No pump light",
    "no_pairs": "No photon pairs",
    "bad_endpoint": "Bad link endpoint",
    "bad_fiber": "Unknown fiber part",
    "bad_probe": "Bad probe",
    "bad_analysis": "Bad analysis",
    "memory_limit": "Memory limit reached",
    "curve_extrapolation": "Curve extrapolated",
    "pair_probability_exceeds_one": "Pair probability above one",
}
ANALYSIS_KINDS = {
    "coincidences": "coincidences",
    "heralded_g2": "heralded g²",
    "g2": "g²",
    "histogram": "histogram",
}
ANALYSIS_TITLES = {
    "coincidences": "Coincidences",
    "heralded_g2": "Heralded g²",
    "g2": "g² correlation",
    "histogram": "Histogram",
}


def _split(text: str) -> list[str]:
    tokens = []
    for raw in re.split(r"[_\s]+", text.strip()):
        m = re.fullmatch(r"([a-z]+)(\d+)", raw, re.IGNORECASE)
        if m and m.group(1).lower() != "g":
            tokens += [m.group(1), m.group(2)]
        elif raw:
            tokens.append(raw)
    return tokens


def _word(token: str) -> str:
    low = token.lower()
    if low in _WORDS:
        return _WORDS[low]
    if low in _SMALL or token.isdigit() or len(token) > 2:
        return token
    return token.upper()


def _sentence(words: list[str]) -> str:
    text = " ".join(w for w in words if w)
    return text if text.startswith("g²") else text[:1].upper() + text[1:]


def humanize_id(identifier: str) -> str:
    if identifier in _IDS:
        return _IDS[identifier]
    tokens = _split(identifier)
    if not tokens:
        return identifier
    words = [_word(t) for t in tokens]
    last = tokens[-1].lower()
    if len(tokens) > 1 and last in _SMALL and last not in ("in", "out"):
        words[-1] = last.upper()
    if tokens[0].lower() == "cpl" and len(tokens) == 2 and tokens[1].lower() in _ROLES:
        return f"{tokens[1].capitalize()} coupler"
    return _sentence(words)


def port_label(name: str) -> str:
    tokens = _split(name)
    return " ".join(_word(t) if t.lower() not in ("in", "out") else t.lower() for t in tokens)


def channel_label(endpoint: str, with_instance: bool = True) -> str:
    inst, _, port = endpoint.partition(".")
    if not port:
        return humanize_id(inst)
    return f"{humanize_id(inst)} {port_label(port)}" if with_instance else port_label(port)


def type_name(name: str | None, long: bool = False) -> str:
    if not name:
        return ""
    if name in TYPE_NAMES:
        return TYPE_NAMES[name][1 if long else 0]
    return _sentence(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).lower().split())


def category_name(category: str) -> str:
    return CATEGORY_NAMES.get(category, category.replace("_", " ").capitalize())


def field_label(name: str) -> str:
    if name in _FIELD_NAMES:
        return _FIELD_NAMES[name]
    tokens = _split(name)
    words = [_word(t) if t.lower() in _WORDS or len(t) > 2 or t.isdigit() else t for t in tokens]
    if len(tokens) > 1 and len(tokens[-1]) == 1 and tokens[-1].lower() in "psvh":
        last = tokens[-1].lower()
        words[-1] = f"({last if last in 'ps' else last.upper()})"
    return _sentence(words)


def problem_label(code: str) -> str:
    if code in _PROBLEMS:
        return _PROBLEMS[code]
    return _sentence([_word(t) if t.lower() in _WORDS else t for t in _split(code)])


def analysis_label(spec: dict) -> str:
    kind = spec.get("type", "?")
    if kind == "heralded_g2":
        chans = [spec.get("herald"), spec.get("a"), spec.get("b")]
    else:
        chans = list(spec.get("channels") or [])
    chans = [str(c) for c in chans if c]
    shared = len({c.partition(".")[0] for c in chans}) == 1
    shown = [channel_label(c, with_instance=not shared or i == 0) for i, c in enumerate(chans)]
    shown = [c if c[:2].isupper() else c[:1].lower() + c[1:] for c in shown]
    name = humanize_id(str(spec.get("name", "?")))
    return f"{name}: {ANALYSIS_KINDS.get(kind, kind.replace('_', ' '))}, " + " × ".join(shown)


def part_title(manufacturer: str | None, model: str | None, ref: str) -> str:
    maker = "" if (manufacturer or "").strip().lower() in ("", "generic") else manufacturer
    model = (model or "").strip()
    if model:
        model = model[:1].upper() + model[1:]
    title = " ".join(p for p in (maker, model) if p)
    return title or humanize_id(ref.rsplit("/", 1)[-1])


_READOUTS = {
    "w_x": "Beam radius x",
    "w_y": "Beam radius y",
    "radius_x": "Wavefront radius x",
    "radius_y": "Wavefront radius y",
    "dop": "Degree of polarization",
    "rms_width": "RMS width",
    "waist_x": "Waist radius x",
    "waist_y": "Waist radius y",
    "power": "Power",
}


def readout_label(key: str) -> str:
    base, unit = key, ""
    for suffix, shown in (("_per_s", ""), ("_rad", " (rad)"), ("_W", ""), ("_Hz", ""), ("_hz", "")):
        if key.endswith(suffix):
            base, unit = key[: -len(suffix)], shown
            break
    else:
        if key.endswith(("_m", "_s")):
            base = key[:-2]
    return _READOUTS.get(base) or field_label(base) + unit
