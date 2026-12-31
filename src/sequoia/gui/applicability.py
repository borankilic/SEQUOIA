from dataclasses import dataclass, field
from pathlib import Path

from sequoia.gui.recipes import ALL_TOOLS
from sequoia.yamlio import load_yaml

AVAILABLE = "available"
LIMITED = "limited"
NOT_APPLICABLE = "not applicable"
STATUS_WORDS = {LIMITED: "Limited", NOT_APPLICABLE: "Not available"}
JOINT_VIEW = "Polarization joint view"

PAIR_TYPES = ("SPDCCrystal", "EntangledPairSource")
COUNTING_TYPES = ("SPAD", "SNSPD")
POLARIZATION_TYPES = ("WavePlate", "Polarizer", "PBS", "FiberPaddleController")
ANGLE_TYPES = ("WavePlate", "Polarizer", "FiberPaddleController")
ANALYSER_TYPES = ("Polarizer", "PBS")
SPLITTER_TYPES = ("BeamSplitter", "FiberBeamSplitter")
RESULT_TOOLS = (
    "Links",
    "Readouts && probes",
    "Rate counts",
    "Caustic",
    "Polarization",
    "Spectra",
    "Histograms",
    "Budget",
    "Sweeps",
    "Monte Carlo",
    "Gaussian",
    "Photon counts",
    "CHSH",
)
RATE_TOOLS = ("Rate counts", "Histograms", "CHSH")

ADD_SOURCE = (
    "add a laser, a Fock-state source, an entangled-pair source or a pumped SPDC crystal "
    "from the parts list"
)
ADD_PAIR = "add an SPDC crystal pumped by a laser, or an entangled-pair source"
ADD_COUNTER = "add a SPAD or SNSPD (Detectors) and cable its output to a time-tagger channel"
WIRE_TAGGER = (
    "add a time tagger (Electronics) and cable each single-photon detector to one of its channels"
)
ADD_ANALYSIS = (
    "click an empty spot of the canvas, then Analyses > Add in the Inspector, and pick two "
    "tagger channels"
)
FIX_ERRORS = "fix the errors listed in Diagnostics (click a row to select the part)"
CLASSICAL_FIX = (
    "read power and photocurrent in Readouts & probes; to count photons, add a SPAD or SNSPD "
    "cabled to a time tagger"
)


@dataclass(frozen=True)
class Verdict:
    status: str = AVAILABLE
    reason: str = ""
    fix: str = ""
    headline: str = ""

    @property
    def ok(self) -> bool:
        return self.status == AVAILABLE

    @property
    def title(self) -> str:
        return self.headline or self.reason[:1].upper() + self.reason[1:]

    def details(self) -> str:
        if self.ok or not self.headline:
            return ""
        return self.reason[:1].upper() + self.reason[1:] + "."

    def text(self) -> str:
        if self.ok:
            return ""
        word = STATUS_WORDS[self.status]
        details = f" {self.details()}" if self.details() else ""
        fix = f" To use it: {self.fix}." if self.fix else ""
        return f"{word}: {self.title}.{details}{fix}"


OK = Verdict()


def _na(headline: str, reason: str, fix: str = "") -> Verdict:
    return Verdict(NOT_APPLICABLE, reason, fix, headline)


def _limited(headline: str, reason: str, fix: str = "") -> Verdict:
    return Verdict(LIMITED, reason, fix, headline)


@dataclass
class Facts:
    placed: int = 0
    types: dict[str, str] = field(default_factory=dict)
    probes: list[str] = field(default_factory=list)
    free_space: int = 0
    fiber: int = 0
    tagged: set[str] = field(default_factory=set)
    coincidences: int = 0
    histograms: int = 0
    fiber_rotation: bool = False

    def count(self, *types: str) -> int:
        return sum(t in types for t in self.types.values())

    @property
    def empty(self) -> bool:
        return not self.placed

    @property
    def lasers(self) -> int:
        return self.count("Laser")

    @property
    def fock(self) -> int:
        return self.count("FockSource")

    @property
    def pairs(self) -> int:
        return self.count("EntangledPairSource") + (self.count("SPDCCrystal") if self.lasers else 0)

    @property
    def unpumped(self) -> bool:
        return bool(self.count("SPDCCrystal")) and not self.lasers

    @property
    def sources(self) -> int:
        return self.lasers + self.fock + self.count("EntangledPairSource")

    @property
    def counters(self) -> int:
        return self.count(*COUNTING_TYPES)

    @property
    def photodiodes(self) -> int:
        return self.count("Photodiode")

    @property
    def links(self) -> int:
        return self.free_space + self.fiber


_TYPES: dict[tuple, str | None] = {}


def part_type(library, ref: str) -> str | None:
    try:
        path = Path(library.part_dir(ref)) / "part.yaml"
        key = (str(path), path.stat().st_mtime_ns)
    except Exception:
        return None
    if key not in _TYPES:
        try:
            raw = load_yaml(path)
            _TYPES[key] = raw.get("type") if isinstance(raw, dict) else None
        except Exception:
            _TYPES[key] = None
    return _TYPES[key]


def setup_facts(setup, library) -> Facts:
    facts = Facts(placed=len(setup.instances) + len(setup.probes))
    for inst in setup.instances:
        kind = part_type(library, inst.part)
        if kind:
            facts.types[inst.id] = kind
    facts.probes = [t for t in (part_type(library, p.part) for p in setup.probes) if t]
    for link in setup.links:
        if link.kind == "free_space":
            facts.free_space += 1
        elif link.kind == "fiber":
            facts.fiber += 1
            facts.fiber_rotation |= link.polarization.kind != "identity"
        else:
            src, dst = link.src.split(".")[0], link.dst.split(".")[0]
            if facts.types.get(src) in COUNTING_TYPES and facts.types.get(dst) == "TimeTagger":
                facts.tagged.add(src)
    for spec in setup.analyses:
        kind = spec.get("type")
        if kind == "coincidences":
            facts.coincidences += 1
        elif kind in ("g2", "histogram"):
            facts.histograms += 1
    return facts


def _no_counter(f: Facts, what: str) -> Verdict:
    if f.photodiodes:
        return _na(
            "Needs single-photon detectors — this setup has only photodiodes",
            f"{what} single-photon clicks; photodiodes measure classical power and give no "
            "photon clicks to count",
            CLASSICAL_FIX,
        )
    return _na(
        "Needs a single-photon detector",
        f"{what} single-photon clicks, and the setup has no single-photon detector",
        ADD_COUNTER,
    )


def _no_source() -> Verdict:
    return _na(
        "No light source",
        "nothing in the setup emits light, so no light travels through it",
        ADD_SOURCE,
    )


def _unpumped() -> Verdict:
    return _limited(
        "The SPDC crystal has no pump laser",
        "without a pump laser the crystal makes no photon pairs",
        "add a laser and link its output to the crystal input",
    )


def _not_tagged(what: str) -> Verdict:
    return _na(
        "Detectors are not cabled to a time tagger",
        f"{what} the time tags of single-photon detectors on tagger channels",
        WIRE_TAGGER,
    )


def _links(f: Facts) -> Verdict:
    if not f.links:
        return _na(
            "No optical links yet",
            "the parts are not connected, so no light travels between them",
            "drag from an output port to an input port to draw a free-space or fiber link",
        )
    if not f.sources:
        return _no_source()
    return OK


def _readouts(f: Facts) -> Verdict:
    if not (f.counters or f.photodiodes or f.probes):
        return _na(
            "No detector or probe to read",
            "readouts come from detectors and probes, and the setup has neither",
            "add a photodiode or single-photon detector, or drop a probe (power meter, beam "
            "profiler, polarimeter, spectrometer) onto a link",
        )
    if not f.sources:
        return _limited(
            "No light source — every reading is zero",
            "nothing in the setup emits light, so every detector and probe reads zero",
            ADD_SOURCE,
        )
    return OK


def _rate_counts(f: Facts) -> Verdict:
    if not f.counters:
        return _no_counter(f, "Rate counts are singles, coincidences, CAR and g2(0) from")
    if not f.tagged:
        return _limited(
            "Singles only — no detector is cabled to a time tagger",
            "without tagger channels only singles are computed: no coincidences, CAR, "
            "heralding or g2(0)",
            WIRE_TAGGER,
        )
    if f.unpumped and not f.pairs:
        return _unpumped()
    if not f.pairs:
        if f.fock:
            return _limited(
                "Fock-state light is counted as background",
                "the count-rate calculation treats Fock-state light as steady background light, "
                "so its photon-number statistics are lost; the Photon counts tab models them",
                "use Photon counts for Fock-state inputs, or " + ADD_PAIR,
            )
        return _limited(
            "No photon-pair source — only dark counts and leakage",
            "without a photon-pair source the detectors only see dark counts and laser "
            "leakage, so CAR, heralding efficiency and g2(0) are undefined",
            ADD_PAIR,
        )
    if len(f.tagged) < 2:
        return _limited(
            "Only one detector on the tagger — no coincidences",
            "with one tagger channel there are singles but no coincidences",
            "cable a second single-photon detector to another tagger channel",
        )
    if not f.coincidences:
        return _limited(
            "No coincidence analysis defined",
            "without a coincidence analysis, CAR, heralding efficiency and visibility are not "
            "computed",
            ADD_ANALYSIS,
        )
    return OK


def _caustic(f: Facts, outcome) -> Verdict:
    if not f.free_space:
        return _na(
            "All-fiber setup — no free-space beam to trace",
            "Caustic follows the beam size along free-space paths; in a fiber the beam size is "
            "fixed by the fiber mode",
            "add free-space optics (lenses, mirrors or a fiber collimator) with free-space links",
        )
    if not f.sources:
        return _no_source()
    if not (f.lasers or f.fock):
        return _na(
            "Only photon pairs — no classical beam to trace",
            "Caustic follows classical beams, and an entangled-pair source emits only photon "
            "pairs, which have no classical beam envelope",
            "use Links for the pair photons per link, or add a laser to trace a beam",
        )
    classical = getattr(outcome, "classical", None)
    if classical is not None:
        free = [s for s in classical.links.values() if s.kind == "free_space"]
        if free and not any(s.end is not None and s.end.mode is not None for s in free):
            return _limited(
                "No Gaussian beam on the free-space links",
                "the light is dark there or has lost its beam description, e.g. after a "
                "multimode fiber",
                "check that the source reaches a free-space link through single-mode parts",
            )
    return OK


def _polarization(f: Facts) -> Verdict:
    if not f.sources:
        return _no_source()
    if not f.count(*POLARIZATION_TYPES) and not f.fiber_rotation and not f.pairs:
        return _limited(
            "Nothing changes the polarization",
            "with no wave plate, polarizer or polarizing beam splitter, every link shows the "
            "state the source emits",
            "add a wave plate, polarizer or polarizing beam splitter (Polarization optics)",
        )
    return OK


def _joint(f: Facts) -> Verdict:
    if f.unpumped and not f.pairs:
        return _unpumped()
    if not f.pairs:
        return _na(
            "Needs a photon-pair source",
            "the joint view shows the two-photon polarization state of a photon pair, and the "
            "setup has no pair source",
            ADD_PAIR + "; for a single beam use the Single link view",
        )
    return OK


def _spectra(f: Facts) -> Verdict:
    return OK if f.sources else _no_source()


def _histograms(f: Facts) -> Verdict:
    if not f.counters:
        return _no_counter(f, "Histograms are arrival-time differences between")
    if len(f.tagged) < 2:
        return _na(
            "Needs two detectors on a time tagger",
            "a histogram compares the arrival times on two tagger channels",
            WIRE_TAGGER,
        )
    if not f.histograms:
        return _limited(
            "No g² or histogram analysis defined",
            "there is nothing to plot until a g² correlation or histogram analysis is defined",
            ADD_ANALYSIS + " with the type g² correlation or Histogram",
        )
    if not f.pairs:
        return _limited(
            "No photon-pair source — the histogram is flat",
            "without a photon-pair source the histogram is a flat floor of accidental "
            "coincidences with no peak",
            ADD_PAIR,
        )
    return OK


def _budget(f: Facts) -> Verdict:
    base = _links(f)
    if not base.ok:
        return base
    if not (f.counters or f.photodiodes or f.probes):
        return _limited(
            "No detector or probe — ranked by link power only",
            "the loss along a path works, but with no detector or probe the ideal-parts "
            "budget can only rank parts by link power",
            "add a detector, or drop a power meter onto the link you care about",
        )
    return OK


def _sweeps(f: Facts) -> Verdict:
    if f.empty:
        return _na(
            "Empty canvas",
            "the canvas is empty, so there is no setting to sweep",
            "build or open a setup first",
        )
    if not f.sources:
        return _limited(
            "No light source — every result stays zero",
            "settings can be swept, but with no light source every result stays zero",
            ADD_SOURCE,
        )
    return OK


def _montecarlo(f: Facts) -> Verdict:
    if not f.counters:
        return _no_counter(f, "Monte Carlo simulates the time tags of")
    if not f.tagged:
        return _not_tagged("Monte Carlo simulates")
    if f.fock and not f.pairs:
        return _na(
            "Fock-state light would become Poisson light",
            "Monte Carlo would replace the photon-number statistics of the Fock-state source "
            "by Poisson light",
            "use Photon counts for Fock-state inputs",
        )
    if f.fock:
        return _limited(
            "The Fock-state source is simulated as Poisson light",
            "Monte Carlo replaces the photon-number statistics of the Fock-state source by "
            "Poisson light",
            "use Photon counts for the Fock-state photons",
        )
    if f.unpumped and not f.pairs:
        return _unpumped()
    if not f.pairs:
        return _limited(
            "No photon-pair source — uncorrelated tags only",
            "without a photon-pair source the time tags are only dark counts and laser "
            "leakage, with no correlated pairs",
            ADD_PAIR,
        )
    return OK


def _gaussian(f: Facts) -> Verdict:
    if f.unpumped and not f.pairs:
        return _unpumped()
    if not f.pairs:
        return _na(
            "Needs a photon-pair source",
            "the Gaussian engine models squeezed light from photon-pair sources, and the setup "
            "has none",
            ADD_PAIR,
        )
    if not f.counters:
        return _no_counter(f, "Gaussian statistics are click probabilities of")
    if not f.tagged:
        return _not_tagged("the Gaussian engine reads")
    if f.fock:
        return _limited(
            "Fock-state light is refused",
            "the Gaussian engine refuses Fock-state light reaching the detectors",
            "remove the Fock-state source, or use Photon counts",
        )
    return OK


def _photon_counts(f: Facts) -> Verdict:
    if not (f.fock or f.pairs):
        if f.unpumped:
            return _unpumped()
        return _na(
            "Needs photon-number inputs",
            "Photon counts takes Fock-state or photon-pair sources as inputs; laser light alone "
            "is not an input",
            "add a Fock-state source, an SPDC crystal pumped by a laser, or an entangled-pair "
            "source",
        )
    if not f.counters:
        return _no_counter(f, "Photon counts reads click patterns of")
    return OK


def _chsh(f: Facts) -> Verdict:
    if f.unpumped and not f.pairs:
        return _unpumped()
    if not f.pairs:
        return _na(
            "Needs polarization-entangled photon pairs",
            "a Bell test needs polarization-correlated photon pairs, and the setup has no pair "
            "source",
            ADD_PAIR,
        )
    if not f.counters:
        return _no_counter(f, "CHSH counts coincidences of")
    if len(f.tagged) < 2:
        return _na(
            "Needs a tagged detector in each arm",
            "CHSH needs at least two single-photon detectors on time-tagger channels, one per arm",
            WIRE_TAGGER,
        )
    if not f.count(*ANALYSER_TYPES):
        return _limited(
            "No polarization analyser — E stays near zero",
            "no polarizer or polarizing beam splitter analyses the photons, and the detectors do "
            "not see polarization",
            "put a polarizer or a polarizing beam splitter in front of the detectors of each arm",
        )
    if f.count(*ANGLE_TYPES) < 2:
        return _limited(
            "Needs an adjustable analyser angle in each arm",
            "CHSH sets two analyser angles per arm (a wave plate or polarizer angle), and the "
            "setup has fewer than two",
            "add a half-wave plate before the analyser of each arm",
        )
    if f.coincidences < 4:
        return _limited(
            f"{f.coincidences} of 4 coincidence analyses defined",
            "CHSH maps four coincidence analyses to the outcomes ++, +-, -+ and --",
            ADD_ANALYSIS + ", until there are four",
        )
    return OK


def _compare(f: Facts) -> Verdict:
    if f.empty:
        return _limited(
            "Fitting only — no setup to compare against",
            "fitting measured data works, but comparing with a sweep needs a drawn setup",
            "build or open a setup to compare against",
        )
    return OK


def _after_run(name: str, verdict: Verdict, f: Facts, outcome) -> Verdict:
    if outcome is None or verdict.status == NOT_APPLICABLE or name not in RESULT_TOOLS:
        return verdict
    if outcome.classical is None:
        return _na(
            "The setup has errors — no results",
            "the last run stopped at errors in the setup, so it gave no results",
            FIX_ERRORS,
        )
    if name in RATE_TOOLS and f.counters and outcome.rates is None:
        return _na(
            "The count rates could not be calculated",
            "the count-rate calculation stopped on this setup, so there are no rates",
            FIX_ERRORS,
        )
    if name == "Links":
        rates = outcome.rates
        lit = any(
            s.end is not None and s.end.power > 0 for s in outcome.classical.links.values()
        ) or (rates is not None and any(e.get("photons_hz", 0) > 0 for e in rates.links.values()))
        if outcome.classical.links and not lit:
            return _limited(
                "No light reaches any link end",
                "every link ends dark, so all powers and photon rates are zero",
                "check that the source is connected, its power is above zero and filters "
                "pass its wavelength",
            )
    return verdict


RULES = {
    "Links": _links,
    "Readouts && probes": _readouts,
    "Rate counts": _rate_counts,
    "Polarization": _polarization,
    "Spectra": _spectra,
    "Histograms": _histograms,
    "Budget": _budget,
    "Sweeps": _sweeps,
    "Monte Carlo": _montecarlo,
    "Gaussian": _gaussian,
    "Photon counts": _photon_counts,
    "CHSH": _chsh,
    "Compare": _compare,
}


def tool_verdicts(f: Facts, outcome=None) -> dict[str, Verdict]:
    out = {"Diagnostics": OK}
    if f.empty:
        empty = _na(
            "Empty canvas",
            "the canvas is empty, so there is nothing to simulate yet",
            "drag a light source, optics and a detector or probe from the parts list onto the "
            "canvas, or open a template",
        )
        for name in RESULT_TOOLS:
            out[name] = empty
        out["Compare"] = _compare(f)
        out[JOINT_VIEW] = empty
        return out
    for name, rule in RULES.items():
        out[name] = _after_run(name, rule(f), f, outcome)
    out["Caustic"] = _after_run("Caustic", _caustic(f, outcome), f, outcome)
    out[JOINT_VIEW] = _after_run("Polarization", _joint(f), f, outcome)
    return out


def _worst(*verdicts: Verdict) -> Verdict:
    rank = {AVAILABLE: 0, LIMITED: 1, NOT_APPLICABLE: 2}
    return max(verdicts, key=lambda v: rank[v.status])


def _soften(verdict: Verdict) -> Verdict:
    if verdict.ok:
        return verdict
    return Verdict(LIMITED, verdict.reason, verdict.fix, verdict.headline)


def task_verdicts(f: Facts, tools: dict[str, Verdict]) -> dict[str, Verdict]:
    out = {"Build check": OK, ALL_TOOLS: OK, "Compare & export": tools["Compare"]}
    if f.empty:
        empty = tools["Links"]
        for name in (
            "Beam & alignment",
            "Source characterisation",
            "Two-photon interference",
            "Polarization correlations / CHSH",
            "Photon-number / heralding",
        ):
            out[name] = empty
        return out
    beam = tools["Caustic"], tools["Budget"]
    if all(v.status == NOT_APPLICABLE for v in beam):
        out["Beam & alignment"] = beam[1] if not beam[1].ok else beam[0]
    else:
        out["Beam & alignment"] = _soften(_worst(*beam))
    if f.unpumped and not f.pairs:
        out["Source characterisation"] = _unpumped()
    elif not f.pairs:
        out["Source characterisation"] = _na(
            "Needs a photon-pair source",
            "source characterisation commissions a photon-pair source, and the setup has none",
            ADD_PAIR,
        )
    else:
        out["Source characterisation"] = tools["Rate counts"]
    if not (f.pairs or f.fock):
        out["Two-photon interference"] = _na(
            "Needs two photons",
            "two-photon interference needs a photon-pair source or Fock-state sources",
            ADD_PAIR + ", or two Fock-state sources",
        )
    elif tools["Rate counts"].status == NOT_APPLICABLE and not tools["Photon counts"].ok:
        out["Two-photon interference"] = tools["Rate counts"]
    elif not f.count(*SPLITTER_TYPES):
        out["Two-photon interference"] = _limited(
            "No beam splitter for the photons to meet on",
            "two-photon interference happens where the two photons meet on a beam splitter",
            "add a 50:50 beam splitter or fiber beam splitter where the two paths meet",
        )
    else:
        best = tools["Rate counts"] if f.pairs else tools["Photon counts"]
        out["Two-photon interference"] = _soften(best)
    out["Polarization correlations / CHSH"] = tools["CHSH"]
    out["Photon-number / heralding"] = tools["Photon counts"]
    return out


@dataclass
class Assessment:
    tools: dict[str, Verdict]
    tasks: dict[str, Verdict]

    def tool(self, name: str) -> Verdict:
        return self.tools.get(name, OK)

    def task(self, name: str) -> Verdict:
        return self.tasks.get(name, OK)


def assess(setup, library, outcome=None) -> Assessment:
    if setup is None or library is None:
        return Assessment({}, {})
    f = setup_facts(setup, library)
    tools = tool_verdicts(f, outcome)
    return Assessment(tools, task_verdicts(f, tools))
