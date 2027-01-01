import argparse
import csv
import json
import sys
from pathlib import Path

from sequoia.errors import SequoiaError
from sequoia.fock.analysis import format_state


def _load(path: str, occupations: str | None):
    from sequoia.fock.experiment import load_experiment
    from sequoia.fock.import_perceval_gui import import_perceval_gui

    p = Path(path)
    if p.suffix.lower() == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "components" in raw and "mode_losses" in raw:
            if occupations is None:
                raise SequoiaError(
                    "a Perceval GUI circuit file needs --input, for example --input 1,1,0,0"
                )
            imp = import_perceval_gui(p, [int(x) for x in occupations.split(",")], strict=False)
            for w in imp.warnings:
                print(f"warning: {w}", file=sys.stderr)
            return imp.experiment
    exp = load_experiment(p)
    if occupations is not None:
        exp.occupations = [int(x) for x in occupations.split(",")]
    return exp


def _is_setup(path: str) -> bool:
    from sequoia.yamlio import load_yaml

    p = Path(path)
    if p.suffix.lower() not in (".yaml", ".yml"):
        return False
    try:
        raw = load_yaml(p)
    except (OSError, ValueError):
        return False
    return isinstance(raw, dict) and "circuit" not in raw and ("instances" in raw or "links" in raw)


def _write_outputs(args, header: list[str], rows: list[dict], document: dict) -> None:
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(document, indent=2), encoding="utf-8")
    if args.csv_out:
        with open(args.csv_out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=header)
            w.writeheader()
            w.writerows(rows)


def _run_setup(args) -> int:
    import sequoia.components.builtin  # noqa: F401
    from sequoia.cli import resolve_library
    from sequoia.fock.from_setup import build_experiment_from_setup, run_setup_experiment
    from sequoia.fock.preflight import estimate_experiment
    from sequoia.library.store import Library
    from sequoia.setup.io import load_setup

    if args.input is not None:
        print(
            "error: --input applies to circuit documents; a drawn setup takes its inputs from "
            "its sources",
            file=sys.stderr,
        )
        return 1
    library_root = resolve_library(args.library, args.file)
    if not library_root.is_dir():
        print(f"error: library folder {args.library!r} not found", file=sys.stderr)
        return 1
    backend = args.backend or "native"
    shots = args.shots or 0
    try:
        setup = load_setup(args.file)
        se = build_experiment_from_setup(
            setup, Library(library_root), duration=args.duration, detectors_mode=args.detectors
        )
        estimate = estimate_experiment(se.experiment, shots=shots, backend=backend)
        if not estimate.ok:
            raise SequoiaError(
                "not run: " + "; ".join(estimate.errors) + f". Estimate: {estimate.summary()}"
            )
        res = run_setup_experiment(se, shots=shots, seed=args.seed, backend=backend)
    except (SequoiaError, OSError, ValueError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(
        f"{setup.name}: {len(se.inputs)} photon input(s), {se.n_detectors} detector(s) "
        f"({', '.join(se.detector_ids)}), window {se.window_s:.6g} s, backend {res.result.backend}"
    )
    counts = res.counts
    sampled = res.samples.counts if res.samples else None
    rows = []
    for state, p in sorted(res.detected.items(), key=lambda kv: -kv[1]):
        row = {"state": format_state(state), "probability": p}
        if counts.per_second is not None:
            row["per_second"] = counts.per_second[state]
        if sampled is not None:
            row["counts"] = sampled.get(state, 0)
        rows.append(row)
    header = ["state", "probability"]
    header += ["per_second"] if counts.per_second is not None else []
    header += ["counts"] if sampled is not None else []
    print(f"detector click patterns ({', '.join(se.detector_ids)})")
    print("  ".join(f"{h:>14}" for h in header))
    for row in rows[: args.top]:
        cells = [row["state"], f"{row['probability']:.6g}"]
        if "per_second" in row:
            cells.append(f"{row['per_second']:.6g}")
        if "counts" in row:
            cells.append(str(row["counts"]))
        print("  ".join(f"{c:>14}" for c in cells))
    if len(rows) > args.top:
        print(f"... {len(rows) - args.top} more patterns")
    print(f"total probability {res.mass:.12g}")
    if res.samples and res.samples.unresolved_probability:
        print(
            f"unresolved (truncated input, probability "
            f"{res.samples.unresolved_probability:.3g}): {res.samples.unresolved} shots"
        )
    for note in se.notes + res.messages:
        print(f"note: {note}")
    document = {
        "setup": setup.name,
        "detectors": list(se.detector_ids),
        "window_s": se.window_s,
        "mass": res.mass,
        "status": res.status,
        "patterns": rows,
        "notes": se.notes + res.messages,
        "fock": res.result.to_dict(),
    }
    _write_outputs(args, header, rows, document)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sequoia fock",
        description="photon-number statistics of a circuit document (YAML/JSON) or a drawn "
        "setup file",
    )
    parser.add_argument("file")
    parser.add_argument("--input", help="input occupations, e.g. 1,1,0 (overrides the file)")
    parser.add_argument("--shots", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--backend", choices=("native", "perceval"), default=None)
    parser.add_argument("--top", type=int, default=20, help="rows printed")
    parser.add_argument("--json", dest="json_out", help="write the full result as JSON")
    parser.add_argument("--csv", dest="csv_out", help="write the probability table as CSV")
    parser.add_argument("--library", default="library", help="part library (setup files)")
    parser.add_argument(
        "--detectors",
        choices=("setup", "pnr"),
        default="setup",
        help="setup files: the drawn detectors, or ideal photon-number-resolving ones",
    )
    parser.add_argument(
        "--duration", type=float, default=1.0, help="setup files: acquisition time in s"
    )
    args = parser.parse_args(argv)
    if _is_setup(args.file):
        return _run_setup(args)
    from sequoia.fock.experiment import run_experiment

    try:
        exp = _load(args.file, args.input)
        if args.shots is not None:
            exp.shots = args.shots
        if args.seed is not None:
            exp.seed = args.seed
        if args.backend is not None:
            exp.backend = args.backend
        result = run_experiment(exp)
    except (SequoiaError, OSError, ValueError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(
        f"{exp.name}: {exp.circuit.n_modes} modes, {result.resources['photons']} photons, "
        f"backend {result.backend}"
    )
    rows = result.table()
    header = ["state", "probability"] + (["counts"] if result.samples else [])
    print("  ".join(f"{h:>14}" for h in header))
    for row in rows[: args.top]:
        cells = [row["state"], f"{row['probability']:.6g}"]
        if result.samples:
            cells.append(str(row["counts"]))
        print("  ".join(f"{c:>14}" for c in cells))
    if len(rows) > args.top:
        print(f"... {len(rows) - args.top} more states")
    print(f"total probability {result.mass:.12g}")
    if result.samples and result.samples.unresolved_probability:
        print(
            f"unresolved (truncated input, probability "
            f"{result.samples.unresolved_probability:.3g}): {result.samples.unresolved} shots"
        )
    for name, cond in result.conditionals.items():
        print(f"condition {name}: success probability {cond.success_probability:.6g}")
        for s, p in sorted(cond.probs.items(), key=lambda kv: -kv[1])[: args.top]:
            print(f"  {format_state(s)}  {p:.6g}")
    for m in result.messages:
        print(f"note: {m}")
    _write_outputs(args, header, rows, result.to_dict())
    return 0
