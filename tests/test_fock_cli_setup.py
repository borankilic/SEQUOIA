import json
from pathlib import Path

import pytest

from sequoia.fock import Circuit, Experiment, save_experiment
from sequoia.fock.cli import main as fock_main

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "templates" / "fock_hom.yaml"


def test_fock_cli_runs_a_drawn_setup(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out_json, out_csv = tmp_path / "r.json", tmp_path / "r.csv"
    code = fock_main(
        [
            str(TEMPLATE),
            "--shots",
            "200",
            "--seed",
            "3",
            "--json",
            str(out_json),
            "--csv",
            str(out_csv),
        ]
    )
    out = capsys.readouterr()
    assert code == 0, out.err
    assert "detector click patterns (spad_1, spad_2)" in out.out
    assert "total probability 1" in out.out
    doc = json.loads(out_json.read_text())
    assert doc["detectors"] == ["spad_1", "spad_2"]
    assert doc["mass"] == pytest.approx(1.0)
    probs = {r["state"]: r["probability"] for r in doc["patterns"]}
    assert set(probs) == {"|0,0>", "|0,1>", "|1,0>", "|1,1>"}
    assert sum(r["counts"] for r in doc["patterns"]) == 200
    assert out_csv.read_text().startswith("state,probability,per_second,counts")


def test_fock_cli_setup_rejects_circuit_only_options(capsys):
    assert fock_main([str(TEMPLATE), "--input", "1,1"]) == 1
    assert "--input applies to circuit documents" in capsys.readouterr().err


def test_fock_cli_still_runs_circuit_documents(tmp_path, capsys):
    path = tmp_path / "hom.yaml"
    save_experiment(Experiment(Circuit(2).beam_splitter(0, 1), [1, 1], name="hom"), path)
    assert fock_main([str(path)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("hom: 2 modes, 2 photons")
    assert "|1,1>" not in out.split("total probability")[0].split("\n", 2)[2]
