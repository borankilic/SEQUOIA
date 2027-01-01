import subprocess
import sys
import time
from pathlib import Path

import sequoia.library.store as store
from sequoia.library.store import Library

ROOT = Path(__file__).resolve().parents[1]


def test_perceval_version_does_not_import_perceval():
    code = (
        "import sys; from sequoia.fock.perceval_bridge import perceval_version; "
        "perceval_version(); print('perceval' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def write_part(path, model):
    path.mkdir(parents=True, exist_ok=True)
    (path / "part.yaml").write_text(
        f"type: Laser\nmodel: {model}\nparams: {{wavelength: 1 um, power: 1 mW}}\n"
    )


def test_library_index_is_parsed_once_until_a_part_changes(tmp_path, monkeypatch):
    lib_root = tmp_path / "library"
    write_part(lib_root / "sources" / "a", "a")
    write_part(lib_root / "sources" / "b", "b")
    calls = []
    real = store.load_yaml
    monkeypatch.setattr(store, "load_yaml", lambda p: (calls.append(p), real(p))[1])
    lib = Library(lib_root)
    first = lib.index()
    assert len(calls) == 2
    assert lib.index() == first and len(calls) == 2
    time.sleep(0.01)
    write_part(lib_root / "sources" / "a", "changed")
    assert any(i.model == "changed" for i in lib.index())
    write_part(lib_root / "sources" / "c", "c")
    assert len(lib.index()) == 3


def test_shipped_library_index_is_fast_after_the_first_read():
    lib = Library(ROOT / "library")
    lib.index()
    start = time.perf_counter()
    for _ in range(3):
        lib.index()
    assert time.perf_counter() - start < 0.5
