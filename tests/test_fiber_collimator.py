import math
from pathlib import Path

import pytest

import sequoia.components.builtin  # noqa: F401
from sequoia.engines.outcome import compute_outcome
from sequoia.library.store import Library
from sequoia.setup.io import load_setup, setup_from_dict

ROOT = Path(__file__).resolve().parents[1]
LIB = Library(ROOT / "library")


def relay(second=None):
    instances = [
        {"id": "laser", "part": "sources/laser_780_cw", "position": [0, 0]},
        {"id": "cin", "part": "fiber/coupler_f11mm", "position": [4, 0]},
        {"id": "cout", "part": "fiber/collimator_f11mm", "position": [8, 0]},
    ]
    links = [
        {"id": "s1", "kind": "free_space", "from": "laser.out", "to": "cin.in", "length": "200 mm"},
        {
            "id": "f1",
            "kind": "fiber",
            "from": "cin.out",
            "to": "cout.in",
            "fiber": "fiber/smf_780",
            "length": "2 m",
        },
    ]
    if second is None:
        instances.append({"id": "bd", "part": "freespace/beam_dump", "position": [12, 0]})
        links.append(
            {"id": "s2", "kind": "free_space", "from": "cout.out", "to": "bd.in", "length": "11 mm"}
        )
    else:
        instances += [
            {"id": "c2", "part": second, "position": [12, 0]},
            {"id": "bd", "part": "freespace/beam_dump", "position": [16, 0]},
        ]
        links += [
            {
                "id": "s2",
                "kind": "free_space",
                "from": "cout.out",
                "to": "c2.in",
                "length": "22 mm",
            },
            {
                "id": "f2",
                "kind": "fiber",
                "from": "c2.out",
                "to": "bd2.in",
                "fiber": "fiber/smf_780",
                "length": "1 m",
            },
        ]
        instances.append({"id": "bd2", "part": "fiber/collimator_f11mm", "position": [20, 0]})
        links.append(
            {"id": "s3", "kind": "free_space", "from": "bd2.out", "to": "bd.in", "length": "5 mm"}
        )
    return setup_from_dict({"name": "relay", "instances": instances, "links": links})


def test_collimated_waist_and_power():
    o = compute_outcome(relay(), LIB, None, None)
    assert o.ok, [str(i) for i in o.issues]
    fiber = o.classical.links["f1"].end
    out = o.classical.links["s2"].end
    expected = 780e-9 * 11e-3 / (math.pi * fiber.mode.w_x)
    assert out.mode.w_x == pytest.approx(expected, rel=2e-3)
    assert out.power == pytest.approx(fiber.power * 0.98, rel=1e-6)


def test_collimator_into_identical_coupler_is_mode_matched():
    setup = relay("fiber/coupler_f11mm")
    raw = setup.model_dump(mode="json", by_alias=True, exclude_none=True)
    for inst in raw["instances"]:
        if inst["part"].startswith("fiber/"):
            inst.setdefault("overrides", {})["wavefront_error"] = 0.0
    o = compute_outcome(setup_from_dict(raw), LIB, None, None)
    assert o.ok, [str(i) for i in o.issues]
    assert o.classical.links["f2"].info["coupling_efficiency"] > 0.999


def test_template_uses_the_collimator():
    o = compute_outcome(
        load_setup(ROOT / "templates" / "laser_fiber_coupling.yaml"), LIB, None, None
    )
    assert o.ok
    profile = o.classical.probes["beam_out"]
    assert 0.8e-3 < profile["w_x_m"] < 1.5e-3
