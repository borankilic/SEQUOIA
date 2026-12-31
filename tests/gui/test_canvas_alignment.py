from pathlib import Path

import pytest

import sequoia.components.builtin  # noqa: F401
from sequoia.gui.canvas import CanvasScene, plan_layout
from sequoia.gui.canvas.items import CELL, SNAP_CELLS
from sequoia.gui.document import SetupDocument
from sequoia.library.store import Library

ROOT = Path(__file__).resolve().parents[2]
STEP = SNAP_CELLS * CELL
SETUPS = sorted(
    [*ROOT.glob("templates/*.yaml"), *ROOT.glob("setups/*.yaml"), *ROOT.glob("setups/*/*.yaml")]
)


@pytest.fixture(scope="module")
def library():
    return Library(ROOT / "library")


def on_lattice(value: float) -> bool:
    return abs(value / STEP - round(value / STEP)) < 1e-9


def placeable(library):
    seen = {}
    for info in library.index():
        if info.ref.split("/", 1)[0] != "probes" and info.type not in seen:
            seen[info.type] = info.ref
    return sorted(seen.values())


def opened(path, library):
    doc = SetupDocument.open(path, library)
    return doc, CanvasScene(doc)


def close(doc):
    doc.undo_stack.cleanChanged.disconnect()


def test_every_port_sits_on_the_snap_lattice(library, qtbot):
    doc = SetupDocument(library)
    scene = CanvasScene(doc)
    refs = placeable(library)
    for i, ref in enumerate(refs):
        doc.add_instance(ref, [3 * i + 0.5, 1.5], instance_id=f"p{i}")
    for rotation in (0, 90, 180, 270):
        for flipped in (False, True):
            for i, ref in enumerate(refs):
                inst = doc.setup.instances[i]
                if inst.rotation != rotation:
                    doc.rotate_instance(inst.id, rotation)
                if bool(inst.flipped) != flipped:
                    doc.flip_instance(inst.id)
                item = scene.component_items[inst.id]
                for name in item._local:
                    p = scene.port_scene_position(inst.id, name)
                    assert on_lattice(p.x()) and on_lattice(p.y()), (ref, rotation, name)
                    d = item.port_inward(name)
                    assert sorted((abs(d.x()), abs(d.y()))) == [0.0, 1.0], (ref, name)
    close(doc)


@pytest.mark.parametrize(
    "ref, port",
    [
        ("freespace/beamsplitter_50_50", "in_a"),
        ("polarization/pbs_ideal", "in"),
        ("freespace/lens_f100mm", "in"),
        ("freespace/dichroic_ideal", "in"),
        ("polarization/hwp_810", "in"),
    ],
)
def test_laser_chain_is_exactly_horizontal(library, qtbot, ref, port):
    doc = SetupDocument(library)
    scene = CanvasScene(doc)
    doc.add_instance("sources/laser_633_hene", [0, 2], instance_id="laser")
    doc.add_instance(ref, [6, 2], instance_id="part")
    a = scene.port_scene_position("laser", "out")
    b = scene.port_scene_position("part", port)
    assert a.y() == b.y()
    link = doc.add_link("free_space", "laser.out", f"part.{port}", length="10 cm")
    route = scene.link_items[link].route
    assert len(route) == 2
    assert route[0][1] == route[1][1]
    close(doc)


def test_cube_ports_follow_the_optics_drawing(library, qtbot):
    doc = SetupDocument(library)
    scene = CanvasScene(doc)
    doc.add_instance("freespace/beamsplitter_50_50", [0, 0], instance_id="bs")
    doc.add_instance("polarization/pbs_ideal", [6, 0], instance_id="pbs")
    sides = {
        "bs": {"in_a": (-1, 0), "out_a": (1, 0), "out_b": (0, 1), "in_b": (0, -1)},
        "pbs": {"in": (-1, 0), "out_t": (1, 0), "out_r": (0, 1), "in_b": (0, -1)},
    }
    for inst, ports in sides.items():
        item = scene.component_items[inst]
        for name, (sx, sy) in ports.items():
            off = item.port_offset(name)
            assert (off.x() * sx >= 0 and off.y() * sy >= 0) and (
                (sx and off.y() == 0) or (sy and off.x() == 0)
            ), (inst, name)
            d = item.port_inward(name)
            assert (d.x(), d.y()) == (-sx, -sy)
    close(doc)


def jogs(scene) -> list[str]:
    bad = []
    for link_id, item in scene.link_items.items():
        route = item.route
        for (x0, y0), (x1, y1) in zip(route, route[1:], strict=False):
            if abs(x0 - x1) > 1e-6 and abs(y0 - y1) > 1e-6:
                bad.append(f"{link_id}: diagonal segment")
        if len(route) >= 2:
            (sx, sy), (ex, ey) = route[0], route[-1]
            dx, dy = abs(ex - sx), abs(ey - sy)
            if 1e-6 < min(dx, dy) < STEP - 1e-6:
                bad.append(f"{link_id}: {min(dx, dy):.1f} px jog")
    return bad


@pytest.mark.parametrize("path", SETUPS, ids=[p.stem for p in SETUPS])
def test_setups_have_no_small_jogs(library, qtbot, path):
    doc, scene = opened(path, library)
    try:
        assert jogs(scene) == []
    finally:
        close(doc)


@pytest.mark.parametrize("path", SETUPS, ids=[p.stem for p in SETUPS])
def test_auto_layout_keeps_runs_straight(library, qtbot, path):
    doc, scene = opened(path, library)
    try:
        plan = plan_layout(doc)
        scene.apply_layout(plan.positions, plan.rotations)
        assert jogs(scene) == []
    finally:
        close(doc)


def test_auto_layout_aligns_the_reflected_branch(library, qtbot):
    doc, scene = opened(ROOT / "templates" / "hom.yaml", library)
    try:
        plan = plan_layout(doc, (4000.0, 800.0))
        assert plan.bands == 1
        scene.apply_layout(plan.positions, plan.rotations)
        straight = {k for k, item in scene.link_items.items() if len(item.route) == 2}
        assert {"s_pump", "s_pbs", "delay_arm", "s_idler_b", "f_signal"} <= straight
    finally:
        close(doc)
