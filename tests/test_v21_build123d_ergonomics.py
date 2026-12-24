"""Tests for koicad-sdf v2.1 build123d-style ergonomics, sandbox proxies, and mesh diagnostics."""

from __future__ import annotations

import numpy as np
import pytest

import koicad_sdf as ksdf
from koicad_sdf import (
    Align,
    Part,
    Pos,
    Rot,
    SdfSandboxViolationError,
    execute_sdf_script,
    format_sdk_reference_markdown,
    get_sdk_reference,
    sdf_to_manifold_with_stats,
)


def test_box_positional_dims_and_align_and_6axis_bounds() -> None:
    b1 = ksdf.box(100.0, 60.0, 20.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    assert b1.x_min == pytest.approx(-50.0)
    assert b1.x_max == pytest.approx(50.0)
    assert b1.y_min == pytest.approx(-30.0)
    assert b1.y_max == pytest.approx(30.0)
    assert b1.z_min == pytest.approx(0.0)
    assert b1.z_max == pytest.approx(20.0)
    assert b1.face_center("top") == pytest.approx((0.0, 0.0, 20.0))
    assert b1.face_center("+x") == pytest.approx((50.0, 0.0, 10.0))
    assert b1.face_center("front") == pytest.approx((0.0, -30.0, 10.0))

    # Backwards-compatible positional center form: box((sx, sy, sz), (cx, cy, cz))
    b2 = ksdf.box((20.0, 40.0, 10.0), (5.0, -5.0, 15.0))
    assert b2.center == pytest.approx((5.0, -5.0, 15.0))


def test_attach_to_and_stack_x_y_z() -> None:
    mug = ksdf.cylinder(40.0, 100.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    handle = ksdf.box(30.0, 14.0, 60.0).attach_to(mug, side="+x", overlap=5.0, align="center")
    assert handle.x_min == pytest.approx(35.0)
    assert handle.x_max == pytest.approx(65.0)
    assert handle.center[1] == pytest.approx(0.0)
    assert handle.center[2] == pytest.approx(50.0)

    row = ksdf.stack(
        [ksdf.box(20.0, 20.0, 20.0), ksdf.box(30.0, 20.0, 20.0), ksdf.box(10.0, 20.0, 20.0)],
        axis="x",
        overlap=2.0,
        start=0.0,
    )
    assert row.x_min == pytest.approx(0.0)
    assert row.x_max == pytest.approx(56.0)
    assert row.center[1] == pytest.approx(0.0)


def test_pos_rot_algebra_move_at_clip_round_edges() -> None:
    c = ksdf.cylinder(10.0, 40.0)
    placed = Pos(100.0, 0.0, 20.0) * Rot(0.0, 90.0, 0.0) * c
    # Rotated 90 deg about Y -> height 40 is now along X, centered at (100, 0, 20)
    assert placed.x_min == pytest.approx(80.0, abs=1e-5)
    assert placed.x_max == pytest.approx(120.0, abs=1e-5)
    assert placed.z_min == pytest.approx(10.0, abs=1e-5)
    assert placed.z_max == pytest.approx(30.0, abs=1e-5)

    moved = c.ry(90.0).at(100.0, 0.0, 20.0)
    assert moved.center == pytest.approx((100.0, 0.0, 20.0), abs=1e-5)

    dome = ksdf.sphere(50.0).flat_bottom(0.0)
    assert dome.z_min == pytest.approx(0.0)
    assert dome.z_max == pytest.approx(50.0)

    rb = ksdf.box(40.0, 40.0, 40.0).round_edges(4.0)
    # Outer bounds preserved, corners rounded (SDF at corner > 0)
    assert rb.size == pytest.approx((40.0, 40.0, 40.0))
    corner_val = float(rb(np.array([[20.0, 20.0, 20.0]], dtype=np.float64))[0])
    assert corner_val > 1.0
    face_val = float(rb(np.array([[20.0, 0.0, 0.0]], dtype=np.float64))[0])
    assert abs(face_val) < 1e-6


def test_hollow_open_top_vessel_and_open_both_shade() -> None:
    outer = [(38.0, 0.0), (68.0, 70.0), (64.0, 145.0), (36.0, 210.0), (44.0, 248.0)]
    vessel = ksdf.revolve(outer, smooth_profile=True)
    vase = vessel.hollow(10.0, open_top=True, bottom_thickness=14.0, k=1.5)

    # Bottom floor at z=7 is solid (< 0), interior cavity at z=120 is hollow (> 0),
    # top mouth center at z=248 is open (> 0), outer wall at (r=63, z=70) is solid (< 0)
    pts = np.array(
        [
            [0.0, 0.0, 7.0],
            [0.0, 0.0, 120.0],
            [0.0, 0.0, 248.0],
            [63.0, 0.0, 70.0],
        ],
        dtype=np.float64,
    )
    vals = vase(pts)
    assert vals[0] < -2.0
    assert vals[1] > 10.0
    assert vals[2] > 3.0
    assert vals[3] < -1.0

    man, stats = sdf_to_manifold_with_stats(vase, resolution=64)
    assert man.num_tri() > 1000
    assert stats["num_components"] == 1
    assert stats["warnings"] == []

    # Open-both-ends tapered shade
    shade = ksdf.revolve([(90.0, 0.0), (80.0, 90.0), (52.0, 180.0)], smooth_profile=True).hollow(
        10.0, open_top=True, open_bottom=True
    )
    shade_pts = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 90.0], [0.0, 0.0, 180.0], [85.0, 0.0, 20.0]])
    svals = shade(shade_pts)
    assert svals[0] > 3.0
    assert svals[1] > 10.0
    assert svals[2] > 3.0
    assert svals[3] < -1.0


def test_part_context_builder_direct() -> None:
    with Part(k=3.0) as p:
        p.add(ksdf.box(60.0, 60.0, 20.0, align=(Align.CENTER, Align.CENTER, Align.MIN)))
        p.add(ksdf.cylinder(15.0, 40.0, align=(Align.CENTER, Align.CENTER, Align.MIN)))
        p.sub(ksdf.cylinder(6.0, 50.0, align=(Align.CENTER, Align.CENTER, Align.MIN)), k=0.0)
    # Smooth union on coplanar z=0 pads z_min by 0.25*k; flat_bottom(0.0) trims cleanly back to z=0
    assert p.result.z_min == pytest.approx(-0.75)
    res = p.result.flat_bottom(0.0)
    assert res.z_min == pytest.approx(0.0)
    assert res.z_max == pytest.approx(40.0)
    assert float(res(np.array([[0.0, 0.0, 10.0]]))[0]) > 1.0  # drilled center is empty


def test_sandbox_v21_full_script_and_exact_cutters() -> None:
    script = """
def build(sdf, m3d, params, box):
    outer = [(36.0, 0.0), (60.0, 65.0), (54.0, 130.0), (34.0, 190.0), (42.0, 220.0)]
    vessel = sdf.revolve(outer, smooth_profile=True)
    flute = sdf.cylinder(7.0, 185.0, center=(54.0, 0.0, 105.0)).circular_array(10).twist(0.4)
    ribs = flute.intersect(vessel.dilate(4.0), k=3.0)

    with sdf.Part(k=3.0) as p:
        p.add(vessel.hollow(9.0, open_top=True, bottom_thickness=12.0, k=1.5))
        p.add(ribs, k=3.0)
        lug = sdf.Pos(0.0, 0.0, 0.0) * sdf.box(24.0, 24.0, 20.0, align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN))
        p.add(lug.attach_to(vessel, side="+x", overlap=8.0), k=2.0)

    body = sdf.to_manifold(p.result, resolution=56)
    # Exact cylinder uses the same (radius, height) order as sdf.cylinder
    bore = sdf.exact_cylinder(4.0, 40.0, center=p.result.face_center("+x"))
    hole = sdf.Pos(-8.0, 0.0, 0.0) * bore
    return body - hole
"""
    man = execute_sdf_script(script, resolution=56)
    assert man.num_tri() > 800
    assert man.volume() > 0.0
    assert len(man.decompose()) == 1


def test_sandbox_blocks_mutation_on_v21_proxies() -> None:
    bad_part_mutation = """
def build(sdf, m3d, params, box):
    with sdf.Part() as p:
        p.evil = 123
        p.add(sdf.box(20.0, 20.0, 20.0))
    return p.result
"""
    with pytest.raises(SdfSandboxViolationError):
        execute_sdf_script(bad_part_mutation)

    bad_tf_attr = """
def build(sdf, m3d, params, box):
    t = sdf.Pos(1.0, 2.0, 3.0)
    return t.nonexistent
"""
    with pytest.raises(SdfSandboxViolationError):
        execute_sdf_script(bad_tf_attr)


def test_disconnected_component_diagnostics_and_keep_largest() -> None:
    main = ksdf.sphere(30.0, center=(0.0, 0.0, 0.0))
    stray = ksdf.sphere(8.0, center=(55.0, 0.0, 0.0))
    both = main | stray

    man_all, stats_all = sdf_to_manifold_with_stats(both, resolution=48, keep_largest_component=False)
    assert stats_all["num_components"] == 2
    assert stats_all["raw_num_components"] == 2
    assert len(stats_all["component_volumes_mm3"]) == 2
    assert stats_all["warnings"] and "disconnected components" in stats_all["warnings"][0]
    assert len(man_all.decompose()) == 2

    man_clean, stats_clean = sdf_to_manifold_with_stats(both, resolution=48, keep_largest_component=True)
    assert stats_clean["num_components"] == 1
    assert stats_clean["raw_num_components"] == 2
    assert stats_clean["warnings"] and "Removed 1 disconnected" in stats_clean["warnings"][0]
    assert len(man_clean.decompose()) == 1
    assert man_clean.volume() < man_all.volume()


def test_sdk_docs_reflect_v21_surface() -> None:
    ref = get_sdk_reference()
    assert ref["engine"]["version"] == ksdf.__version__
    md = format_sdk_reference_markdown(ref)
    for token in ("sdf.Part", "sdf.Pos", "sdf.Align", ".hollow(", "sdf.exact_cylinder", ".attach_to(", "sdf.stack("):
        assert token in md, f"Expected {token!r} in v2.1 SDK markdown reference"
