"""TDD tests for koicad-sdf build123d-style optimizations and DAG memoization."""

from __future__ import annotations

import json
import math
from pathlib import Path

import manifold3d as m3d
import numpy as np
import pytest

import koicad_sdf as ksdf
from koicad_sdf import (
    Align,
    GridLocations,
    Locations,
    Part,
    PolarLocations,
    Pos,
    Rot,
    SDF3,
    execute_sdf_script,
    sdf_to_manifold_with_stats,
)
from koicad_sdf.cli import main as cli_main


def test_circular_array_auto_prevents_sector_seam_clipping() -> None:
    # A petal intentionally placed ON the 30-degree sector seam of a 6-fold array
    # previously got sliced/clipped by pure polar folding.
    petal = Pos(50.0, 0.0, 20.0) * ksdf.box(16.0, 12.0, 20.0)
    seam_petal = petal.rz(30.0)
    ring = seam_petal.circular_array(6)

    # All 6 copies at 30, 90, 150, 210, 270, 330 degrees must be solid at their centers
    check_pts = np.array(
        [
            [50.0 * math.cos(math.radians(30.0 + 60.0 * i)),
             50.0 * math.sin(math.radians(30.0 + 60.0 * i)),
             20.0]
            for i in range(6)
        ],
        dtype=np.float64,
    )
    vals = ring(check_pts)
    assert np.all(vals < -4.0), f"Expected solid centers at all 6 seam-placed copies, got {vals}"

    # start_angle rotates a centered shape cleanly without clipping
    centered = ksdf.box(14.0, 10.0, 12.0, center=(45.0, 0.0, 0.0))
    shifted = centered.circular_array(6, start_angle=30.0)
    shifted_pts = np.array(
        [
            [45.0 * math.cos(math.radians(30.0 + 60.0 * i)),
             45.0 * math.sin(math.radians(30.0 + 60.0 * i)),
             0.0]
            for i in range(6)
        ],
        dtype=np.float64,
    )
    assert np.all(shifted(shifted_pts) < -3.0)


def test_polar_and_grid_locations_algebra() -> None:
    # PolarLocations * SDF3
    peg = ksdf.cylinder(4.0, 12.0)
    ring = PolarLocations(30.0, 6, start_angle=15.0) * peg
    pts = np.array(
        [
            [30.0 * math.cos(math.radians(15.0 + 60.0 * i)),
             30.0 * math.sin(math.radians(15.0 + 60.0 * i)),
             0.0]
            for i in range(6)
        ],
        dtype=np.float64,
    )
    assert np.all(ring(pts) < -2.0)

    # GridLocations * SDF3 (2x3 grid spaced by 20x15 centered at origin)
    grid = GridLocations(20.0, 15.0, 2, 3) * ksdf.sphere(4.0)
    grid_pts = np.array(
        [
            [-10.0, -15.0, 0.0],
            [10.0, 0.0, 0.0],
            [10.0, 15.0, 0.0],
        ],
        dtype=np.float64,
    )
    assert np.all(grid(grid_pts) < -2.0)
    assert float(grid(np.array([[0.0, 0.0, 0.0]]))[0]) > 2.0

    # Locations * Manifold
    cyl = m3d.Manifold.cylinder(10.0, 3.0, 3.0, 24, True)
    man_pair = Locations((-15.0, 0.0, 0.0), (15.0, 0.0, 0.0)) * cyl
    assert isinstance(man_pair, m3d.Manifold)
    assert len(man_pair.decompose()) == 2


def test_part_context_on_face_and_polar() -> None:
    base = ksdf.cylinder(40.0, 20.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    nub = ksdf.sphere(6.0)
    with Part(k=2.0) as p:
        p.add(base)
        with p.on_face(base, "top"):
            with p.polar(radius=30.0, count=4, start_angle=0.0):
                p.add(nub)

    res = p.result
    assert res.z_min == pytest.approx(0.0, abs=1.0)
    assert res.z_max == pytest.approx(26.0, abs=1.0)
    top_nubs = np.array(
        [[30.0, 0.0, 20.0], [0.0, 30.0, 20.0], [-30.0, 0.0, 20.0], [0.0, -30.0, 20.0]],
        dtype=np.float64,
    )
    assert np.all(res(top_nubs) < -3.0)


def test_part_unified_hybrid_exact_manifold_booleans_in_sandbox() -> None:
    script = """
def build(sdf, m3d, params, box):
    base = sdf.cylinder(40.0, 30.0, align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN))
    with sdf.Part(k=3.0) as p:
        p.add(base)
        with p.on_face(base, "top", offset=-2.0):
            with p.polar(radius=28.0, count=6, start_angle=30.0):
                p.add(sdf.sphere(7.0))
        with p.on_face(base, "bottom"):
            p.sub(sdf.exact_cylinder(12.0, 20.0, align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN)))
            p.sub(sdf.exact_box(42.0, 6.0, 6.0, align=(sdf.Align.MIN, sdf.Align.CENTER, sdf.Align.MIN)))
    return p
"""
    man = execute_sdf_script(script, resolution=48)
    assert man.num_tri() > 400
    assert man.volume() > 0.0
    assert len(man.decompose()) == 1
    # Verify exact cylindrical bore removed material (volume < unbored cylinder + spheres)
    full_cyl_vol = math.pi * 40.0 * 40.0 * 30.0
    assert man.volume() < full_cyl_vol


def test_perforate_band_preserves_solid_rims() -> None:
    shell = ksdf.cylinder(45.0, 120.0, align=(Align.CENTER, Align.CENTER, Align.MIN)).hollow(
        10.0, open_top=True, open_bottom=True
    )
    perf = shell.perforate(ksdf.gyroid(period=26.0, thickness=5.0), z=(30.0, 90.0), k=2.0)

    # Bottom solid rim (z=15) and top solid rim (z=105) must stay completely solid around perimeter
    rim_pts = np.array(
        [
            [40.0 * math.cos(a), 40.0 * math.sin(a), z]
            for z in (15.0, 105.0)
            for a in np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)
        ],
        dtype=np.float64,
    )
    assert np.all(perf(rim_pts) < -1.0)

    # Mid band (z=60) must have both solid struts (<0) and open gyroid pores (>0)
    mid_pts = np.array(
        [
            [40.0 * math.cos(a), 40.0 * math.sin(a), 60.0]
            for a in np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)
        ],
        dtype=np.float64,
    )
    mid_vals = perf(mid_pts)
    assert np.any(mid_vals < -0.5) and np.any(mid_vals > 0.5)


def test_dag_memoization_eliminates_redundant_evaluations() -> None:
    calls = 0
    base = ksdf.cylinder(35.0, 100.0, align=(Align.CENTER, Align.CENTER, Align.MIN))

    def counted_fn(p: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        return base._fn(p)

    counted = SDF3(counted_fn, base.bounds)
    # Build a shared DAG referencing `counted` in 4 branches on the same input points
    shared = (
        counted.intersect(ksdf.slab(z0=0.0, z1=40.0))
        | counted.intersect(ksdf.slab(z0=35.0, z1=70.0))
        | counted.intersect(ksdf.slab(z0=65.0, z1=100.0))
        | counted.erode(5.0)
    )
    pts = np.zeros((16, 3), dtype=np.float32)
    with ksdf.eval_memo_context():
        _ = shared(pts)

    # Without memoization `counted_fn` would be called 4 times; with memoization exactly once!
    assert calls == 1

    # Regression: temporary SDF3 wrappers whose closures outlive them must never collide on node_id
    vessel = ksdf.cylinder(45.0, 120.0, align=(Align.CENTER, Align.CENTER, Align.MIN)).hollow(
        10.0, open_top=True, open_bottom=True
    )
    perf = vessel.perforate(ksdf.gyroid(period=26.0, thickness=5.0), z=(30.0, 90.0), k=2.0)
    probe = np.array(
        [[0.0, 0.0, 60.0], [40.0, 0.0, 60.0], [80.0, 0.0, 60.0], [40.0, 0.0, 15.0]],
        dtype=np.float32,
    )
    ref_vals = perf(probe)
    with ksdf.eval_memo_context():
        memo_vals = perf(probe)
    np.testing.assert_allclose(memo_vals, ref_vals, atol=1e-5)


def test_cli_build_reports_diagnostics(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script_path = tmp_path / "demo.py"
    out_path = tmp_path / "demo.glb"
    script_path.write_text(
        """
def build(sdf, m3d, params, box):
    return sdf.sphere(20.0)
""",
        encoding="utf-8",
    )
    rc = cli_main(["build", str(script_path), "--out", str(out_path), "--res", "32"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["watertight"] is True
    assert payload["num_components"] == 1
    assert payload["warnings"] == []
    assert "mean_abs_residual_mm" in payload
    assert "max_abs_residual_mm" in payload
