from __future__ import annotations

import math

import manifold3d as m3d
import numpy as np
import pytest

from koicad_sdf import (
    OrganicMeshError,
    SDF3,
    box,
    gyroid,
    revolve,
    sdf_to_manifold,
    sdf_to_manifold_with_stats,
    sphere,
)


def _assert_valid_manifold(man: m3d.Manifold) -> None:
    assert man.status() == m3d.Error.NoError
    assert man.num_tri() > 0
    assert man.volume() > 0.0


def test_auto_bounding_without_explicit_bounds() -> None:
    s = sphere(25.0, center=(10.0, -5.0, 30.0))
    man = sdf_to_manifold(s, resolution=48)
    _assert_valid_manifold(man)
    bb = man.bounding_box()
    assert bb[0] == pytest.approx(-15.0, abs=1.5)
    assert bb[5] == pytest.approx(55.0, abs=1.5)
    with pytest.raises(OrganicMeshError, match="unbounded"):
        sdf_to_manifold(gyroid())


def test_auto_bounding_rejects_half_specified_bounds_and_invalid_pad() -> None:
    s = sphere(10.0)
    with pytest.raises(OrganicMeshError):
        sdf_to_manifold(s, bounds_min=(-15.0, -15.0, -15.0), bounds_max=None)
    with pytest.raises(OrganicMeshError):
        sdf_to_manifold(s, bounds_min=None, bounds_max=(15.0, 15.0, 15.0))
    with pytest.raises(OrganicMeshError):
        sdf_to_manifold(s, auto_pad_mm=-1.0)


def test_empty_volume_spatial_diagnostic_mentions_bounds_and_fit_box() -> None:
    s = sphere(10.0, center=(200.0, 0.0, 0.0))
    with pytest.raises(OrganicMeshError) as exc:
        sdf_to_manifold(s, (-20, -20, -20), (20, 20, 20), resolution=32)
    msg = str(exc.value)
    assert "shape_bounds" in msg and "fit_box" in msg
    assert "eval_bounds" in msg
    assert "align" in msg


def test_narrow_band_matches_dense_and_reduces_eval_points() -> None:
    vase = revolve(
        [(28, 0), (62, 70), (50, 150), (30, 220), (36, 240)],
        smooth_profile=True,
    )
    man_dense, st_dense = sdf_to_manifold_with_stats(
        vase,
        (-75, -75, -5),
        (75, 75, 245),
        resolution=96,
        narrow_band=False,
        project_steps=0,
        simplify_tol_mm=0.0,
    )
    man_nb, st_nb = sdf_to_manifold_with_stats(
        vase,
        (-75, -75, -5),
        (75, 75, 245),
        resolution=96,
        narrow_band=True,
        project_steps=0,
        simplify_tol_mm=0.0,
    )
    _assert_valid_manifold(man_dense)
    _assert_valid_manifold(man_nb)
    assert st_dense["narrow_band_used"] is False
    assert st_nb["narrow_band_used"] is True
    assert st_nb["total_voxels"] == st_dense["total_voxels"]
    assert st_nb["eval_points"] < st_dense["eval_points"] * 0.5
    assert abs(man_nb.volume() - man_dense.volume()) / man_dense.volume() < 0.005


def test_narrow_band_captures_small_feature_inside_coarse_cell() -> None:
    tiny = sphere(4.0, center=(3.0, -2.0, 5.0))
    man = sdf_to_manifold(
        tiny, (-80, -80, -80), (80, 80, 80), resolution=96, narrow_band=True
    )
    _assert_valid_manifold(man)
    assert man.volume() > 150.0


def test_narrow_band_no_block_boundary_seams_or_drift_on_clipped_solid() -> None:
    # Solid pierces the evaluation box so outer faces transition against the +1e3 halo.
    big = box((120.0, 120.0, 120.0))
    man_dense, _ = sdf_to_manifold_with_stats(
        big,
        (-40, -40, -40),
        (40, 40, 40),
        resolution=48,
        clip_to_box=True,
        narrow_band=False,
        project_steps=0,
        simplify_tol_mm=0.0,
    )
    man_nb, _ = sdf_to_manifold_with_stats(
        big,
        (-40, -40, -40),
        (40, 40, 40),
        resolution=48,
        clip_to_box=True,
        narrow_band=True,
        project_steps=0,
        simplify_tol_mm=0.0,
    )
    _assert_valid_manifold(man_dense)
    _assert_valid_manifold(man_nb)
    assert abs(man_nb.volume() - man_dense.volume()) / man_dense.volume() < 1e-4


def test_narrow_band_non_lipschitz_twist_matches_dense() -> None:
    twisted = box((24.0, 12.0, 80.0)).twist(2.5)
    man_dense, _ = sdf_to_manifold_with_stats(
        twisted,
        (-28, -28, -45),
        (28, 28, 45),
        resolution=64,
        narrow_band=False,
        project_steps=0,
        simplify_tol_mm=0.0,
    )
    man_nb, st_nb = sdf_to_manifold_with_stats(
        twisted,
        (-28, -28, -45),
        (28, 28, 45),
        resolution=64,
        narrow_band=True,
        project_steps=0,
        simplify_tol_mm=0.0,
    )
    _assert_valid_manifold(man_dense)
    _assert_valid_manifold(man_nb)
    assert st_nb["narrow_band_used"] is True
    assert abs(man_nb.volume() - man_dense.volume()) / man_dense.volume() < 0.005


def test_gradient_projection_reduces_surface_residual() -> None:
    s = sphere(40.0)
    _, st0 = sdf_to_manifold_with_stats(
        s,
        (-50, -50, -50),
        (50, 50, 50),
        resolution=48,
        project_steps=0,
        simplify_tol_mm=0.0,
    )
    _, st2 = sdf_to_manifold_with_stats(
        s,
        (-50, -50, -50),
        (50, 50, 50),
        resolution=48,
        project_steps=2,
        simplify_tol_mm=0.0,
    )
    assert st2["max_abs_residual_mm"] < st0["max_abs_residual_mm"] * 0.25
    assert st2["mean_abs_residual_mm"] < st0["mean_abs_residual_mm"] * 0.25
    for key in (
        "eval_points",
        "total_voxels",
        "narrow_band_used",
        "eval_ms",
        "mc_ms",
        "project_ms",
        "mean_abs_residual_mm",
        "max_abs_residual_mm",
    ):
        assert key in st2


def test_gradient_projection_thin_shell_stays_watertight() -> None:
    thin = sphere(35.0).shell(3.5)
    man = sdf_to_manifold(
        thin, (-45, -45, -45), (45, 45, 45), resolution=64, project_steps=2
    )
    _assert_valid_manifold(man)
    assert man.volume() > 0.0 and man.num_tri() > 500


def test_high_resolution_cap_160_supported() -> None:
    s = sphere(30.0)
    man, stats = sdf_to_manifold_with_stats(
        s,
        (-40, -40, -40),
        (40, 40, 40),
        resolution=128,
        narrow_band=True,
        project_steps=1,
        simplify_tol_mm=0.1,
    )
    _assert_valid_manifold(man)
    assert stats["narrow_band_used"] is True
    assert stats["total_voxels"] == 128**3
    expected = (4.0 / 3.0) * math.pi * (30.0**3)
    assert abs(man.volume() - expected) / expected < 0.01


def test_gradient_projection_fallback_when_projected_mesh_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import koicad_sdf.mesh_engine as me

    def _bad_project(
        sdf,
        verts_mm: np.ndarray,
        spacing: np.ndarray,
        steps: int,
        *,
        freeze_mask=None,
    ) -> np.ndarray:
        return np.zeros_like(verts_mm, dtype=np.float32)

    monkeypatch.setattr(me, "_project_vertices_to_zero_level_set", _bad_project)
    man = sdf_to_manifold(
        sphere(25.0), (-35, -35, -35), (35, 35, 35), resolution=36, project_steps=2
    )
    _assert_valid_manifold(man)
    expected = (4.0 / 3.0) * math.pi * (25.0**3)
    assert abs(man.volume() - expected) / expected < 0.03


def test_auto_bounding_rejects_empty_invalid_bounds() -> None:
    disjoint = box((10.0, 10.0, 10.0)) & box((10.0, 10.0, 10.0), center=(100.0, 0.0, 0.0))
    with pytest.raises(OrganicMeshError, match="invalid/empty"):
        sdf_to_manifold(disjoint)


def _count_sentinel_crossing_mc_edges(padded: np.ndarray) -> int:
    """Count interior 6-adjacent edges that cross zero against a ±1e3 sentinel."""
    g = padded[1:-1, 1:-1, 1:-1]
    is_sent = np.abs(g) >= 999.0
    total = 0
    for a, b, sa, sb in (
        (g[:-1, :, :], g[1:, :, :], is_sent[:-1, :, :], is_sent[1:, :, :]),
        (g[:, :-1, :], g[:, 1:, :], is_sent[:, :-1, :], is_sent[:, 1:, :]),
        (g[:, :, :-1], g[:, :, 1:], is_sent[:, :, :-1], is_sent[:, :, 1:]),
    ):
        crossing = ((a <= 0.0) & (b > 0.0)) | ((a > 0.0) & (b <= 0.0))
        total += int(np.sum(crossing & (sa | sb)))
    return total


def test_narrow_band_steep_non_lipschitz_zero_sentinel_edges_and_matches_dense() -> None:
    import koicad_sdf.mesh_engine as me

    cases = [
        (
            box((60.0, 2.5, 80.0)).twist(6.0),
            (-36.0, -36.0, -45.0),
            (36.0, 36.0, 45.0),
            72,
        ),
        (
            sphere(30.0).noise(amplitude_mm=8.0, freq_mm=12.0),
            (-45.0, -45.0, -45.0),
            (45.0, 45.0, 45.0),
            64,
        ),
    ]
    for sdf, bmin_t, bmax_t, res in cases:
        bmin = np.asarray(bmin_t, dtype=np.float64)
        bmax = np.asarray(bmax_t, dtype=np.float64)
        dims, spacing, _ = me._compute_grid_shape(bmax - bmin, res, me._MAX_RESOLUTION)
        padded, _, used_nb = me._evaluate_padded_grid_narrow_band(
            sdf, bmin, bmax, dims, spacing
        )
        assert used_nb is True
        assert _count_sentinel_crossing_mc_edges(padded) == 0

        man_dense, _ = sdf_to_manifold_with_stats(
            sdf,
            bmin_t,
            bmax_t,
            resolution=res,
            narrow_band=False,
            project_steps=0,
            simplify_tol_mm=0.0,
        )
        man_nb, st_nb = sdf_to_manifold_with_stats(
            sdf,
            bmin_t,
            bmax_t,
            resolution=res,
            narrow_band=True,
            project_steps=0,
            simplify_tol_mm=0.0,
        )
        _assert_valid_manifold(man_dense)
        _assert_valid_manifold(man_nb)
        assert st_nb["narrow_band_used"] is True
        assert abs(man_nb.volume() - man_dense.volume()) / man_dense.volume() < 0.005


def test_narrow_band_captures_unbounded_small_feature() -> None:
    tiny_unbounded = SDF3(sphere(3.0, center=(3.0, -2.0, 5.0))._fn, None)
    man = sdf_to_manifold(
        tiny_unbounded,
        (-80.0, -80.0, -80.0),
        (80.0, 80.0, 80.0),
        resolution=96,
        narrow_band=True,
    )
    _assert_valid_manifold(man)
    assert man.volume() > 60.0


def test_narrow_band_all_blocks_active_fallback_reports_false() -> None:
    # A dense gyroid filling the box at res>=24 activates every coarse block and
    # falls back to dense evaluation; telemetry must report narrow_band_used=False.
    g = gyroid(period=12.0, thickness=3.0)
    man, stats = sdf_to_manifold_with_stats(
        g,
        (-30.0, -30.0, -30.0),
        (30.0, 30.0, 30.0),
        resolution=28,
        clip_to_box=True,
        narrow_band=True,
        project_steps=0,
    )
    _assert_valid_manifold(man)
    assert stats["total_voxels"] >= 24**3
    assert stats["narrow_band_used"] is False


def test_slender_floor_lamp_stem_and_thin_shade_stay_connected() -> None:
    """Regression: a tall slender floor lamp (1:3.76 aspect, r=15mm stem) must stay 1 connected body at res=72."""
    from koicad_sdf import box as sdf_box, cylinder, stack_z

    foot = revolve([(155.0, 0.0), (145.0, 24.0), (42.0, 46.0)], smooth_profile=True)
    stem = cylinder(15.0, 1180.0)
    shade_out = revolve([(200.0, 0.0), (185.0, 175.0), (110.0, 340.0)], smooth_profile=True)
    shade_in = revolve([(184.0, -6.0), (169.0, 175.0), (94.0, 346.0)], smooth_profile=True)
    # Spider hub & 3 radial spokes reaching r=193mm into the 184..200mm shade wall
    spider = sdf_box((386.0, 16.0, 26.0), center=(0.0, 0.0, 24.0)).circular_array(3)
    shade = shade_out.diff(shade_in, k=2.0).union(spider, k=4.0)
    lamp = stack_z([foot, stem, shade], overlap=22.0, k=8.0, z0=0.0)
    lamp = lamp.fit_box({"min": (-210.0, -210.0, 0.0), "max": (210.0, 210.0, 1580.0)}, anchor_z="min")

    man, stats = sdf_to_manifold_with_stats(
        lamp,
        (-210.0, -210.0, 0.0),
        (210.0, 210.0, 1580.0),
        resolution=72,
    )
    _assert_valid_manifold(man)
    assert stats["num_components"] == 1
    # Verify the mid-stem (z = 680..720) is physically solid (simplify collapses straight
    # vertical edges, so test true cross-section volume via manifold intersection).
    mid_slice = man ^ m3d.Manifold.cube((420.0, 420.0, 40.0), True).translate((0.0, 0.0, 700.0))
    assert mid_slice.volume() > 20_000.0



