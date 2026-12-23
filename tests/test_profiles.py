from __future__ import annotations

import math

import numpy as np
import pytest

from koicad_sdf import extrude_polygon, loft_sections, revolve, sdf_to_manifold


# ---------------------------------------------------------------------------
# Brief-specified core tests
# ---------------------------------------------------------------------------


def test_revolve_outer_contour_matches_cylinder_volume() -> None:
    shape = revolve([(25.0, 0.0), (25.0, 80.0)], close_to_axis=True)
    assert shape.bounds is not None
    assert shape.bounds.z_min == pytest.approx(0.0)
    assert shape.bounds.z_max == pytest.approx(80.0)
    assert shape.bounds.x_max == pytest.approx(25.0)
    man = sdf_to_manifold(shape, (-30, -30, -5), (30, 30, 85), resolution=64)
    expected = math.pi * 25.0 * 25.0 * 80.0
    assert abs(man.volume() - expected) / expected < 0.03


def test_revolve_closed_hollow_wall_loop() -> None:
    wall = [
        (20.0, 0.0),
        (30.0, 0.0),
        (40.0, 60.0),
        (32.0, 100.0),
        (26.0, 100.0),
        (32.0, 60.0),
        (20.0, 10.0),
    ]
    vessel = revolve(wall, close_to_axis=False, smooth_profile=False)
    # Center cavity at z=50 must be outside (>0); wall midpoint at r=36, z=60 must be inside (<0)
    vals = vessel(np.array([[0.0, 0.0, 50.0], [36.0, 0.0, 60.0]], dtype=np.float32))
    assert vals.dtype == np.float32
    assert vals[0] > 5.0 and vals[1] < -1.0


def test_extrude_polygon_cw_and_concave_l_shape() -> None:
    # L-shape specified in clockwise order
    l_pts_cw = [(0, 0), (0, 60), (20, 60), (20, 20), (60, 20), (60, 0)]
    shape = extrude_polygon(l_pts_cw, height=20.0, bevel=2.0)
    assert shape.bounds is not None
    assert shape.bounds.size == pytest.approx((60.0, 60.0, 20.0))
    # Inside arm vs concave cutout corner
    vals = shape(np.array([[10.0, 40.0, 0.0], [45.0, 45.0, 0.0]]))
    assert vals[0] < -2.0 and vals[1] > 15.0
    man = sdf_to_manifold(shape, (-5, -5, -15), (65, 65, 15), resolution=56)
    assert man.volume() > 0.0


def test_loft_sections_splayed_leg_no_pinch() -> None:
    # Splayed chair leg: offset shifts 60mm (> r0 + r1 = 34mm) across 120mm height
    leg = loft_sections(
        [
            {"z": 0.0, "circle": 14.0, "offset": (0.0, 0.0)},
            {"z": 60.0, "ellipse": (18.0, 15.0), "offset": (30.0, 0.0), "angle_deg": 15.0},
            {
                "z": 120.0,
                "rect": (40.0, 32.0),
                "radius": 6.0,
                "offset": (60.0, 0.0),
                "angle_deg": 30.0,
            },
        ],
        interp="catmull_rom",
    )
    # Centerline midpoint (30, 0, 60) and quarter points must be strictly inside (< -5 mm)
    vals = leg(np.array([[15.0, 0.0, 30.0], [30.0, 0.0, 60.0], [45.0, 0.0, 90.0]]))
    assert np.all(vals < -5.0)
    man = sdf_to_manifold(leg, (-25, -30, -5), (90, 30, 125), resolution=64)
    assert man.num_tri() > 200 and man.volume() > 50_000.0


def test_loft_sections_polygon_and_smooth_mode() -> None:
    tri = [(0, 20), (-18, -12), (18, -12)]
    shape = loft_sections(
        [
            {"z": 0.0, "polygon": tri},
            {"z": 80.0, "circle": 18.0},
        ],
        interp="smooth",
    )
    man = sdf_to_manifold(shape, (-25, -25, -5), (25, 25, 85), resolution=56)
    assert man.volume() > 30_000.0


# ---------------------------------------------------------------------------
# Additional coverage: smooth revolve, winding invariance, dtypes, bounds, validation
# ---------------------------------------------------------------------------


def test_revolve_smooth_profile_center_and_dtypes() -> None:
    outer = [(18.0, 0.0), (42.0, 40.0), (22.0, 90.0), (30.0, 120.0)]
    vase = revolve(
        outer,
        close_to_axis=True,
        smooth_profile=True,
        samples_per_seg=8,
        center=(10.0, -5.0, 20.0),
    )
    assert vase.bounds is not None
    # Smooth Catmull-Rom profile may bulge slightly beyond raw control points;
    # bounds must contain the sampled profile including center shift.
    assert vase.bounds.x_min <= 10.0 - 42.0 + 1e-6
    assert vase.bounds.x_max >= 10.0 + 42.0 - 1e-6
    assert vase.bounds.y_min <= -5.0 - 42.0 + 1e-6
    assert vase.bounds.y_max >= -5.0 + 42.0 - 1e-6
    assert vase.bounds.z_min <= 20.0 + 1e-6
    assert vase.bounds.z_max >= 140.0 - 1e-6

    pts32 = np.array([[10.0, -5.0, 60.0], [100.0, -5.0, 60.0]], dtype=np.float32)
    pts64 = pts32.astype(np.float64)
    v32 = vase(pts32)
    v64 = vase(pts64)
    assert v32.dtype == np.float32
    assert v64.dtype == np.float64
    assert v32[0] < -10.0 and v32[1] > 30.0
    assert np.allclose(v32, v64, atol=1e-4)

    # Also test smooth_profile=True with close_to_axis=False (closed torus-like ring)
    ring_loop = [(30.0, 0.0), (40.0, 10.0), (30.0, 20.0), (20.0, 10.0)]
    ring = revolve(ring_loop, close_to_axis=False, smooth_profile=True, samples_per_seg=6)
    assert ring.bounds is not None
    ring_vals = ring(np.array([[0.0, 0.0, 10.0], [30.0, 0.0, 10.0]], dtype=np.float32))
    assert ring_vals.dtype == np.float32
    assert ring_vals[0] > 10.0 and ring_vals[1] < -5.0


def test_revolve_validation() -> None:
    with pytest.raises(ValueError):
        revolve([(10.0, 0.0)], close_to_axis=True)
    with pytest.raises(ValueError):
        revolve([(10.0, 0.0), (20.0, 10.0)], close_to_axis=False)
    with pytest.raises(ValueError):
        revolve([(-5.0, 0.0), (10.0, 20.0)], close_to_axis=True)
    with pytest.raises(ValueError):
        revolve([(10.0, 0.0), (10.0, 20.0)], samples_per_seg=0)


def test_extrude_polygon_winding_invariance_bevel_center_and_dtypes() -> None:
    l_cw = [(0.0, 0.0), (0.0, 60.0), (20.0, 60.0), (20.0, 20.0), (60.0, 20.0), (60.0, 0.0)]
    l_ccw = list(reversed(l_cw))

    s_cw = extrude_polygon(l_cw, height=20.0, bevel=3.0, center=(5.0, -10.0, 15.0))
    s_ccw = extrude_polygon(l_ccw, height=20.0, bevel=3.0, center=(5.0, -10.0, 15.0))

    assert s_cw.bounds == s_ccw.bounds
    assert s_cw.bounds is not None
    assert s_cw.bounds.bmin == pytest.approx((5.0, -10.0, 5.0))
    assert s_cw.bounds.bmax == pytest.approx((65.0, 50.0, 25.0))

    pts64 = np.array(
        [
            [15.0, 30.0, 15.0],  # inside arm
            [50.0, 35.0, 15.0],  # outside concave region
            [5.0, -10.0, 25.0],  # beveled corner (outside due to bevel)
            [15.0, 0.0, 25.0],   # top face center (on surface = 0)
            [5.0, 10.0, 15.0],   # outer side wall midpoint (on surface = 0)
        ],
        dtype=np.float64,
    )
    v_cw = s_cw(pts64)
    v_ccw = s_ccw(pts64)
    assert v_cw.dtype == np.float64
    assert np.allclose(v_cw, v_ccw, atol=1e-12)
    # Bevel preserves outer height and outer planar wall positions
    assert abs(v_cw[3]) < 1e-6
    assert abs(v_cw[4]) < 1e-6
    # Corner is rounded inward by bevel
    assert v_cw[2] > 0.5

    v32 = s_cw(pts64.astype(np.float32))
    assert v32.dtype == np.float32
    assert np.allclose(v32, v_cw, atol=1e-4)


def test_extrude_polygon_validation() -> None:
    with pytest.raises(ValueError):
        extrude_polygon([(0, 0), (10, 0)], height=10.0)
    with pytest.raises(ValueError):
        extrude_polygon([(0, 0), (10, 0), (0, 10)], height=0.0)
    with pytest.raises(ValueError):
        extrude_polygon([(0, 0), (10, 0), (0, 10)], height=10.0, bevel=-1.0)


def test_loft_sections_modes_dtypes_bounds_and_validation() -> None:
    # Catmull-Rom with non-monotone offset so spline overshoots control X slightly
    sections = [
        {"z": 0.0, "circle": 10.0, "offset": (0.0, 0.0)},
        {"z": 40.0, "rect": (24.0, 16.0), "radius": 3.0, "offset": (30.0, 0.0), "angle_deg": 45.0},
        {"z": 80.0, "ellipse": (14.0, 10.0), "offset": (30.0, 0.0), "angle_deg": 0.0},
        {"z": 120.0, "circle": 10.0, "offset": (0.0, 0.0)},
    ]
    shape_cr = loft_sections(sections, interp="catmull_rom", center=(5.0, -5.0, 10.0))
    shape_lin = loft_sections(sections, interp="linear", center=(5.0, -5.0, 10.0))

    assert shape_cr.bounds is not None
    assert shape_lin.bounds is not None
    assert shape_cr.bounds.z_min == pytest.approx(10.0)
    assert shape_cr.bounds.z_max == pytest.approx(130.0)
    # At z_local = 60 (world z = 70), Catmull-Rom overshoots offset_x = 30 to 33.75
    assert shape_cr.bounds.x_max >= 5.0 + 33.75 + 10.0 - 1e-6

    pts32 = np.array(
        [
            [5.0, -5.0, 10.0 + 60.0],
            [5.0 + 33.75, -5.0, 10.0 + 60.0],
            [5.0 + 30.0, -5.0, 10.0 + 40.0],
        ],
        dtype=np.float32,
    )
    v32 = shape_cr(pts32)
    v64 = shape_cr(pts32.astype(np.float64))
    assert v32.dtype == np.float32
    assert v64.dtype == np.float64
    assert v32[1] < -5.0  # centerline overshoot midpoint is solidly inside
    assert v32[2] < -5.0
    assert np.allclose(v32, v64, atol=1e-4)

    # Validation checks
    with pytest.raises(ValueError):
        loft_sections([{"z": 0.0, "circle": 10.0}])
    with pytest.raises(ValueError):
        loft_sections([{"z": 10.0, "circle": 10.0}, {"z": 10.0, "circle": 12.0}])
    with pytest.raises(ValueError):
        loft_sections([{"z": 0.0, "circle": 10.0, "rect": (10.0, 10.0)}, {"z": 20.0, "circle": 10.0}])
    with pytest.raises(ValueError):
        loft_sections([{"z": 0.0}, {"z": 20.0, "circle": 10.0}])
    with pytest.raises(ValueError):
        loft_sections([{"z": 0.0, "circle": 10.0}, {"z": 20.0, "circle": 10.0}], interp="cubic")


def test_revolve_axis_sdf_exact_and_empty_batch_dtypes() -> None:
    cyl = revolve([(25.0, 0.0), (25.0, 80.0)], close_to_axis=True)
    # On the revolution axis inside the cylinder, SDF must be -25.0 (not 0.0!)
    axis_vals = cyl(np.array([[0.0, 0.0, 40.0], [0.0, 0.0, 75.0], [0.0, 0.0, 90.0]]))
    assert axis_vals == pytest.approx([-25.0, -5.0, 10.0], abs=1e-6)

    # Sub-1e-12 radial axis edges (is_axis=True) must not flip inside parity at r=0
    eps_axis_cyl = revolve(
        [(1e-13, 0.0), (25.0, 0.0), (25.0, 80.0), (1e-13, 80.0)],
        close_to_axis=False,
    )
    eps_vals = eps_axis_cyl(np.array([[0.0, 0.0, 40.0], [0.0, 0.0, 75.0], [0.0, 0.0, 90.0]]))
    assert eps_vals == pytest.approx([-25.0, -5.0, 10.0], abs=1e-6)

    ext = extrude_polygon([(0, 0), (20, 0), (20, 10), (0, 10)], height=10.0, bevel=1.0)
    lft = loft_sections([{"z": 0.0, "circle": 10.0}, {"z": 20.0, "circle": 12.0}])
    empty32 = np.empty((0, 3), dtype=np.float32)
    empty64 = np.empty((0, 3), dtype=np.float64)
    for shape in (cyl, ext, lft):
        r32 = shape(empty32)
        r64 = shape(empty64)
        assert r32.shape == (0,) and r32.dtype == np.float32
        assert r64.shape == (0,) and r64.dtype == np.float64
