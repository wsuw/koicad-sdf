from __future__ import annotations

import math

import numpy as np
import pytest

from koicad_sdf import (
    Bounds3,
    box,
    capped_cone,
    capsule,
    cylinder,
    diamond_tpms,
    ellipsoid,
    gyroid,
    plane,
    rounded_box,
    schwarz_p,
    slab,
    smooth_diff,
    smooth_intersect,
    smooth_union,
    sphere,
    spline_tube,
    stack_z,
    tapered_capsule,
    torus,
    union_all,
)


def test_primitive_bounds_and_unbounded() -> None:
    b = box((20, 30, 40), center=(5, -5, 10))
    assert b.bounds == Bounds3((-5.0, -20.0, -10.0), (15.0, 10.0, 30.0))
    assert b.size == (20.0, 30.0, 40.0)
    assert b.center == (5.0, -5.0, 10.0)
    assert b.z_min == -10.0 and b.z_max == 30.0
    assert gyroid().bounds is None
    assert schwarz_p().bounds is None
    assert diamond_tpms().bounds is None
    assert plane().bounds is None
    assert slab(x0=-5, x1=5, y0=-4, y1=4, z0=0, z1=10).bounds == Bounds3(
        (-5, -4, 0), (5, 4, 10)
    )
    assert slab(z0=0).bounds is None

    assert sphere(10.0, center=(1, 2, 3)).bounds == Bounds3(
        (-9.0, -8.0, -7.0), (11.0, 12.0, 13.0)
    )
    assert ellipsoid((10.0, 20.0, 5.0), center=(1, 0, -2)).bounds == Bounds3(
        (-9.0, -20.0, -7.0), (11.0, 20.0, 3.0)
    )
    assert rounded_box((20.0, 10.0, 6.0), 2.0, center=(0, 0, 3)).bounds == Bounds3(
        (-10.0, -5.0, 0.0), (10.0, 5.0, 6.0)
    )
    assert cylinder(12.0, 30.0, center=(0, 0, 15)).bounds == Bounds3(
        (-12.0, -12.0, 0.0), (12.0, 12.0, 30.0)
    )
    assert capped_cone(15.0, 6.0, 30.0, center=(0, 0, 15)).bounds == Bounds3(
        (-15.0, -15.0, 0.0), (15.0, 15.0, 30.0)
    )
    assert capsule((0, 0, 0), (10, 0, 20), 5.0).bounds == Bounds3(
        (-5.0, -5.0, -5.0), (15.0, 5.0, 25.0)
    )
    assert tapered_capsule((0, 0, 0), (0, 0, 30), 10.0, 4.0).bounds == Bounds3(
        (-10.0, -10.0, -10.0), (10.0, 10.0, 34.0)
    )
    assert torus(20.0, 5.0, center=(1, 2, 3)).bounds == Bounds3(
        (-24.0, -23.0, -2.0), (26.0, 27.0, 8.0)
    )
    st = spline_tube([(0, 0, 0), (10, 0, 20)], radius=4.0, samples_per_seg=4)
    assert st.bounds is not None and st.bounds.is_valid
    assert st.bounds.z_min <= -4.0 + 1e-6 and st.bounds.z_max >= 24.0 - 1e-6


def test_stack_z_smooth_union_preserves_ground_z_min() -> None:
    foot = cylinder(30.0, 40.0)
    body = cylinder(50.0, 100.0)
    neck = cylinder(22.0, 60.0)
    vase = stack_z([foot, body, neck], overlap=5.0, k=16.0, z0=0.0)
    assert vase.z_min == pytest.approx(0.0, abs=1e-6)
    assert vase.z_max == pytest.approx(40.0 + 100.0 + 60.0 - 10.0, abs=1e-6)
    # Verify actual SDF at z=0 center is <= 0 and at z=-2 is > 0
    vals = vase(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -2.0]]))
    assert vals[0] <= 1e-6 and vals[1] > 1.5


def test_smooth_union_face_proximity_rule() -> None:
    # Two spheres with identical y/z faces (distance 0 < k=8) but separated x faces (distance 10 >= k=8)
    a = sphere(10.0, center=(-5.0, 0.0, 0.0))
    b = sphere(10.0, center=(5.0, 0.0, 0.0))
    u = a.union(b, k=8.0)
    assert u.bounds is not None
    # X faces are 10 mm apart (>= 8) -> no padding
    assert u.bounds.x_min == pytest.approx(-15.0)
    assert u.bounds.x_max == pytest.approx(15.0)
    # Y and Z faces coincide (distance 0 < 8) -> padded by 0.25 * 8 = 2.0
    assert u.bounds.y_min == pytest.approx(-12.0)
    assert u.bounds.y_max == pytest.approx(12.0)
    assert u.bounds.z_min == pytest.approx(-12.0)
    assert u.bounds.z_max == pytest.approx(12.0)


def test_slab_and_plane_diff_clips_bounds() -> None:
    cyl = cylinder(30.0, 100.0, center=(0, 0, 50.0))
    cut = cyl - slab(z0=80.0)
    assert cut.z_max == pytest.approx(80.0)
    assert cut.z_min == pytest.approx(0.0)

    cut_bot = cyl - slab(z1=15.0)
    assert cut_bot.z_min == pytest.approx(15.0)
    assert cut_bot.z_max == pytest.approx(100.0)

    cut_p = cyl.intersect(plane((0, 0, 1), (0, 0, 70.0)))
    assert cut_p.z_max == pytest.approx(70.0)
    assert cut_p.z_min == pytest.approx(0.0)

    # Commutative intersect and plane diff
    cut_p_rev = plane((0, 0, 1), (0, 0, 70.0)).intersect(cyl)
    assert cut_p_rev.z_max == pytest.approx(70.0)

    cut_p_diff = cyl.diff(plane((0, 0, 1), (0, 0, 25.0)))
    assert cut_p_diff.z_min == pytest.approx(25.0)
    assert cut_p_diff.z_max == pytest.approx(100.0)

    # Translated slab/plane still clips cleanly
    cut_t = cyl - slab(z0=0.0).translate((0.0, 0.0, 60.0))
    assert cut_t.z_max == pytest.approx(60.0)

    # Intersecting bounded with unbounded non-clipping shape preserves finite bound
    lat = cyl & gyroid()
    assert lat.bounds == cyl.bounds


def test_transform_bounds_propagation() -> None:
    b = box((20.0, 10.0, 30.0), center=(0.0, 0.0, 15.0))
    assert b.translate((5.0, -2.0, 10.0)).bounds == Bounds3(
        (-5.0, -7.0, 10.0), (15.0, 3.0, 40.0)
    )
    rot90 = b.rotate(90.0, "z")
    assert rot90.bounds is not None
    assert rot90.size == pytest.approx((10.0, 20.0, 30.0), abs=1e-6)

    sc = b.scale((2.0, 0.5, 1.0), center=(0.0, 0.0, 0.0))
    assert sc.bounds == Bounds3((-20.0, -2.5, 0.0), (20.0, 2.5, 30.0))

    mir = sphere(5.0, center=(12.0, 0.0, 0.0)).mirror("x", 0.0)
    assert mir.bounds == Bounds3((-17.0, -5.0, -5.0), (17.0, 5.0, 5.0))

    ref = sphere(5.0, center=(12.0, 0.0, 0.0)).reflect("x", 0.0)
    assert ref.bounds == Bounds3((-17.0, -5.0, -5.0), (-7.0, 5.0, 5.0))

    assert sphere(10.0).dilate(2.0).bounds == Bounds3((-12.0, -12.0, -12.0), (12.0, 12.0, 12.0))
    assert sphere(10.0).shell(4.0).bounds == Bounds3((-12.0, -12.0, -12.0), (12.0, 12.0, 12.0))
    assert sphere(10.0).noise(amplitude_mm=1.5).bounds == Bounds3(
        (-11.5, -11.5, -11.5), (11.5, 11.5, 11.5)
    )
    assert sphere(10.0).erode(2.0).bounds == Bounds3((-10.0, -10.0, -10.0), (10.0, 10.0, 10.0))

    tw = box((20.0, 10.0, 40.0)).twist(2.0)
    r_tw = math.hypot(10.0, 5.0)
    assert tw.bounds is not None
    assert tw.bounds.x_max == pytest.approx(r_tw)
    assert tw.bounds.z_min == pytest.approx(-20.0)

    tap = box((20.0, 20.0, 40.0), center=(0, 0, 20)).taper_z(1.0, 2.0, 0.0, 40.0)
    assert tap.bounds == Bounds3((-20.0, -20.0, 0.0), (20.0, 20.0, 40.0))

    bent = box((10.0, 10.0, 50.0), center=(0, 0, 25)).bend(45.0, 50.0, axis="x")
    assert bent.bounds is not None and bent.bounds.is_valid
    assert bent.bounds.x_max > 15.0
    assert box((10.0, 10.0, 50.0)).bend(200.0, 50.0, axis="x").bounds is None

    ca = sphere(4.0, center=(20.0, 0.0, 0.0)).circular_array(6)
    r_ca = math.hypot(24.0, 4.0)
    assert ca.bounds is not None
    assert ca.bounds.x_min == pytest.approx(-r_ca)
    assert ca.bounds.x_max == pytest.approx(r_ca)

    rep_fin = sphere(4.0).repeat((12.0, 12.0, 0.0), count=(2, 2, 1))
    assert rep_fin.bounds == Bounds3((-10.0, -10.0, -4.0), (10.0, 10.0, 4.0))
    rep_inf = sphere(4.0).repeat((12.0, 0.0, 0.0))
    assert rep_inf.bounds is None


def test_bounds_helpers_direct() -> None:
    from koicad_sdf.bounds import (
        clip_bounds_axis_plane,
        clip_bounds_slab,
        intersect_bounds,
        parse_box_bounds,
        transform_bounds_bend,
        transform_bounds_circular_array,
        transform_bounds_mirror,
        transform_bounds_pad,
        transform_bounds_reflect,
        transform_bounds_repeat,
        transform_bounds_rotate,
        transform_bounds_scale,
        transform_bounds_taper_z,
        transform_bounds_translate,
        transform_bounds_twist,
        union_bounds,
    )

    a = Bounds3((0, 0, 0), (10, 10, 10))
    b = Bounds3((20, 0, 0), (30, 10, 10))
    assert a.is_valid
    empty = intersect_bounds(a, b)
    assert empty is not None and not empty.is_valid
    # Scaling an empty/invalid bound must preserve is_valid is False
    scaled_empty = transform_bounds_scale(empty, 2.0)
    assert scaled_empty is not None and scaled_empty.is_valid is False
    disjoint_scaled = (box(10.0) & box(10.0, center=(100.0, 0.0, 0.0))).scale(2.0)
    assert disjoint_scaled.bounds is not None and disjoint_scaled.bounds.is_valid is False
    assert union_bounds(a, None) is None
    assert clip_bounds_slab(a, z0=2.0, z1=8.0) == Bounds3((0, 0, 2), (10, 10, 8))
    assert clip_bounds_axis_plane(a, (0, 0, 1), (0, 0, 6), keep_negative=True) == Bounds3(
        (0, 0, 0), (10, 10, 6)
    )
    assert clip_bounds_axis_plane(a, (0, 0, 1), (0, 0, 6), keep_negative=False) == Bounds3(
        (0, 0, 6), (10, 10, 10)
    )
    # Non-axis plane leaves bounds unchanged
    assert clip_bounds_axis_plane(a, (1, 1, 0), (0, 0, 0)) == a
    assert parse_box_bounds({"min": (0, 0, 0), "max": (10, 10, 10)}) == a
    assert parse_box_bounds(((0, 0, 0), (10, 10, 10))) == a
    assert parse_box_bounds(a) == a

    # Verify all transform helpers handle None cleanly
    assert transform_bounds_translate(None, (1, 2, 3)) is None
    assert transform_bounds_rotate(None, 45.0, "z") is None
    assert transform_bounds_scale(None, 2.0) is None
    assert transform_bounds_mirror(None, "x") is None
    assert transform_bounds_reflect(None, "x") is None
    assert transform_bounds_pad(None, 2.0) is None
    assert transform_bounds_taper_z(None, 1.0, 2.0, 0.0, 10.0) is None
    assert transform_bounds_twist(None, 1.0) is None
    assert transform_bounds_bend(None, 30.0, 20.0) is None
    assert transform_bounds_circular_array(None, 4) is None
    assert transform_bounds_repeat(None, 10.0, 2) is None


def test_align_sit_on_and_fit_box() -> None:
    base = box((100, 80, 20)).align(z="min", to=(0, 0, 0))
    assert base.z_min == pytest.approx(0.0) and base.z_max == pytest.approx(20.0)

    top = sphere(15.0).sit_on(base, overlap=2.0).center_xy(10.0, -5.0)
    assert top.z_min == pytest.approx(18.0)
    assert top.center[0] == pytest.approx(10.0) and top.center[1] == pytest.approx(-5.0)

    on_floor = sphere(10.0).sit_on(5.0)
    assert on_floor.z_min == pytest.approx(5.0)

    fitted = (base | top).fit_box(
        {"min": (-40, -40, 10), "max": (40, 40, 90)},
        margin=5.0,
        keep_aspect=True,
        anchor_z="min",
    )
    assert fitted.z_min == pytest.approx(15.0, abs=1e-5)
    assert fitted.bounds is not None
    assert fitted.bounds.x_min >= -35.0 - 1e-5 and fitted.bounds.x_max <= 35.0 + 1e-5

    fitted_stretch = box((10, 20, 30)).fit_box(
        ((-50, -25, 0), (50, 25, 80)),
        margin=0.0,
        keep_aspect=False,
        anchor_z="center",
    )
    assert fitted_stretch.bounds is not None
    assert fitted_stretch.size == pytest.approx((100.0, 50.0, 80.0), abs=1e-5)
    assert fitted_stretch.center == pytest.approx((0.0, 0.0, 40.0), abs=1e-5)


def test_unbounded_layout_raises_clear_error() -> None:
    with pytest.raises(ValueError, match="unbounded"):
        gyroid().align(z="min")
    with pytest.raises(ValueError, match="unbounded"):
        _ = gyroid().size
    with pytest.raises(ValueError, match="unbounded"):
        sphere(10.0).sit_on(gyroid())
    with pytest.raises(ValueError, match="unbounded"):
        gyroid().fit_box({"min": (0, 0, 0), "max": (10, 10, 10)})


def test_tight_bounds_after_rotation() -> None:
    rotated = box((100, 20, 20)).rotate(45.0, "z")
    tb = rotated.tight_bounds(resolution=28)
    assert tb.z_min == pytest.approx(-10.0, abs=2.5)
    assert tb.z_max == pytest.approx(10.0, abs=2.5)
    assert tb.z_min <= -10.0 + 1e-6 and tb.z_max >= 10.0 - 1e-6
    # Sphere rotated 45 deg around all axes has inflated AABB; tight_bounds shrinks it back
    # conservatively (padded by 1.0 * step so true extents [-15, 15] remain enclosed)
    rot_s = sphere(15.0).rotate(45.0, "z").rotate(45.0, "x")
    assert rot_s.bounds is not None and rot_s.bounds.x_max > 20.0
    tb_s = rot_s.tight_bounds(resolution=24)
    assert tb_s.x_max >= 15.0 and tb_s.x_min <= -15.0
    assert tb_s.x_max == pytest.approx(15.0, abs=3.0)
    assert tb_s.x_min == pytest.approx(-15.0, abs=3.0)


def test_primitives_preserve_float32_dtype() -> None:
    pts32 = np.array(
        [[0.0, 0.0, 0.0], [3.0, -4.0, 5.0], [-2.5, 1.5, 7.0]],
        dtype=np.float32,
    )
    pts64 = pts32.astype(np.float64)

    shapes = [
        sphere(10.0, center=(1, 2, 3)),
        ellipsoid((10.0, 8.0, 6.0), center=(1, 2, 3)),
        box((10.0, 8.0, 6.0), center=(1, 2, 3)),
        rounded_box((10.0, 8.0, 6.0), 1.5, center=(1, 2, 3)),
        cylinder(5.0, 10.0, center=(1, 2, 3)),
        capped_cone(8.0, 4.0, 10.0, center=(1, 2, 3)),
        capsule((0, 0, 0), (5, 5, 5), 3.0),
        tapered_capsule((0, 0, 0), (0, 0, 10), 4.0, 2.0),
        torus(10.0, 2.0, center=(1, 2, 3)),
        plane((0, 0, 1), (0, 0, 2)),
        slab(x0=-5, x1=5, z0=0),
        spline_tube([(0, 0, 0), (5, 5, 10)], radius=2.0, samples_per_seg=3),
        gyroid(),
        schwarz_p(),
        diamond_tpms(),
        # Transforms & CSG
        box(10.0).translate((1, 2, 3)),
        box(10.0).rotate(30.0, "z", center=(1, 0, 0)),
        box(10.0).scale((1.2, 1.0, 0.8), center=(1, 0, 0)),
        box(10.0).mirror("x", 1.0),
        box(10.0).reflect("y", -1.0),
        box(10.0).shell(2.0),
        box(10.0).dilate(1.0),
        box(10.0).erode(1.0),
        box(10.0).twist(2.0),
        box(10.0).bend(30.0, 20.0, axis="x"),
        box(10.0).taper_z(1.0, 0.5, -5.0, 5.0),
        box(10.0).taper_z(1.0, 0.5, 0.0, 0.0),
        box(10.0).repeat((12.0, 12.0, 0.0), count=(2, 2, 1)),
        box(10.0).circular_array(4),
        box(10.0).noise(1.0, 10.0, seed=7),
        smooth_union(sphere(5.0), box(6.0), k=2.0),
        smooth_diff(sphere(5.0), box(6.0), k=2.0),
        smooth_intersect(sphere(5.0), box(6.0), k=2.0),
        union_all([sphere(4.0), box(5.0), cylinder(3.0, 6.0)], k=1.0),
    ]

    for shape in shapes:
        out32 = shape(pts32)
        assert out32.dtype == np.float32
        # Verify internal _fn itself did not silently upcast to float64
        raw32 = shape._fn(pts32)
        assert raw32.dtype == np.float32
        out64 = shape(pts64)
        assert out64.dtype == np.float64
        np.testing.assert_allclose(out32, out64, rtol=1e-4, atol=1e-4)
