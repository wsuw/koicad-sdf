from __future__ import annotations

import math
import time

import manifold3d as m3d
import mcubes
import numpy as np
import pytest

from koicad_sdf import (
    OrganicMeshError,
    SDF3,
    apply_rigid_csg,
    arrays_to_manifold,
    box,
    capped_cone,
    capsule,
    cylinder,
    diamond_tpms,
    ellipsoid,
    expand_manifold_clearance,
    gyroid,
    manifold_to_arrays,
    plane,
    rounded_box,
    schwarz_p,
    sdf_to_manifold,
    slab,
    smooth_diff,
    smooth_intersect,
    smooth_union,
    sphere,
    spline_tube,
    tapered_capsule,
    torus,
    union_all,
)


def _assert_valid_manifold(man: m3d.Manifold) -> None:
    assert man.status() == m3d.Error.NoError
    assert man.num_tri() > 0
    assert man.volume() > 0.0


def test_primitives_and_smooth_csg_volumes() -> None:
    # Sphere (R = 20)
    s_man = sdf_to_manifold(sphere(20.0), (-25, -25, -25), (25, 25, 25), resolution=64)
    _assert_valid_manifold(s_man)
    v_sphere = (4.0 / 3.0) * math.pi * (20.0**3)
    assert abs(s_man.volume() - v_sphere) / v_sphere < 0.03

    # Box (40 x 30 x 20)
    b_man = sdf_to_manifold(
        box((40.0, 30.0, 20.0)), (-25, -20, -15), (25, 20, 15), resolution=64
    )
    _assert_valid_manifold(b_man)
    v_box = 40.0 * 30.0 * 20.0
    assert abs(b_man.volume() - v_box) / v_box < 0.03

    # Capsule (length 30 between endpoints, R = 8)
    cap_man = sdf_to_manifold(
        capsule((0, 0, -15), (0, 0, 15), 8.0),
        (-15, -15, -28),
        (15, 15, 28),
        resolution=64,
    )
    _assert_valid_manifold(cap_man)
    v_cap = math.pi * (8.0**2) * 30.0 + (4.0 / 3.0) * math.pi * (8.0**3)
    assert abs(cap_man.volume() - v_cap) / v_cap < 0.03

    # Torus (R = 20, r = 6)
    tor_man = sdf_to_manifold(
        torus(20.0, 6.0), (-30, -30, -10), (30, 30, 10), resolution=64
    )
    _assert_valid_manifold(tor_man)
    v_tor = 2.0 * (math.pi**2) * 20.0 * (6.0**2)
    assert abs(tor_man.volume() - v_tor) / v_tor < 0.03

    # Tapered capsule (a=(0,0,-15) r1=10, b=(0,0,15) r2=5)
    tc_man = sdf_to_manifold(
        tapered_capsule((0, 0, -15), (0, 0, 15), 10.0, 5.0),
        (-15, -15, -30),
        (15, 15, 25),
        resolution=64,
    )
    _assert_valid_manifold(tc_man)
    # Exact analytical volume of a round cone (frustum + two spherical caps)
    h_tc = 30.0
    r1, r2 = 10.0, 5.0
    sin_a = (r1 - r2) / h_tc
    cos_a = math.sqrt(1.0 - sin_a * sin_a)
    r1_c = r1 * cos_a
    r2_c = r2 * cos_a
    h_frustum = h_tc - r1 * sin_a + r2 * sin_a
    v_frustum = (math.pi * h_frustum / 3.0) * (r1_c**2 + r1_c * r2_c + r2_c**2)
    # Bottom spherical cap of height r1*(1 + sin_a), top cap of height r2*(1 - sin_a)
    h1_cap = r1 * (1.0 + sin_a)
    h2_cap = r2 * (1.0 - sin_a)
    v_cap1 = (math.pi * h1_cap**2 / 3.0) * (3.0 * r1 - h1_cap)
    v_cap2 = (math.pi * h2_cap**2 / 3.0) * (3.0 * r2 - h2_cap)
    v_tc = v_frustum + v_cap1 + v_cap2
    assert abs(tc_man.volume() - v_tc) / v_tc < 0.03

    # Capped cone (r_bottom=15, r_top=6, h=30)
    cc_man = sdf_to_manifold(
        capped_cone(15.0, 6.0, 30.0),
        (-20, -20, -20),
        (20, 20, 20),
        resolution=64,
    )
    _assert_valid_manifold(cc_man)
    v_cc = (math.pi * 30.0 / 3.0) * (15.0**2 + 15.0 * 6.0 + 6.0**2)
    assert abs(cc_man.volume() - v_cc) / v_cc < 0.03

    # Additional primitives: ellipsoid, rounded_box, cylinder, plane, slab
    ell_man = sdf_to_manifold(
        ellipsoid((20.0, 14.0, 10.0)), (-25, -20, -15), (25, 20, 15), resolution=56
    )
    _assert_valid_manifold(ell_man)
    v_ell = (4.0 / 3.0) * math.pi * 20.0 * 14.0 * 10.0
    assert abs(ell_man.volume() - v_ell) / v_ell < 0.03

    rbox_man = sdf_to_manifold(
        rounded_box((30.0, 24.0, 18.0), 4.0),
        (-20, -18, -14),
        (20, 18, 14),
        resolution=56,
    )
    _assert_valid_manifold(rbox_man)

    cyl_man = sdf_to_manifold(
        cylinder(12.0, 30.0), (-18, -18, -20), (18, 18, 20), resolution=56
    )
    _assert_valid_manifold(cyl_man)
    v_cyl = math.pi * (12.0**2) * 30.0
    assert abs(cyl_man.volume() - v_cyl) / v_cyl < 0.03

    half_sphere = sphere(20.0) & plane((0, 0, 1), (0, 0, 0))
    hs_man = sdf_to_manifold(
        half_sphere, (-25, -25, -25), (25, 25, 5), resolution=56
    )
    _assert_valid_manifold(hs_man)
    assert abs(hs_man.volume() - 0.5 * v_sphere) / (0.5 * v_sphere) < 0.03

    slab_sphere = sphere(20.0) & slab(z0=-10.0, z1=10.0)
    ss_man = sdf_to_manifold(
        slab_sphere, (-25, -25, -15), (25, 25, 15), resolution=56
    )
    _assert_valid_manifold(ss_man)
    assert ss_man.volume() < v_sphere

    # Smooth union (k=8) and smooth diff (k=4) + smooth intersect + union_all
    a = sphere(16.0, center=(-10, 0, 0))
    b = sphere(16.0, center=(10, 0, 0))
    hard_u = sdf_to_manifold(a | b, (-30, -22, -22), (30, 22, 22), resolution=56)
    soft_u = sdf_to_manifold(
        smooth_union(a, b, k=8.0), (-30, -22, -22), (30, 22, 22), resolution=56
    )
    _assert_valid_manifold(hard_u)
    _assert_valid_manifold(soft_u)
    # Smooth union adds fillet volume around the seam
    assert soft_u.volume() > hard_u.volume()

    cut_sphere = sphere(12.0, center=(14, 0, 0))
    hard_d = sdf_to_manifold(
        sphere(20.0) - cut_sphere, (-25, -25, -25), (25, 25, 25), resolution=56
    )
    soft_d = sdf_to_manifold(
        smooth_diff(sphere(20.0), cut_sphere, k=4.0),
        (-25, -25, -25),
        (25, 25, 25),
        resolution=56,
    )
    _assert_valid_manifold(hard_d)
    _assert_valid_manifold(soft_d)
    # Smooth diff removes additional chamfer volume along the cut edge
    assert soft_d.volume() < hard_d.volume()

    soft_i = sdf_to_manifold(
        smooth_intersect(a, b, k=3.0), (-20, -20, -20), (20, 20, 20), resolution=56
    )
    _assert_valid_manifold(soft_i)

    u_all = union_all([a, b, sphere(12.0, center=(0, 12, 0))], k=4.0)
    u_all_man = sdf_to_manifold(
        u_all, (-30, -22, -22), (30, 30, 22), resolution=56
    )
    _assert_valid_manifold(u_all_man)


def test_tpms_lattices_and_box_clip() -> None:
    bmin = (-30.0, -30.0, 0.0)
    bmax = (30.0, 30.0, 60.0)
    for fn in (gyroid, schwarz_p, diamond_tpms):
        t0 = time.perf_counter()
        lattice = fn(period=24.0, thickness=4.0)
        man = sdf_to_manifold(
            lattice,
            bmin,
            bmax,
            resolution=56,
            clip_to_box=True,
            simplify_tol_mm=0.15,
        )
        elapsed = time.perf_counter() - t0
        _assert_valid_manifold(man)
        assert elapsed < 3.0, f"{fn.__name__} took {elapsed:.3f}s (>= 3.0s)"
        bb = man.bounding_box()
        tol = 1e-2
        assert bb[0] >= bmin[0] - tol and bb[3] <= bmax[0] + tol
        assert bb[1] >= bmin[1] - tol and bb[4] <= bmax[1] + tol
        assert bb[2] >= bmin[2] - tol and bb[5] <= bmax[2] + tol


def test_spline_tube_and_deformations() -> None:
    pts = [
        (0.0, 0.0, 0.0),
        (15.0, 10.0, 20.0),
        (5.0, 20.0, 45.0),
        (-10.0, 5.0, 70.0),
    ]
    tube = spline_tube(pts, radii=[7.0, 5.5, 4.5, 3.0], smooth_k=2.0, samples_per_seg=5)
    tube_man = sdf_to_manifold(
        tube, (-25, -15, -10), (30, 35, 80), resolution=56
    )
    _assert_valid_manifold(tube_man)

    # Closed spline loop
    loop_pts = [(20, 0, 0), (0, 20, 10), (-20, 0, 0), (0, -20, -10)]
    loop_tube = spline_tube(loop_pts, radius=4.0, closed=True, samples_per_seg=4)
    _assert_valid_manifold(
        sdf_to_manifold(loop_tube, (-28, -28, -18), (28, 28, 18), resolution=48)
    )

    # Shell
    shelled = sphere(20.0).shell(3.0) - box((40, 40, 25), center=(0, 0, 15))
    _assert_valid_manifold(
        sdf_to_manifold(shelled, (-25, -25, -25), (25, 25, 10), resolution=48)
    )

    # Twist
    twisted = box((20, 10, 50)).twist(2.0)
    _assert_valid_manifold(
        sdf_to_manifold(twisted, (-18, -18, -28), (18, 18, 28), resolution=48)
    )

    # Bend
    bent = box((10, 10, 50), center=(0, 0, 25)).bend(45.0, 50.0, axis="x")
    _assert_valid_manifold(
        sdf_to_manifold(bent, (-15, -12, -5), (45, 12, 55), resolution=48)
    )

    # Mirror & reflect
    mirrored = sphere(8.0, center=(12, 0, 0)).mirror(axis="x", center=0.0)
    mir_man = sdf_to_manifold(mirrored, (-24, -12, -12), (24, 12, 12), resolution=48)
    _assert_valid_manifold(mir_man)
    assert mir_man.bounding_box()[0] < -15.0 and mir_man.bounding_box()[3] > 15.0

    reflected = sphere(8.0, center=(12, 0, 0)).reflect(axis="x", center=0.0)
    ref_man = sdf_to_manifold(reflected, (-24, -12, -12), (24, 12, 12), resolution=48)
    _assert_valid_manifold(ref_man)
    assert ref_man.bounding_box()[3] < 0.0

    # Circular array
    ring = sphere(5.0, center=(18, 0, 0)).circular_array(6)
    ring_man = sdf_to_manifold(ring, (-26, -26, -8), (26, 26, 8), resolution=56)
    _assert_valid_manifold(ring_man)
    expected_ring_vol = 6.0 * (4.0 / 3.0) * math.pi * (5.0**3)
    assert abs(ring_man.volume() - expected_ring_vol) / expected_ring_vol < 0.08

    # Repeat (bounded finite)
    rep = sphere(4.0).repeat((12.0, 12.0, 0.0), count=(2, 2, 1))
    rep_man = sdf_to_manifold(rep, (-20, -20, -8), (20, 20, 8), resolution=52)
    _assert_valid_manifold(rep_man)

    # Noise
    noisy = sphere(18.0).noise(amplitude_mm=2.0, freq_mm=16.0, seed=42)
    _assert_valid_manifold(
        sdf_to_manifold(noisy, (-24, -24, -24), (24, 24, 24), resolution=48)
    )

    # Taper Z
    tapered = box((24, 24, 40), center=(0, 0, 20)).taper_z(1.0, 0.4, 0.0, 40.0)
    taper_man = sdf_to_manifold(
        tapered, (-16, -16, -4), (16, 16, 44), resolution=48
    )
    _assert_valid_manifold(taper_man)

    # Translate, rotate, scale, dilate, erode
    xf = (
        box((12, 12, 12))
        .dilate(1.5)
        .erode(0.5)
        .scale((1.2, 1.0, 0.8))
        .rotate(30.0, axis="z")
        .translate((5.0, -3.0, 2.0))
    )
    _assert_valid_manifold(
        sdf_to_manifold(xf, (-15, -20, -15), (25, 15, 20), resolution=44)
    )


def test_per_axis_spacing_non_cubic_box() -> None:
    # Non-cubic box of size (200, 80, 60) with a centered R=25 sphere
    bmin = (-100.0, -40.0, -30.0)
    bmax = (100.0, 40.0, 30.0)
    man = sdf_to_manifold(sphere(25.0), bmin, bmax, resolution=64)
    _assert_valid_manifold(man)
    bb = man.bounding_box()
    dx = bb[3] - bb[0]
    dy = bb[4] - bb[1]
    dz = bb[5] - bb[2]
    assert abs(dx - 50.0) < 1.5
    assert abs(dy - 50.0) < 1.5
    assert abs(dz - 50.0) < 1.5
    assert abs(dx / dy - 1.0) < 0.03
    assert abs(dy / dz - 1.0) < 0.03


def test_level_set_fallback_and_thin_slab_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Force PyMCubes to return a degenerate non-manifold single triangle
    def _broken_mc(_vol: np.ndarray, _iso: float) -> tuple[np.ndarray, np.ndarray]:
        verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        tris = np.array([[0, 1, 2]], dtype=np.int32)
        return verts, tris

    monkeypatch.setattr(mcubes, "marching_cubes", _broken_mc)

    # 400 x 400 x 15 mm thin slab
    slab_sdf = box((360.0, 360.0, 10.0), center=(0.0, 0.0, 7.5))
    t0 = time.perf_counter()
    man = sdf_to_manifold(
        slab_sdf,
        (-200.0, -200.0, 0.0),
        (200.0, 200.0, 15.0),
        resolution=64,
    )
    elapsed = time.perf_counter() - t0
    _assert_valid_manifold(man)
    assert elapsed < 3.0, f"level_set fallback on thin slab took {elapsed:.3f}s"


def test_arrays_to_manifold_winding_and_rigid_csg_with_clearance() -> None:
    # Build a cube and flip its triangle winding
    cube = m3d.Manifold.cube((20.0, 20.0, 20.0), True)
    verts, faces = manifold_to_arrays(cube)
    assert verts.dtype == np.float64 and verts.ndim == 2 and verts.shape[1] == 3
    assert faces.dtype == np.int64 and faces.ndim == 2 and faces.shape[1] == 3

    flipped_faces = faces[:, [0, 2, 1]]
    fixed = arrays_to_manifold(verts, flipped_faces)
    _assert_valid_manifold(fixed)
    assert abs(fixed.volume() - 8000.0) < 1e-2

    # Expand clearance enlarges volume while keeping watertight manifold
    expanded = expand_manifold_clearance(fixed, 0.5)
    _assert_valid_manifold(expanded)
    expected_expanded_vol = (20.0 + 2.0 * (0.5 / math.sqrt(3.0))) ** 3
    assert abs(expanded.volume() - expected_expanded_vol) / expected_expanded_vol < 1e-4
    assert expanded.volume() > fixed.volume()

    # Rigid CSG: trim a gyroid block with an outer cylinder and subtract an inner shaft
    g_man = sdf_to_manifold(
        gyroid(period=24.0, thickness=4.5),
        (-30.0, -30.0, 0.0),
        (30.0, 30.0, 40.0),
        resolution=52,
        clip_to_box=True,
    )
    outer_cyl = m3d.Manifold.cylinder(40.0, 28.0, 28.0, 48, False)
    raw_shaft = m3d.Manifold.cylinder(44.0, 8.0, 8.0, 32, False).translate(
        (0.0, 0.0, -2.0)
    )
    inner_shaft = expand_manifold_clearance(raw_shaft, 0.5)
    _assert_valid_manifold(inner_shaft)
    assert inner_shaft.volume() > raw_shaft.volume()
    trimmed = apply_rigid_csg(
        g_man,
        intersect_manifolds=[outer_cyl],
        subtract_manifolds=[inner_shaft],
    )
    _assert_valid_manifold(trimmed)
    assert trimmed.volume() < g_man.volume()

    # Empty intersection raises OrganicMeshError
    far_box = m3d.Manifold.cube((10.0, 10.0, 10.0), False).translate((500.0, 500.0, 500.0))
    with pytest.raises(OrganicMeshError):
        apply_rigid_csg(g_man, intersect_manifolds=[far_box])

    # Empty SDF inside bounds raises OrganicMeshError
    with pytest.raises(OrganicMeshError):
        sdf_to_manifold(
            sphere(5.0, center=(200.0, 200.0, 200.0)),
            (-10.0, -10.0, -10.0),
            (10.0, 10.0, 10.0),
            resolution=24,
        )

    # Triangle ceiling enforcement via max_tris
    capped = sdf_to_manifold(
        gyroid(period=20.0, thickness=4.0),
        (-30.0, -30.0, 0.0),
        (30.0, 30.0, 60.0),
        resolution=64,
        clip_to_box=True,
        simplify_tol_mm=0.05,
        max_tris=20_000,
    )
    _assert_valid_manifold(capped)
    assert capped.num_tri() <= 20_000
