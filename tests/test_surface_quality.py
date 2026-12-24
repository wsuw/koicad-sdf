"""TDD tests for crease-aware GLB/OBJ normals and exact analytic plane trimming."""

from __future__ import annotations

import json
from pathlib import Path
import struct

import manifold3d as m3d
import numpy as np
import pytest

import koicad_sdf as ksdf
from koicad_sdf.exporters import export_glb, export_obj


def _read_glb_arrays(glb_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = glb_path.read_bytes()
    json_len, _ = struct.unpack_from("<II", raw, 12)
    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    bin_off = 20 + json_len + 8
    blob = raw[bin_off:]

    def _read_acc(acc_idx: int) -> np.ndarray:
        acc = gltf["accessors"][acc_idx]
        bv = gltf["bufferViews"][acc["bufferView"]]
        start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        count = acc["count"]
        comp = {5126: np.float32, 5125: np.uint32}[acc["componentType"]]
        width = {"SCALAR": 1, "VEC3": 3}[acc["type"]]
        arr = np.frombuffer(blob, dtype=comp, count=count * width, offset=start)
        return arr.reshape((count, width)) if width > 1 else arr

    prim = gltf["meshes"][0]["primitives"][0]
    pos = _read_acc(prim["attributes"]["POSITION"])
    nrm = _read_acc(prim["attributes"]["NORMAL"])
    idx = _read_acc(prim["indices"]).reshape((-1, 3))
    return pos, nrm, idx


def test_export_glb_splits_crease_normals_for_flat_faces_and_holes(tmp_path: Path) -> None:
    # Reproduce the exact flat-bottom + sharp center-bore geometry
    body = ksdf.exact_box(60.0, 60.0, 30.0, align=(ksdf.Align.CENTER, ksdf.Align.CENTER, ksdf.Align.MIN))
    bore = ksdf.exact_cylinder(10.0, 40.0, center=(0.0, 0.0, 15.0), quality=48)
    man = body - bore

    glb_sharp = tmp_path / "sharp.glb"
    export_glb(man, glb_sharp)  # default crease_angle_deg=35.0
    pos, nrm, idx = _read_glb_arrays(glb_sharp)

    # Every triangle lying on the bottom face (y == 0 in glTF +Y up) must have
    # exact downward normal (0, -1, 0) at ALL 3 of its vertices — zero 45-deg tilt!
    tri_pos = pos[idx]  # (F, 3, 3)
    on_bottom = np.all(np.abs(tri_pos[:, :, 1]) < 1e-4, axis=1)
    assert np.any(on_bottom), "Expected bottom-plane triangles"
    bottom_nrms = nrm[idx[on_bottom]]  # (Fb, 3, 3)
    expected = np.broadcast_to(np.array([0.0, -1.0, 0.0], dtype=np.float32), bottom_nrms.shape)
    np.testing.assert_allclose(bottom_nrms, expected, atol=1e-4)

    # Legacy unsplit mode (crease_angle_deg=180.0) keeps original shared vertex count
    glb_unsplit = tmp_path / "unsplit.glb"
    export_glb(man, glb_unsplit, crease_angle_deg=180.0)
    pos_u, _, _ = _read_glb_arrays(glb_unsplit)
    assert pos_u.shape[0] == man.num_vert()


def test_export_obj_splits_crease_normals(tmp_path: Path) -> None:
    cube = ksdf.exact_box(40.0, 40.0, 40.0)
    obj_path = tmp_path / "cube.obj"
    export_obj(cube, obj_path)
    lines = obj_path.read_text(encoding="utf-8").splitlines()
    vn_lines = [ln for ln in lines if ln.startswith("vn ")]
    # Each of the 6 faces has orthogonal normals -> 24 split vertex-normals on a cube
    assert len(vn_lines) == 24
    for ln in vn_lines:
        nx, ny, nz = (float(x) for x in ln.split()[1:4])
        # Every normal on an axis-aligned cube must be purely axis-aligned (no 45-deg averaging)
        assert max(abs(nx), abs(ny), abs(nz)) == pytest.approx(1.0, abs=1e-4)


def test_part_flat_bottom_uses_exact_trim_by_plane() -> None:
    # A sphere centered at z=10 (extends to z=-30) trimmed at z=0 via Part.flat_bottom(0.0)
    # should have an exact planar bottom at z == 0.0000 and circular rim radius sqrt(40^2 - 10^2)
    script = """
def build(sdf, m3d, params, box):
    with sdf.Part(k=0.0) as p:
        p.add(sdf.sphere(40.0, center=(0.0, 0.0, 10.0)))
        p.flat_bottom(0.0)
    return p
"""
    man, stats = ksdf.execute_sdf_script_with_stats(script, resolution=64)
    assert stats["num_components"] == 1
    bb = man.bounding_box()
    # Analytic trim_by_plane produces exact z_min == 0.0 (not voxel-stepped z_min)
    assert bb[2] == pytest.approx(0.0, abs=1e-4)

    verts, _ = ksdf.manifold_to_arrays(man)
    rim = verts[np.abs(verts[:, 2]) < 1e-4]
    assert rim.shape[0] >= 32
    # Check outer rim points lie closely on the analytical circle r = sqrt(40^2 - 10^2) ≈ 38.73 mm
    r_expected = float(np.sqrt(40.0**2 - 10.0**2))
    radii = np.hypot(rim[:, 0], rim[:, 1])
    outer_radii = radii[radii > 30.0]
    assert outer_radii.size >= 24
    assert float(np.max(np.abs(outer_radii - r_expected))) < 0.35


def _max_dihedral_angle_deg(man: m3d.Manifold) -> float:
    from collections import defaultdict

    verts, faces = ksdf.manifold_to_arrays(man)
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    edge_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
    for fi, (a, b, c) in enumerate(faces):
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            edge_faces[(u, v) if u < v else (v, u)].append(fi)
    max_deg = 0.0
    for flist in edge_faces.values():
        if len(flist) == 2:
            dot = float(np.clip(np.dot(fn[flist[0]], fn[flist[1]]), -1.0, 1.0))
            deg = float(np.degrees(np.arccos(dot)))
            if deg > max_deg:
                max_deg = deg
    return max_deg


def test_smooth_curved_surface_has_no_projection_dihedral_spikes() -> None:
    # A thin-walled cup with a rounded torus lip (~2.9 mm minor radius inside a 100 mm bbox)
    # previously developed 60-80 deg folded sliver spikes under project_steps=2.
    outer = ksdf.cylinder(41.4, 97.0, center=(0.0, 0.0, 48.5))
    lip = ksdf.torus(38.5, 2.9, center=(0.0, 0.0, 97.0))
    cavity = ksdf.cylinder(35.6, 100.0, center=(0.0, 0.0, 62.0))
    cup = outer.union(lip, k=1.4).diff(cavity, k=1.0)
    man, stats = ksdf.sdf_to_manifold_with_stats(
        cup,
        resolution=96,
        simplify_tol_mm=0.05,
        project_steps=2,
    )
    assert stats["num_components"] == 1
    assert stats["mean_abs_residual_mm"] < 0.02

    # Check dihedral angles on the smooth upper cup wall and rounded lip (z > 60 mm)
    from collections import defaultdict

    verts, faces = ksdf.manifold_to_arrays(man)
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    edge_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
    for fi, (a, b, c) in enumerate(faces):
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            edge_faces[(u, v) if u < v else (v, u)].append(fi)
    lip_angles = []
    for flist in edge_faces.values():
        if len(flist) == 2 and float(np.mean(verts[faces[flist[0]], 2])) > 85.0:
            dot = float(np.clip(np.dot(fn[flist[0]], fn[flist[1]]), -1.0, 1.0))
            lip_angles.append(float(np.degrees(np.arccos(dot))))
    lip_arr = np.asarray(lip_angles, dtype=np.float64)
    assert float(lip_arr.max()) < 34.0, (
        f"Expected smooth cup lip max dihedral < 34 deg, got {lip_arr.max():.1f} deg"
    )
    assert int(np.sum(lip_arr > 25.0)) < 80, (
        f"Expected < 80 edges > 25 deg on smooth lip, got {int(np.sum(lip_arr > 25.0))}"
    )

    # Sharp SDF boxes must remain crisp and accurate (crease-safe relaxation does not distort sharp edges)
    cube = ksdf.box(40.0)
    cube_man, cube_stats = ksdf.sdf_to_manifold_with_stats(
        cube,
        resolution=48,
        simplify_tol_mm=0.05,
        project_steps=2,
    )
    assert cube_stats["num_components"] == 1
    assert cube_man.volume() == pytest.approx(40.0**3, rel=0.015)


def test_sdf3_flat_bottom_and_flat_top_use_exact_trim_by_plane() -> None:
    # Direct SDF3.flat_bottom / flat_top (without Part) should produce exact analytic planes
    s = ksdf.sphere(40.0, center=(0.0, 0.0, 10.0)).flat_bottom(0.0).flat_top(42.0)
    man, stats = ksdf.sdf_to_manifold_with_stats(s, resolution=64)
    assert stats["num_components"] == 1
    bb = man.bounding_box()
    assert bb[2] == pytest.approx(0.0, abs=1e-4)
    assert bb[5] == pytest.approx(42.0, abs=1e-4)

    # Safety check: an intermediate flat_bottom followed by union MUST NOT slice the added part
    combined = ksdf.sphere(30.0).flat_bottom(0.0).union(ksdf.box(20.0, center=(0.0, 0.0, -5.0)))
    comb_man, comb_stats = ksdf.sdf_to_manifold_with_stats(combined, resolution=48)
    assert comb_stats["num_components"] == 1
    comb_bb = comb_man.bounding_box()
    assert comb_bb[2] < -14.0


def test_high_resolution_224_narrow_band_for_large_parts() -> None:
    large = ksdf.box(600.0, 600.0, 800.0).round_edges(30.0)
    man, stats = ksdf.sdf_to_manifold_with_stats(
        large,
        resolution=224,
        narrow_band=True,
        project_steps=1,
        simplify_tol_mm=0.2,
    )
    assert stats["narrow_band_used"] is True
    assert stats["num_components"] == 1
    # Narrow-band mode must genuinely exceed the legacy 2.4M dense voxel cap at res=224
    assert stats["total_voxels"] > 2_400_000
    assert man.volume() > 0.0


def test_export_glb_analytic_sdf_normals_improve_curved_accuracy_safely(tmp_path: Path) -> None:
    s = ksdf.sphere(40.0)
    man = ksdf.sdf_to_manifold(s, resolution=32, simplify_tol_mm=0.05, project_steps=2)
    # Hybrid booleans: analytic flat bottom + exact cylinder bore NOT present in raw sphere SDF
    man_hybrid = man.trim_by_plane((0.0, 0.0, 1.0), -10.0) - ksdf.exact_cylinder(
        10.0, 120.0, center=(0.0, 0.0, 0.0), quality=48
    )

    glb_mesh = tmp_path / "mesh_nrm.glb"
    glb_analytic = tmp_path / "analytic_nrm.glb"
    export_glb(man_hybrid, glb_mesh, convert_gltf_coords=False, sdf=s, analytic_normals=False)
    export_glb(man_hybrid, glb_analytic, convert_gltf_coords=False, sdf=s, analytic_normals=True)

    pos_m, nrm_m, idx_m = _read_glb_arrays(glb_mesh)
    pos_a, nrm_a, idx_a = _read_glb_arrays(glb_analytic)

    # 1. On smooth curved sphere vertices (z > 5, r_xy > 16), analytic normals match exact p/||p||
    r_xy = np.hypot(pos_a[:, 0], pos_a[:, 1])
    on_sphere = (pos_a[:, 2] > 5.0) & (r_xy > 16.0)
    assert int(np.sum(on_sphere)) >= 50
    exact_n = pos_a[on_sphere] / np.linalg.norm(pos_a[on_sphere], axis=1, keepdims=True)
    err_deg_a = np.degrees(np.arccos(np.clip(np.sum(nrm_a[on_sphere] * exact_n, axis=1), -1.0, 1.0)))
    err_deg_m = np.degrees(np.arccos(np.clip(np.sum(nrm_m[on_sphere] * exact_n, axis=1), -1.0, 1.0)))
    assert float(np.mean(err_deg_a)) < 0.25
    assert float(np.mean(err_deg_a)) < float(np.mean(err_deg_m)) * 0.25

    # 2. On flat bottom plane (z == -10), normals remain exact (0, 0, -1) (zero SDF leakage)
    tri_pos = pos_a[idx_a]
    on_bottom = np.all(np.abs(tri_pos[:, :, 2] + 10.0) < 1e-3, axis=1)
    assert np.any(on_bottom)
    bot_nrms = nrm_a[idx_a[on_bottom]]
    expected_bot = np.broadcast_to(np.array([0.0, 0.0, -1.0], dtype=np.float32), bot_nrms.shape)
    np.testing.assert_allclose(bot_nrms, expected_bot, atol=1e-3)

    # 3. On exact bore wall triangles (all 3 verts at r_xy == 10), normals remain radial inward
    tri_r_xy = np.hypot(tri_pos[:, :, 0], tri_pos[:, :, 1])
    on_bore_tri = np.all(np.abs(tri_r_xy - 10.0) < 0.15, axis=1)
    assert int(np.sum(on_bore_tri)) >= 48
    bore_vidx = idx_a[on_bore_tri].ravel()
    bore_pts = pos_a[bore_vidx]
    bore_nrms = nrm_a[bore_vidx]
    bore_r = np.maximum(np.hypot(bore_pts[:, 0], bore_pts[:, 1]), 1e-6)
    expected_bore = np.column_stack(
        (-bore_pts[:, 0] / bore_r, -bore_pts[:, 1] / bore_r, np.zeros(len(bore_pts)))
    )
    bore_dots = np.sum(bore_nrms * expected_bore, axis=1)
    assert float(np.min(bore_dots)) > 0.99


def test_sdf3_scale_and_fit_box_preserve_exact_trim_plane() -> None:
    box = {"min": (-50.0, -50.0, 0.0), "max": (50.0, 50.0, 100.0)}
    fitted = ksdf.sphere(40.0, center=(0.0, 0.0, 10.0)).flat_bottom(0.0).fit_box(box, anchor_z="min")
    man, stats = ksdf.sdf_to_manifold_with_stats(fitted, resolution=48)
    assert stats["num_components"] == 1
    bb = man.bounding_box()
    assert bb[2] == pytest.approx(0.0, abs=1e-4)

    # Non-uniform scale around a non-zero center must also transform exact trim planes accurately
    scaled = (
        ksdf.sphere(30.0, center=(0.0, 0.0, 10.0))
        .flat_bottom(5.0)
        .scale((1.0, 1.0, 2.0), center=(0.0, 0.0, 2.0))
    )
    man_s, stats_s = ksdf.sdf_to_manifold_with_stats(scaled, resolution=48)
    assert stats_s["num_components"] == 1
    # z_min = 2.0 + (5.0 - 2.0) * 2.0 = 8.0
    assert man_s.bounding_box()[2] == pytest.approx(8.0, abs=1e-4)


def test_part_exact_ops_split_reports_disconnected_components_warning() -> None:
    script = """
def build(sdf, m3d, params, box):
    with sdf.Part() as p:
        p.add(sdf.box(80.0, 20.0, 20.0, align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN)))
        p.sub(sdf.exact_box(10.0, 40.0, 40.0, center=(0.0, 0.0, 10.0)))
    return p
"""
    man, stats = ksdf.execute_sdf_script_with_stats(script, resolution=36)
    assert man.status() == m3d.Error.NoError
    assert stats["num_components"] == 2
    assert stats["raw_num_components"] == 2
    assert any("disconnected" in w.lower() for w in stats["warnings"])

    man_kept, stats_kept = ksdf.execute_sdf_script_with_stats(
        script, resolution=36, keep_largest_component=True
    )
    assert man_kept.status() == m3d.Error.NoError
    assert stats_kept["num_components"] == 1
    assert stats_kept["raw_num_components"] == 2
    assert any("removed" in w.lower() for w in stats_kept["warnings"])



