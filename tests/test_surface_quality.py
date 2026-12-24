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

