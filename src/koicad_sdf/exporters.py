"""Zero-dependency mesh exporters for ``koicad_sdf`` (binary GLB 2.0, binary STL, ASCII OBJ)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
from typing import Sequence

import manifold3d as m3d
import numpy as np

from .mesh_engine import OrganicMeshError, manifold_to_arrays
from .primitives import SDF3, eval_memo_context

__all__ = [
    "export_glb",
    "export_mesh",
    "export_obj",
    "export_stl",
]


def _validate_and_extract(manifold: m3d.Manifold) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(manifold, m3d.Manifold):
        raise OrganicMeshError(f"Expected manifold3d.Manifold, got {type(manifold).__name__}")
    if manifold.status() != m3d.Error.NoError or manifold.num_tri() == 0:
        raise OrganicMeshError(
            f"Cannot export invalid or empty Manifold (status={manifold.status()}, tris={manifold.num_tri()})"
        )
    verts, faces = manifold_to_arrays(manifold)
    if verts.shape[0] == 0 or faces.shape[0] == 0:
        raise OrganicMeshError("Cannot export empty mesh arrays")
    if not np.all(np.isfinite(verts)):
        raise OrganicMeshError("Cannot export mesh with non-finite vertices")
    return verts, faces


def _angle_weighted_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute smooth angle-weighted unit vertex normals (V, 3) float64."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]

    e01 = v1 - v0
    e12 = v2 - v1
    e20 = v0 - v2

    fn = np.cross(e01, -e20)
    fn_len = np.linalg.norm(fn, axis=-1, keepdims=True)
    fn_unit = fn / np.maximum(fn_len, 1e-12)

    l01 = np.maximum(np.linalg.norm(e01, axis=-1), 1e-12)
    l12 = np.maximum(np.linalg.norm(e12, axis=-1), 1e-12)
    l20 = np.maximum(np.linalg.norm(e20, axis=-1), 1e-12)

    a0 = np.arccos(np.clip(np.sum(e01 * (-e20), axis=-1) / (l01 * l20), -1.0, 1.0))
    a1 = np.arccos(np.clip(np.sum(e12 * (-e01), axis=-1) / (l12 * l01), -1.0, 1.0))
    a2 = np.arccos(np.clip(np.sum(e20 * (-e12), axis=-1) / (l20 * l12), -1.0, 1.0))

    vnorm = np.zeros_like(verts, dtype=np.float64)
    np.add.at(vnorm, faces[:, 0], fn_unit * a0[:, None])
    np.add.at(vnorm, faces[:, 1], fn_unit * a1[:, None])
    np.add.at(vnorm, faces[:, 2], fn_unit * a2[:, None])

    vn_len = np.linalg.norm(vnorm, axis=-1, keepdims=True)
    unit = vnorm / np.maximum(vn_len, 1e-12)
    # Fallback for any degenerate isolated vertex
    zero_mask = (vn_len[:, 0] <= 1e-12)
    if np.any(zero_mask):
        unit[zero_mask] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return unit


def _pad4(data: bytes, pad_byte: bytes) -> bytes:
    rem = len(data) % 4
    if rem == 0:
        return data
    return data + pad_byte * (4 - rem)


def _eval_sdf_chunked_f64(sdf: SDF3, pts: np.ndarray) -> np.ndarray:
    n = int(pts.shape[0])
    out = np.empty(n, dtype=np.float64)
    chunk_size = 65_536
    for s0 in range(0, n, chunk_size):
        s1 = min(n, s0 + chunk_size)
        with eval_memo_context():
            vals = np.asarray(sdf(pts[s0:s1]), dtype=np.float64)
        out[s0:s1] = vals.reshape((s1 - s0,))
    return out


def _apply_analytic_sdf_normals(
    verts: np.ndarray,
    normals: np.ndarray,
    smooth_mask: np.ndarray,
    sdf: SDF3,
) -> np.ndarray:
    """Refine smooth, non-crease zero-level-set vertex normals with exact SDF gradients.

    Applies four strict safety gates so flat bottoms, exact boolean bores, and sharp
    creases are never corrupted:
    1. Smooth-only vertices (unsplit, incident face spread <= 25 deg).
    2. Proximity to SDF zero-level set (|f(v)| <= 0.12 mm).
    3. Well-conditioned central-difference gradient (0.2 < ||grad|| < 5.0).
    4. Agreement with discrete mesh normal (angle <= 20 deg).
    """
    cand_idx = np.flatnonzero(smooth_mask)
    if cand_idx.size == 0:
        return normals

    # Prefer unclipped organic SDF if _exact_trim is present so trim_by_plane caps
    # stay strictly outside Gate 2 (|f(v)| >> 0.12 mm).
    exact_trim = getattr(sdf, "_exact_trim", None)
    eval_sdf = exact_trim[0] if exact_trim is not None else sdf

    v_cand = np.ascontiguousarray(verts[cand_idx], dtype=np.float64)
    try:
        f0 = _eval_sdf_chunked_f64(eval_sdf, v_cand)
    except Exception:
        return normals

    near_zero = np.isfinite(f0) & (np.abs(f0) <= 0.12)
    if not bool(np.any(near_zero)):
        return normals

    sel_idx = cand_idx[near_zero]
    v_sel = v_cand[near_zero]
    h = 0.05
    inv_2h = 0.5 / h

    try:
        pxp = v_sel.copy(); pxp[:, 0] += h
        pxm = v_sel.copy(); pxm[:, 0] -= h
        pyp = v_sel.copy(); pyp[:, 1] += h
        pym = v_sel.copy(); pym[:, 1] -= h
        pzp = v_sel.copy(); pzp[:, 2] += h
        pzm = v_sel.copy(); pzm[:, 2] -= h

        gx = (_eval_sdf_chunked_f64(eval_sdf, pxp) - _eval_sdf_chunked_f64(eval_sdf, pxm)) * inv_2h
        gy = (_eval_sdf_chunked_f64(eval_sdf, pyp) - _eval_sdf_chunked_f64(eval_sdf, pym)) * inv_2h
        gz = (_eval_sdf_chunked_f64(eval_sdf, pzp) - _eval_sdf_chunked_f64(eval_sdf, pzm)) * inv_2h
    except Exception:
        return normals

    g = np.column_stack((gx, gy, gz))
    g_norm = np.linalg.norm(g, axis=1)
    g_ok = np.isfinite(g_norm) & (g_norm > 0.2) & (g_norm < 5.0)
    if not bool(np.any(g_ok)):
        return normals

    g_unit = g / np.maximum(g_norm[:, None], 1e-12)
    mesh_n = normals[sel_idx]
    dots = np.einsum("ij,ij->i", g_unit, mesh_n)
    agree_cos = math.cos(math.radians(20.0))
    accept = g_ok & np.isfinite(dots) & (dots >= agree_cos)
    if not bool(np.any(accept)):
        return normals

    out = normals.copy()
    out[sel_idx[accept]] = g_unit[accept]
    return out


def _crease_aware_normals_with_mask(
    verts: np.ndarray,
    faces: np.ndarray,
    crease_angle_deg: float | None = 35.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute crease-aware normals and return ``(verts, normals, faces, smooth_mask)``."""
    if crease_angle_deg is None or float(crease_angle_deg) >= 180.0:
        nrms = _angle_weighted_normals(verts, faces)
        return verts, nrms, faces, np.ones(verts.shape[0], dtype=bool)

    angle_deg = max(0.0, float(crease_angle_deg))
    cos_thresh = math.cos(math.radians(angle_deg))
    # Triangle-inequality fast path: if every incident face is within angle_deg/2
    # of the vertex average normal, every pair of faces is within angle_deg -> smooth.
    half_cos_thresh = math.cos(0.5 * math.radians(angle_deg))
    smooth_cos_thresh = math.cos(math.radians(min(25.0, 0.5 * angle_deg)))

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]

    e01 = v1 - v0
    e12 = v2 - v1
    e20 = v0 - v2

    fn = np.cross(e01, -e20)
    fn_len = np.linalg.norm(fn, axis=-1, keepdims=True)
    fn_unit = fn / np.maximum(fn_len, 1e-12)

    l01 = np.maximum(np.linalg.norm(e01, axis=-1), 1e-12)
    l12 = np.maximum(np.linalg.norm(e12, axis=-1), 1e-12)
    l20 = np.maximum(np.linalg.norm(e20, axis=-1), 1e-12)

    a0 = np.arccos(np.clip(np.sum(e01 * (-e20), axis=-1) / (l01 * l20), -1.0, 1.0))
    a1 = np.arccos(np.clip(np.sum(e12 * (-e01), axis=-1) / (l12 * l01), -1.0, 1.0))
    a2 = np.arccos(np.clip(np.sum(e20 * (-e12), axis=-1) / (l20 * l12), -1.0, 1.0))
    corner_angles = np.stack((a0, a1, a2), axis=1)  # (F, 3)

    num_v = int(verts.shape[0])
    num_f = int(faces.shape[0])
    vnorm = np.zeros((num_v, 3), dtype=np.float64)
    np.add.at(vnorm, faces[:, 0], fn_unit * a0[:, None])
    np.add.at(vnorm, faces[:, 1], fn_unit * a1[:, None])
    np.add.at(vnorm, faces[:, 2], fn_unit * a2[:, None])
    vn_len = np.linalg.norm(vnorm, axis=-1, keepdims=True)
    vn_avg = vnorm / np.maximum(vn_len, 1e-12)
    zero_mask = vn_len[:, 0] <= 1e-12
    if np.any(zero_mask):
        vn_avg[zero_mask] = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    flat_v = faces.ravel()  # (3F,)
    flat_f = np.repeat(np.arange(num_f, dtype=np.int64), 3)
    flat_a = corner_angles.ravel()

    corner_dots = np.sum(fn_unit[flat_f] * vn_avg[flat_v], axis=-1)
    min_dot = np.ones(num_v, dtype=np.float64)
    np.minimum.at(min_dot, flat_v, corner_dots)

    smooth_orig = (min_dot >= smooth_cos_thresh) & (~zero_mask)
    crease_vs = np.flatnonzero(min_dot < half_cos_thresh - 1e-7)
    if crease_vs.size == 0:
        return verts, vn_avg, faces, smooth_orig

    # Sort all corners by vertex id once so each crease vertex's incident corners are contiguous
    order = np.argsort(flat_v, kind="mergesort")
    sorted_v = flat_v[order]
    counts = np.bincount(sorted_v, minlength=num_v)
    starts = np.empty(num_v, dtype=np.int64)
    starts[0] = 0
    if num_v > 1:
        np.cumsum(counts[:-1], out=starts[1:])

    out_faces_flat = flat_v.astype(np.uint32, copy=True)
    out_normals = vn_avg.copy()
    extra_verts: list[np.ndarray] = []
    extra_normals: list[np.ndarray] = []
    next_vid = num_v

    for vid in crease_vs.tolist():
        cnt = int(counts[vid])
        if cnt <= 1:
            continue
        s0 = int(starts[vid])
        c_idxs = order[s0 : s0 + cnt]
        f_idxs = flat_f[c_idxs]
        c_ang = flat_a[c_idxs]
        f_nrms = fn_unit[f_idxs]  # (cnt, 3)

        # Pairwise cosine matrix for incident faces at this crease vertex
        sim = f_nrms @ f_nrms.T
        visited = [False] * cnt
        groups: list[list[int]] = []
        for i in range(cnt):
            if visited[i]:
                continue
            comp: list[int] = []
            stack = [i]
            visited[i] = True
            while stack:
                cur = stack.pop()
                comp.append(cur)
                row = sim[cur]
                for j in range(cnt):
                    if not visited[j] and row[j] >= cos_thresh - 1e-7:
                        visited[j] = True
                        stack.append(j)
            groups.append(comp)

        if len(groups) > 1:
            smooth_orig[vid] = False

        v_pos = verts[vid]
        for g_idx, comp in enumerate(groups):
            gn = np.sum(f_nrms[comp] * c_ang[comp, None], axis=0)
            glen = float(np.linalg.norm(gn))
            gn_unit = gn / glen if glen > 1e-12 else f_nrms[comp[0]]
            if g_idx == 0:
                out_normals[vid] = gn_unit
            else:
                new_vid = next_vid
                next_vid += 1
                extra_verts.append(v_pos)
                extra_normals.append(gn_unit)
                for local_i in comp:
                    out_faces_flat[c_idxs[local_i]] = new_vid

    if extra_verts:
        split_verts = np.vstack([verts, np.asarray(extra_verts, dtype=np.float64)])
        split_normals = np.vstack([out_normals, np.asarray(extra_normals, dtype=np.float64)])
        smooth_mask = np.concatenate(
            [smooth_orig, np.zeros(len(extra_verts), dtype=bool)]
        )
    else:
        split_verts = verts
        split_normals = out_normals
        smooth_mask = smooth_orig

    return split_verts, split_normals, out_faces_flat.reshape((num_f, 3)), smooth_mask


def _crease_aware_normals(
    verts: np.ndarray,
    faces: np.ndarray,
    crease_angle_deg: float | None = 35.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute angle-weighted vertex normals, splitting vertices across sharp creases."""
    split_verts, split_normals, out_faces, _ = _crease_aware_normals_with_mask(
        verts, faces, crease_angle_deg=crease_angle_deg
    )
    return split_verts, split_normals, out_faces


def export_glb(
    manifold: m3d.Manifold,
    path: str | Path,
    *,
    convert_gltf_coords: bool = True,
    color_rgba: Sequence[float] = (0.82, 0.78, 0.73, 1.0),
    crease_angle_deg: float | None = 35.0,
    sdf: SDF3 | None = None,
    analytic_normals: bool = True,
) -> Path:
    """Write a valid binary glTF 2.0 (.glb) file with crease-aware smooth normals and PBR material.

    When ``convert_gltf_coords=True`` (default), converts native CAD ``(mm, +Z up)`` to
    glTF 2.0 ``(meters, +Y up)`` via ``(x, y, z)_mm -> (x/1000, z/1000, -y/1000)_m``.
    When *sdf* is provided and ``analytic_normals=True``, smooth non-crease vertices on
    the SDF zero-level set receive exact central-difference SDF gradient normals.
    """
    raw_verts, raw_faces = _validate_and_extract(manifold)
    verts, normals, faces, smooth_mask = _crease_aware_normals_with_mask(
        raw_verts, raw_faces, crease_angle_deg=crease_angle_deg
    )
    if sdf is not None and analytic_normals:
        normals = _apply_analytic_sdf_normals(verts, normals, smooth_mask, sdf)

    rgba = [float(c) for c in color_rgba]
    if len(rgba) != 4 or not all(np.isfinite(rgba)):
        raise ValueError(f"color_rgba must be a 4-tuple of finite floats, got {color_rgba!r}")

    if convert_gltf_coords:
        pos = np.empty((verts.shape[0], 3), dtype=np.float32)
        pos[:, 0] = (verts[:, 0] * 0.001).astype(np.float32)
        pos[:, 1] = (verts[:, 2] * 0.001).astype(np.float32)
        pos[:, 2] = (-verts[:, 1] * 0.001).astype(np.float32)

        nrm = np.empty((normals.shape[0], 3), dtype=np.float32)
        nrm[:, 0] = normals[:, 0].astype(np.float32)
        nrm[:, 1] = normals[:, 2].astype(np.float32)
        nrm[:, 2] = (-normals[:, 1]).astype(np.float32)
    else:
        pos = np.ascontiguousarray(verts, dtype=np.float32)
        nrm = np.ascontiguousarray(normals, dtype=np.float32)

    # Re-normalize float32 normals for strict glTF 2.0 unit-length compliance
    nrm_len = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = np.where(nrm_len > np.float32(1e-7), nrm / np.maximum(nrm_len, np.float32(1e-7)), np.array([0.0, 1.0, 0.0], dtype=np.float32))
    nrm = np.ascontiguousarray(nrm, dtype=np.float32)

    indices = np.ascontiguousarray(faces.ravel(), dtype=np.uint32)

    pos_bytes = pos.astype("<f4", copy=False).tobytes()
    nrm_bytes = nrm.astype("<f4", copy=False).tobytes()
    idx_bytes = indices.astype("<u4", copy=False).tobytes()

    pos_offset = 0
    nrm_offset = len(pos_bytes)
    idx_offset = nrm_offset + len(nrm_bytes)
    bin_blob = _pad4(pos_bytes + nrm_bytes + idx_bytes, b"\x00")

    pos_min = [float(v) for v in pos.min(axis=0)]
    pos_max = [float(v) for v in pos.max(axis=0)]

    gltf = {
        "asset": {
            "version": "2.0",
            "generator": "koicad-sdf",
        },
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "koicad_sdf_mesh"}],
        "materials": [
            {
                "name": "koicad_sdf_default",
                "pbrMetallicRoughness": {
                    "baseColorFactor": rgba,
                    "metallicFactor": 0.05,
                    "roughnessFactor": 0.65,
                },
            }
        ],
        "meshes": [
            {
                "name": "koicad_sdf_mesh",
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1},
                        "indices": 2,
                        "material": 0,
                        "mode": 4,
                    }
                ],
            }
        ],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {
                "buffer": 0,
                "byteOffset": pos_offset,
                "byteLength": len(pos_bytes),
                "target": 34962,
            },
            {
                "buffer": 0,
                "byteOffset": nrm_offset,
                "byteLength": len(nrm_bytes),
                "target": 34962,
            },
            {
                "buffer": 0,
                "byteOffset": idx_offset,
                "byteLength": len(idx_bytes),
                "target": 34963,
            },
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": int(pos.shape[0]),
                "type": "VEC3",
                "min": pos_min,
                "max": pos_max,
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": int(nrm.shape[0]),
                "type": "VEC3",
            },
            {
                "bufferView": 2,
                "componentType": 5125,
                "count": int(indices.size),
                "type": "SCALAR",
                "min": [int(indices.min())],
                "max": [int(indices.max())],
            },
        ],
    }

    json_bytes = _pad4(
        json.dumps(gltf, separators=(",", ":"), ensure_ascii=True).encode("utf-8"),
        b" ",
    )

    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    header = struct.pack("<4sII", b"glTF", 2, total_length)
    json_header = struct.pack("<II", len(json_bytes), 0x4E4F534A)
    bin_header = struct.pack("<II", len(bin_blob), 0x004E4942)

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + json_header + json_bytes + bin_header + bin_blob)
    return out_path


def export_stl(manifold: m3d.Manifold, path: str | Path) -> Path:
    """Write a valid binary STL file in native CAD coordinates (mm, +Z up)."""
    verts, faces = _validate_and_extract(manifold)
    tri_count = int(faces.shape[0])

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]

    fn = np.cross(v1 - v0, v2 - v0)
    fn_len = np.linalg.norm(fn, axis=-1, keepdims=True)
    fn_unit = np.where(fn_len > 1e-12, fn / np.maximum(fn_len, 1e-12), 0.0)

    stl_dtype = np.dtype(
        [
            ("normal", "<f4", (3,)),
            ("v0", "<f4", (3,)),
            ("v1", "<f4", (3,)),
            ("v2", "<f4", (3,)),
            ("attr", "<u2"),
        ]
    )
    records = np.zeros(tri_count, dtype=stl_dtype)
    records["normal"] = fn_unit.astype(np.float32)
    records["v0"] = v0.astype(np.float32)
    records["v1"] = v1.astype(np.float32)
    records["v2"] = v2.astype(np.float32)
    records["attr"] = 0

    header = b"koicad-sdf binary STL (mm, +Z up)".ljust(80, b"\x00")[:80]
    count_bytes = struct.pack("<I", tri_count)

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + count_bytes + records.tobytes())
    return out_path


def export_obj(
    manifold: m3d.Manifold,
    path: str | Path,
    *,
    crease_angle_deg: float | None = 35.0,
    sdf: SDF3 | None = None,
    analytic_normals: bool = True,
) -> Path:
    """Write a valid ASCII Wavefront OBJ file in native CAD coordinates (mm, +Z up)."""
    raw_verts, raw_faces = _validate_and_extract(manifold)
    verts, normals, faces, smooth_mask = _crease_aware_normals_with_mask(
        raw_verts, raw_faces, crease_angle_deg=crease_angle_deg
    )
    if sdf is not None and analytic_normals:
        normals = _apply_analytic_sdf_normals(verts, normals, smooth_mask, sdf)

    lines: list[str] = ["# koicad-sdf OBJ (mm, +Z up)", "o koicad_sdf_mesh"]
    lines.extend(f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts)
    lines.extend(f"vn {nx:.6f} {ny:.6f} {nz:.6f}" for nx, ny, nz in normals)
    lines.extend(
        f"f {int(a) + 1}//{int(a) + 1} {int(b) + 1}//{int(b) + 1} {int(c) + 1}//{int(c) + 1}"
        for a, b, c in faces
    )

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def export_mesh(
    manifold: m3d.Manifold,
    path: str | Path,
    *,
    convert_gltf_coords: bool = True,
    color_rgba: Sequence[float] = (0.82, 0.78, 0.73, 1.0),
    crease_angle_deg: float | None = 35.0,
    sdf: SDF3 | None = None,
    analytic_normals: bool = True,
) -> Path:
    """Dispatch mesh export by file extension (.glb, .stl, .obj)."""
    out_path = Path(path)
    ext = out_path.suffix.lower()
    if ext == ".glb":
        return export_glb(
            manifold,
            out_path,
            convert_gltf_coords=convert_gltf_coords,
            color_rgba=color_rgba,
            crease_angle_deg=crease_angle_deg,
            sdf=sdf,
            analytic_normals=analytic_normals,
        )
    if ext == ".stl":
        return export_stl(manifold, out_path)
    if ext == ".obj":
        return export_obj(
            manifold,
            out_path,
            crease_angle_deg=crease_angle_deg,
            sdf=sdf,
            analytic_normals=analytic_normals,
        )
    raise ValueError(
        f"Unsupported mesh export format {ext!r} for {out_path}; supported extensions: .glb, .stl, .obj"
    )
