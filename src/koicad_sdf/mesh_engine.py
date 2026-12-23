from __future__ import annotations

import math
from typing import Sequence

import manifold3d as m3d
import mcubes
import numpy as np

from .primitives import SDF3

_MAX_VOXELS = 850_000
_EVAL_CHUNK_SIZE = 250_000
_MIN_AXIS_SAMPLES = 12


class OrganicMeshError(ValueError):
    """Raised when SDF meshing, manifold validation, or rigid CSG fails."""


def _compute_grid_shape(
    ext: np.ndarray,
    resolution: int,
    max_resolution: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    res = max(_MIN_AXIS_SAMPLES, min(int(resolution), int(max_resolution)))
    step = float(np.max(ext)) / max(1, res - 1)
    dims = np.maximum(_MIN_AXIS_SAMPLES, np.ceil(ext / step).astype(np.int64) + 1)

    while int(dims[0] * dims[1] * dims[2]) > _MAX_VOXELS:
        ratio = float(dims[0] * dims[1] * dims[2]) / float(_MAX_VOXELS)
        step *= (ratio ** (1.0 / 3.0)) * 1.02
        dims = np.maximum(_MIN_AXIS_SAMPLES, np.ceil(ext / step).astype(np.int64) + 1)

    spacing = ext / (dims.astype(np.float64) - 1.0)
    return dims, spacing, step


def _evaluate_padded_grid(
    sdf: SDF3,
    bmin: np.ndarray,
    bmax: np.ndarray,
    dims: np.ndarray,
) -> np.ndarray:
    nx, ny, nz = int(dims[0]), int(dims[1]), int(dims[2])
    xs = np.linspace(bmin[0], bmax[0], nx, dtype=np.float64)
    ys = np.linspace(bmin[1], bmax[1], ny, dtype=np.float64)
    zs = np.linspace(bmin[2], bmax[2], nz, dtype=np.float64)

    padded = np.full((nx + 2, ny + 2, nz + 2), 1e3, dtype=np.float32)
    yy, zz = np.meshgrid(ys, zs, indexing="ij")
    yz_flat = np.column_stack((yy.ravel(), zz.ravel()))  # (ny*nz, 2)
    slab_pts = ny * nz
    slabs_per_batch = max(1, _EVAL_CHUNK_SIZE // max(1, slab_pts))

    for x0 in range(0, nx, slabs_per_batch):
        x1 = min(nx, x0 + slabs_per_batch)
        bx = x1 - x0
        x_col = np.repeat(xs[x0:x1], slab_pts)
        yz_rep = np.tile(yz_flat, (bx, 1))
        pts = np.empty((bx * slab_pts, 3), dtype=np.float64)
        pts[:, 0] = x_col
        pts[:, 1:] = yz_rep

        if pts.shape[0] <= _EVAL_CHUNK_SIZE:
            vals = np.asarray(sdf(pts), dtype=np.float64)
        else:
            vals = np.empty(pts.shape[0], dtype=np.float64)
            for s0 in range(0, pts.shape[0], _EVAL_CHUNK_SIZE):
                s1 = min(pts.shape[0], s0 + _EVAL_CHUNK_SIZE)
                vals[s0:s1] = sdf(pts[s0:s1])

        if not np.all(np.isfinite(vals)):
            raise OrganicMeshError("SDF evaluation produced non-finite (NaN/Inf) values")

        padded[1 + x0 : 1 + x1, 1:-1, 1:-1] = vals.reshape((bx, ny, nz)).astype(
            np.float32
        )

    return padded


def _extract_via_level_set_fallback(
    padded: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
    spacing: np.ndarray,
    step: float,
) -> m3d.Manifold:
    pmin = bmin - spacing
    pmax = bmax + spacing
    padded_ext = pmax - pmin
    inv_spacing = 1.0 / spacing

    nx_p, ny_p, nz_p = padded.shape
    flat = padded.ravel().tolist()
    sy = nz_p
    sx = ny_p * nz_p
    ox, oy, oz = float(pmin[0]), float(pmin[1]), float(pmin[2])
    inv_x, inv_y, inv_z = (
        float(inv_spacing[0]),
        float(inv_spacing[1]),
        float(inv_spacing[2]),
    )
    max_ix, max_iy, max_iz = nx_p - 2, ny_p - 2, nz_p - 2
    lim_x, lim_y, lim_z = float(nx_p - 1), float(ny_p - 1), float(nz_p - 1)

    def _trilinear_neg(x: float, y: float, z: float) -> float:
        fx = (x - ox) * inv_x
        fy = (y - oy) * inv_y
        fz = (z - oz) * inv_z
        if fx <= 0.0 or fy <= 0.0 or fz <= 0.0 or fx >= lim_x or fy >= lim_y or fz >= lim_z:
            return -1e3
        ix = int(fx)
        iy = int(fy)
        iz = int(fz)
        if ix > max_ix:
            ix = max_ix
        if iy > max_iy:
            iy = max_iy
        if iz > max_iz:
            iz = max_iz
        tx = fx - ix
        ty = fy - iy
        tz = fz - iz
        base = ix * sx + iy * sy + iz
        c000 = flat[base]
        c001 = flat[base + 1]
        c010 = flat[base + sy]
        c011 = flat[base + sy + 1]
        b1 = base + sx
        c100 = flat[b1]
        c101 = flat[b1 + 1]
        c110 = flat[b1 + sy]
        c111 = flat[b1 + sy + 1]
        c00 = c000 + (c001 - c000) * tz
        c01 = c010 + (c011 - c010) * tz
        c10 = c100 + (c101 - c100) * tz
        c11 = c110 + (c111 - c110) * tz
        c0 = c00 + (c01 - c00) * ty
        c1 = c10 + (c11 - c10) * ty
        return -(c0 + (c1 - c0) * tx)

    edge_length = max(
        float(step),
        float(np.prod(padded_ext) / 250_000.0) ** (1.0 / 3.0),
    )
    bounds_6 = (
        float(pmin[0]),
        float(pmin[1]),
        float(pmin[2]),
        float(pmax[0]),
        float(pmax[1]),
        float(pmax[2]),
    )
    try:
        man = m3d.Manifold.level_set(_trilinear_neg, bounds_6, edge_length)
    except (m3d.ManifoldError, ValueError, RuntimeError) as exc:
        raise OrganicMeshError(f"Manifold.level_set fallback failed: {exc}") from exc

    if man.status() != m3d.Error.NoError or man.num_tri() == 0:
        raise OrganicMeshError(
            f"Manifold.level_set fallback produced invalid/empty mesh (status={man.status()}, tris={man.num_tri()})"
        )
    return man


def sdf_to_manifold(
    sdf: SDF3,
    bounds_min: Sequence[float],
    bounds_max: Sequence[float],
    *,
    resolution: int = 72,
    max_resolution: int = 112,
    clip_to_box: bool = False,
    simplify_tol_mm: float = 0.15,
    max_tris: int = 40_000,
) -> m3d.Manifold:
    """Evaluate an SDF3 on a bounded millimeter grid and extract a watertight Manifold."""
    if not isinstance(sdf, SDF3):
        raise OrganicMeshError(f"Expected SDF3, got {type(sdf).__name__}")

    bmin = np.asarray(bounds_min, dtype=np.float64)
    bmax = np.asarray(bounds_max, dtype=np.float64)
    if bmin.shape != (3,) or bmax.shape != (3,):
        raise OrganicMeshError("bounds_min and bounds_max must be 3-element sequences")
    if not (np.all(np.isfinite(bmin)) and np.all(np.isfinite(bmax))):
        raise OrganicMeshError("bounds_min and bounds_max must be finite")
    ext = bmax - bmin
    if np.any(ext <= 0.0):
        raise OrganicMeshError(
            f"bounds_max must be strictly greater than bounds_min on all axes, got ext={ext.tolist()}"
        )

    dims, spacing, step = _compute_grid_shape(ext, resolution, max_resolution)
    padded = _evaluate_padded_grid(sdf, bmin, bmax, dims)

    if float(np.min(padded[1:-1, 1:-1, 1:-1])) >= 0.0:
        raise OrganicMeshError("SDF produced an empty volume inside bounds")

    man: m3d.Manifold | None = None
    try:
        verts, tris = mcubes.marching_cubes(-padded, 0.0)
        if len(verts) > 0 and len(tris) > 0:
            verts_mm = bmin + (verts - 1.0) * spacing
            raw_mesh = m3d.Mesh(
                vert_properties=np.ascontiguousarray(verts_mm, dtype=np.float32),
                tri_verts=np.ascontiguousarray(tris, dtype=np.uint32),
            )
            merged = raw_mesh.merge()
            candidate = m3d.Manifold(merged)
            if (
                candidate.status() == m3d.Error.NoError
                and candidate.num_tri() > 0
                and candidate.volume() > 0.0
            ):
                man = candidate
    except (m3d.ManifoldError, ValueError, RuntimeError):
        man = None

    if man is None:
        man = _extract_via_level_set_fallback(padded, bmin, bmax, spacing, step)

    tol = float(simplify_tol_mm)
    if tol > 0.0 and man.num_tri() > 0:
        simplified = man.simplify(tol)
        if simplified.status() == m3d.Error.NoError and simplified.num_tri() > 0:
            man = simplified

    if max_tris > 0 and man.num_tri() > max_tris:
        max_tol = float(np.max(ext)) * 0.015
        cur_tol = max(tol, 0.05)
        while man.num_tri() > max_tris and cur_tol < max_tol:
            cur_tol = min(cur_tol * 1.8, max_tol)
            simplified = man.simplify(cur_tol)
            if simplified.status() == m3d.Error.NoError and simplified.num_tri() > 0:
                man = simplified
            else:
                break

    if clip_to_box:
        clip_cube = m3d.Manifold.cube(
            (float(ext[0]), float(ext[1]), float(ext[2])), False
        ).translate((float(bmin[0]), float(bmin[1]), float(bmin[2])))
        man = man ^ clip_cube
        if max_tris > 0 and man.num_tri() > max_tris:
            max_tol = float(np.max(ext)) * 0.015
            cur_tol = max(tol, min(0.05, max_tol * 0.2))
            while man.num_tri() > max_tris and cur_tol < max_tol:
                cur_tol = min(cur_tol * 1.8, max_tol)
                simplified = man.simplify(cur_tol)
                if simplified.status() != m3d.Error.NoError or simplified.num_tri() == 0:
                    break
                cand = simplified ^ clip_cube
                if (
                    cand.status() == m3d.Error.NoError
                    and cand.num_tri() > 0
                    and cand.volume() > 0.0
                ):
                    man = cand
                else:
                    break

    if man.status() != m3d.Error.NoError or man.num_tri() == 0:
        raise OrganicMeshError(
            f"Final organic manifold is invalid or empty (status={man.status()}, tris={man.num_tri()})"
        )

    mesh = man.to_mesh()
    if mesh.vert_properties.shape[0] == 0 or not np.all(
        np.isfinite(mesh.vert_properties[:, :3])
    ):
        raise OrganicMeshError("Final organic manifold contains non-finite vertices")

    return man


def _build_manifold_from_buffers(
    v_f32: np.ndarray,
    f_u32: np.ndarray,
    merge_tol: float,
) -> tuple[m3d.Manifold, float]:
    tols = [float(merge_tol)]
    if float(merge_tol) < 1e-4:
        tols.append(1e-4)

    last_err: Exception | None = None
    for tol in tols:
        try:
            raw = m3d.Mesh(vert_properties=v_f32, tri_verts=f_u32)
            merged = raw.merge(tol)
            man = m3d.Manifold(merged)
            if man.status() == m3d.Error.NoError and man.num_tri() > 0:
                return man, tol
        except (m3d.ManifoldError, ValueError, RuntimeError) as exc:
            last_err = exc

    raise OrganicMeshError(
        f"Failed to construct watertight Manifold from mesh arrays: {last_err}"
    )


def arrays_to_manifold(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    merge_tol: float = 0.0,
) -> m3d.Manifold:
    """Convert raw (vertices, faces) NumPy arrays into an outward-oriented Manifold."""
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] < 3:
        raise OrganicMeshError(f"Expected vertices of shape (V>=3, 3), got {verts.shape}")
    if tris.ndim != 2 or tris.shape[1] != 3 or tris.shape[0] < 1:
        raise OrganicMeshError(f"Expected faces of shape (F>=1, 3), got {tris.shape}")
    if not np.all(np.isfinite(verts)):
        raise OrganicMeshError("Input mesh vertices contain non-finite values")
    if int(np.min(tris)) < 0 or int(np.max(tris)) >= verts.shape[0]:
        raise OrganicMeshError("Input face indices are out of vertex bounds")

    v_f32 = np.ascontiguousarray(verts, dtype=np.float32)
    f_u32 = np.ascontiguousarray(tris, dtype=np.uint32)
    man, used_tol = _build_manifold_from_buffers(v_f32, f_u32, merge_tol)

    if man.volume() < 0.0:
        f_flipped = np.ascontiguousarray(f_u32[:, [0, 2, 1]], dtype=np.uint32)
        man, _ = _build_manifold_from_buffers(v_f32, f_flipped, used_tol)

    return man


def _angle_weighted_vertex_normals(
    verts: np.ndarray,
    faces: np.ndarray,
) -> np.ndarray:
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
    return vnorm / np.maximum(vn_len, 1e-12)


def expand_manifold_clearance(
    man: m3d.Manifold,
    clearance_mm: float,
) -> m3d.Manifold:
    """Offset a watertight Manifold outward along angle-weighted vertex normals."""
    c = float(clearance_mm)
    if c <= 0.0 or man.num_tri() == 0:
        return man

    try:
        base = man
        mesh = base.to_mesh()
        if base.num_vert() != mesh.vert_properties.shape[0]:
            base = arrays_to_manifold(mesh.vert_properties[:, :3], mesh.tri_verts)
            mesh = base.to_mesh()

        verts = np.asarray(mesh.vert_properties[:, :3], dtype=np.float64)
        faces = np.asarray(mesh.tri_verts, dtype=np.int64)
        normals = _angle_weighted_vertex_normals(verts, faces)

        def _warp(pts: np.ndarray) -> np.ndarray:
            if pts.shape[0] != normals.shape[0]:
                raise ValueError("warp_batch vertex count mismatch")
            return pts + normals * c

        expanded = base.warp_batch(_warp)
        if (
            expanded.status() == m3d.Error.NoError
            and expanded.num_tri() > 0
            and expanded.volume() > 0.0
        ):
            return expanded
    except (m3d.ManifoldError, OrganicMeshError, ValueError, RuntimeError):
        pass

    return man


def apply_rigid_csg(
    organic: m3d.Manifold,
    *,
    intersect_manifolds: Sequence[m3d.Manifold] = (),
    subtract_manifolds: Sequence[m3d.Manifold] = (),
) -> m3d.Manifold:
    """Apply exact watertight Manifold intersection and subtraction against rigid cutters."""
    res = organic
    inter_list = list(intersect_manifolds)
    sub_list = list(subtract_manifolds)

    try:
        if inter_list:
            union_inter = (
                inter_list[0]
                if len(inter_list) == 1
                else m3d.Manifold.batch_boolean(inter_list, m3d.OpType.Add)
            )
            res = res ^ union_inter

        if sub_list:
            union_sub = (
                sub_list[0]
                if len(sub_list) == 1
                else m3d.Manifold.batch_boolean(sub_list, m3d.OpType.Add)
            )
            res = res - union_sub
    except (m3d.ManifoldError, ValueError, RuntimeError) as exc:
        raise OrganicMeshError(f"Rigid CSG boolean failed: {exc}") from exc

    if (
        res.status() != m3d.Error.NoError
        or res.num_tri() == 0
        or res.volume() <= 0.0
    ):
        raise OrganicMeshError(
            "Rigid CSG clipping resulted in an empty or non-manifold organic mesh"
        )
    return res


def manifold_to_arrays(man: m3d.Manifold) -> tuple[np.ndarray, np.ndarray]:
    """Extract (vertices_f64, faces_i64) NumPy arrays from a Manifold."""
    mesh = man.to_mesh()
    verts = np.ascontiguousarray(mesh.vert_properties[:, :3], dtype=np.float64)
    faces = np.ascontiguousarray(mesh.tri_verts, dtype=np.int64)
    return verts, faces
