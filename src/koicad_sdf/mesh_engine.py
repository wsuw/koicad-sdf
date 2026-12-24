from __future__ import annotations

import math
import time
from typing import Any, Sequence
import warnings as _warnings

import manifold3d as m3d
import mcubes
import numpy as np

from .primitives import SDF3, eval_memo_context

_MAX_RESOLUTION = 256
_MAX_VOXELS = 2_400_000
_MAX_VOXELS_NARROW_BAND = 8_000_000
_EVAL_CHUNK_SIZE = 250_000
_MIN_AXIS_SAMPLES = 12
_NARROW_BAND_MIN_VOXELS = 24**3
_NARROW_BAND_BLOCK_SIZE = 4
_NARROW_BAND_SENTINEL = np.float32(1e3)


class OrganicMeshError(ValueError):
    """Raised when SDF meshing, manifold validation, or rigid CSG fails."""


def _resolve_eval_bounds(
    sdf: SDF3,
    bounds_min: Sequence[float] | None,
    bounds_max: Sequence[float] | None,
    auto_pad_mm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if (bounds_min is None) != (bounds_max is None):
        raise OrganicMeshError(
            "bounds_min and bounds_max must either both be provided or both be None"
        )

    if bounds_min is None and bounds_max is None:
        pad = float(auto_pad_mm)
        if not math.isfinite(pad) or pad < 0.0:
            raise OrganicMeshError(
                f"auto_pad_mm must be finite and >= 0, got {auto_pad_mm!r}"
            )
        sb = sdf.bounds
        if sb is None:
            raise OrganicMeshError(
                "Cannot auto-bound an unbounded SDF (sdf.bounds is None); "
                "provide explicit bounds_min and bounds_max or intersect with a bounded shape"
            )
        if not sb.is_valid:
            raise OrganicMeshError(
                f"Cannot auto-bound SDF with invalid/empty bounds ({sb}); "
                "provide explicit bounds_min and bounds_max or inspect CSG geometry"
            )
        bmin = np.asarray(sb.bmin, dtype=np.float64) - pad
        bmax = np.asarray(sb.bmax, dtype=np.float64) + pad
    else:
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
    return bmin, bmax, ext


def _format_empty_volume_error(
    sdf: SDF3,
    bmin: np.ndarray,
    bmax: np.ndarray,
) -> str:
    eb_min = tuple(round(float(v), 3) for v in bmin)
    eb_max = tuple(round(float(v), 3) for v in bmax)
    sb = sdf.bounds
    if sb is not None and sb.is_valid:
        sb_min = tuple(round(float(v), 3) for v in sb.bmin)
        sb_max = tuple(round(float(v), 3) for v in sb.bmax)
        disjoint = any(
            sb.bmax[i] < float(bmin[i]) or sb.bmin[i] > float(bmax[i])
            for i in range(3)
        )
        rel = (
            "does not overlap eval_bounds"
            if disjoint
            else "overlaps eval_bounds (feature may be thinner than the current voxel spacing)"
        )
        return (
            f"SDF produced an empty volume inside eval_bounds=({eb_min}, {eb_max}); "
            f"shape_bounds=({sb_min}, {sb_max}) {rel}. "
            "Try positioning the shape with .fit_box(box) or .align(z='min'), "
            "or widen bounds / increase resolution."
        )
    if sb is not None and not sb.is_valid:
        return (
            f"SDF produced an empty volume inside eval_bounds=({eb_min}, {eb_max}); "
            f"shape_bounds=({sb.bmin}, {sb.bmax}) is empty/invalid. "
            "Check CSG intersections/cuts or reposition with .fit_box(box) or .align(z='min')."
        )
    return (
        f"SDF produced an empty volume inside eval_bounds=({eb_min}, {eb_max}); "
        "shape is unbounded (shape_bounds=None)."
    )


def _compute_grid_shape(
    ext: np.ndarray,
    resolution: int,
    max_resolution: int,
    *,
    max_voxels: int = _MAX_VOXELS,
) -> tuple[np.ndarray, np.ndarray, float]:
    res = max(_MIN_AXIS_SAMPLES, min(int(resolution), int(max_resolution)))
    max_ext = float(np.max(ext))
    step = max_ext / max(1, res - 1)
    dims = np.maximum(_MIN_AXIS_SAMPLES, np.ceil(ext / step).astype(np.int64) + 1)

    # Protect slender axes (e.g. tall floor lamps, slim stems/legs) from starving
    # under a single long axis, and keep boosted slender axes odd so symmetric
    # centers land directly on grid samples instead of falling between voxels.
    slender_floor = min(res, max(_MIN_AXIS_SAMPLES, min(41, int(round(res * 0.55)))))
    slender_mask = ext < (0.85 * max_ext)
    if np.any(slender_mask):
        boosted = np.maximum(dims, slender_floor)
        boosted = np.minimum(res, boosted | 1)
        dims = np.where(slender_mask, boosted, dims)

    voxel_cap = max(1, int(max_voxels))
    while int(dims[0] * dims[1] * dims[2]) > voxel_cap:
        ratio = float(dims[0] * dims[1] * dims[2]) / float(voxel_cap)
        scale = (ratio ** (1.0 / 3.0)) * 1.02
        dims = np.maximum(_MIN_AXIS_SAMPLES, np.floor(dims / scale).astype(np.int64))

    spacing = ext / (dims.astype(np.float64) - 1.0)
    return dims, spacing, float(np.max(spacing))


def _eval_sdf_chunked_f32(
    sdf: SDF3,
    pts: np.ndarray,
    *,
    raise_on_nonfinite: bool = True,
) -> np.ndarray:
    """Evaluate SDF on an (N, 3) float32 array in chunks, returning float32 (N,)."""
    n = int(pts.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.float32)

    if n <= _EVAL_CHUNK_SIZE:
        with eval_memo_context():
            vals = np.asarray(sdf(pts), dtype=np.float32)
        if vals.shape != (n,):
            vals = vals.reshape((n,))
        if raise_on_nonfinite and not np.all(np.isfinite(vals)):
            raise OrganicMeshError("SDF evaluation produced non-finite (NaN/Inf) values")
        return vals

    out = np.empty(n, dtype=np.float32)
    for s0 in range(0, n, _EVAL_CHUNK_SIZE):
        s1 = min(n, s0 + _EVAL_CHUNK_SIZE)
        with eval_memo_context():
            chunk = np.asarray(sdf(pts[s0:s1]), dtype=np.float32)
        if chunk.shape != (s1 - s0,):
            chunk = chunk.reshape((s1 - s0,))
        if raise_on_nonfinite and not np.all(np.isfinite(chunk)):
            raise OrganicMeshError("SDF evaluation produced non-finite (NaN/Inf) values")
        out[s0:s1] = chunk
    return out


def _evaluate_padded_grid_dense(
    sdf: SDF3,
    bmin: np.ndarray,
    bmax: np.ndarray,
    dims: np.ndarray,
) -> tuple[np.ndarray, int]:
    nx, ny, nz = int(dims[0]), int(dims[1]), int(dims[2])
    xs = np.linspace(bmin[0], bmax[0], nx, dtype=np.float64).astype(np.float32)
    ys = np.linspace(bmin[1], bmax[1], ny, dtype=np.float64).astype(np.float32)
    zs = np.linspace(bmin[2], bmax[2], nz, dtype=np.float64).astype(np.float32)

    padded = np.full((nx + 2, ny + 2, nz + 2), _NARROW_BAND_SENTINEL, dtype=np.float32)
    yy, zz = np.meshgrid(ys, zs, indexing="ij")
    yz_flat = np.column_stack((yy.ravel(), zz.ravel()))  # (ny*nz, 2) float32
    slab_pts = ny * nz
    slabs_per_batch = max(1, _EVAL_CHUNK_SIZE // max(1, slab_pts))

    for x0 in range(0, nx, slabs_per_batch):
        x1 = min(nx, x0 + slabs_per_batch)
        bx = x1 - x0
        x_col = np.repeat(xs[x0:x1], slab_pts)
        yz_rep = np.tile(yz_flat, (bx, 1))
        pts = np.empty((bx * slab_pts, 3), dtype=np.float32)
        pts[:, 0] = x_col
        pts[:, 1:] = yz_rep

        vals = _eval_sdf_chunked_f32(sdf, pts)
        padded[1 + x0 : 1 + x1, 1:-1, 1:-1] = vals.reshape((bx, ny, nz))

    return padded, nx * ny * nz


def _evaluate_padded_grid(
    sdf: SDF3,
    bmin: np.ndarray,
    bmax: np.ndarray,
    dims: np.ndarray,
) -> np.ndarray:
    padded, _ = _evaluate_padded_grid_dense(sdf, bmin, bmax, dims)
    return padded


def _evaluate_padded_grid_narrow_band(
    sdf: SDF3,
    bmin: np.ndarray,
    bmax: np.ndarray,
    dims: np.ndarray,
    spacing: np.ndarray,
) -> tuple[np.ndarray, int, bool]:
    """Two-stage B=4 coarse-to-fine float32 narrow-band grid evaluator.

    Returns (padded_grid_f32, eval_points, narrow_band_used).
    """
    nx, ny, nz = int(dims[0]), int(dims[1]), int(dims[2])
    total_voxels = nx * ny * nz
    if total_voxels < _NARROW_BAND_MIN_VOXELS:
        padded, n_eval = _evaluate_padded_grid_dense(sdf, bmin, bmax, dims)
        return padded, n_eval, False

    xs = np.linspace(bmin[0], bmax[0], nx, dtype=np.float64).astype(np.float32)
    ys = np.linspace(bmin[1], bmax[1], ny, dtype=np.float64).astype(np.float32)
    zs = np.linspace(bmin[2], bmax[2], nz, dtype=np.float64).astype(np.float32)

    B = _NARROW_BAND_BLOCK_SIZE
    cx = np.unique(np.append(np.arange(0, nx, B, dtype=np.int64), nx - 1))
    cy = np.unique(np.append(np.arange(0, ny, B, dtype=np.int64), ny - 1))
    cz = np.unique(np.append(np.arange(0, nz, B, dtype=np.int64), nz - 1))

    ncx, ncy, ncz = int(cx.size), int(cy.size), int(cz.size)
    cxs, cys, czs = xs[cx], ys[cy], zs[cz]

    # Stage 1: Coarse corner grid evaluation
    cgx, cgy, cgz = np.meshgrid(cxs, cys, czs, indexing="ij")
    coarse_pts = np.empty((ncx * ncy * ncz, 3), dtype=np.float32)
    coarse_pts[:, 0] = cgx.ravel()
    coarse_pts[:, 1] = cgy.ravel()
    coarse_pts[:, 2] = cgz.ravel()
    coarse_vals = _eval_sdf_chunked_f32(sdf, coarse_pts).reshape((ncx, ncy, ncz))
    eval_points = int(coarse_pts.shape[0])

    # Classify coarse blocks (nbx, nby, nbz) from their 8 corner values
    c000 = coarse_vals[:-1, :-1, :-1]
    c001 = coarse_vals[:-1, :-1, 1:]
    c010 = coarse_vals[:-1, 1:, :-1]
    c011 = coarse_vals[:-1, 1:, 1:]
    c100 = coarse_vals[1:, :-1, :-1]
    c101 = coarse_vals[1:, :-1, 1:]
    c110 = coarse_vals[1:, 1:, :-1]
    c111 = coarse_vals[1:, 1:, 1:]

    c_min = np.minimum(
        np.minimum(np.minimum(c000, c001), np.minimum(c010, c011)),
        np.minimum(np.minimum(c100, c101), np.minimum(c110, c111)),
    )
    c_max = np.maximum(
        np.maximum(np.maximum(c000, c001), np.maximum(c010, c011)),
        np.maximum(np.maximum(c100, c101), np.maximum(c110, c111)),
    )
    c_min_abs = np.minimum(
        np.minimum(
            np.minimum(np.abs(c000), np.abs(c001)),
            np.minimum(np.abs(c010), np.abs(c011)),
        ),
        np.minimum(
            np.minimum(np.abs(c100), np.abs(c101)),
            np.minimum(np.abs(c110), np.abs(c111)),
        ),
    )

    c_mean_abs = np.abs(
        (c000 + c001 + c010 + c011 + c100 + c101 + c110 + c111) * np.float32(0.125)
    )

    coarse_step = B * spacing
    block_diag = float(np.linalg.norm(coarse_step))
    # Any point inside a block is <= 0.5 * block_diag from the center and <= 0.65 * block_diag
    # on average from the 8 corners. Using 0.75 * block_diag on the block mean (boosted by the
    # observed local Lipschitz factor (c_max - c_min) / block_diag) plus a 0.25 * block_diag
    # corner proximity guard catches thin/non-Lipschitz features while pruning empty space tightly.
    local_lip = np.maximum(
        np.float32(1.0),
        (c_max - c_min) / np.float32(max(block_diag, 1e-6)),
    )
    band_margin = np.float32(0.75 * block_diag) * local_lip
    corner_margin = np.float32(0.25 * block_diag)

    block_active = (
        ((c_min <= 0.0) & (c_max >= 0.0))
        | (c_mean_abs <= band_margin)
        | (c_min_abs <= corner_margin)
    )

    # Boundary blocks that reach interior (< 0) transition against the +1e3 outer halo
    boundary_mask = np.zeros_like(block_active)
    boundary_mask[0, :, :] = True
    boundary_mask[-1, :, :] = True
    boundary_mask[:, 0, :] = True
    boundary_mask[:, -1, :] = True
    boundary_mask[:, :, 0] = True
    boundary_mask[:, :, -1] = True
    block_active |= boundary_mask & (c_min < 0.0)

    # Small-feature safety: when sdf.bounds is finite and valid, activate coarse blocks
    # overlapping sdf.bounds if the shape is small compared to coarse cells or no blocks
    # were activated by coarse corners.
    sb = sdf.bounds
    if sb is not None and sb.is_valid:
        shape_size = np.asarray(sb.size, dtype=np.float64)
        if bool(np.any(shape_size < 2.5 * coarse_step)) or not bool(np.any(block_active)):
            ox = (cxs[1:] >= sb.bmin[0] - spacing[0]) & (
                cxs[:-1] <= sb.bmax[0] + spacing[0]
            )
            oy = (cys[1:] >= sb.bmin[1] - spacing[1]) & (
                cys[:-1] <= sb.bmax[1] + spacing[1]
            )
            oz = (czs[1:] >= sb.bmin[2] - spacing[2]) & (
                czs[:-1] <= sb.bmax[2] + spacing[2]
            )
            if bool(np.any(ox) and np.any(oy) and np.any(oz)):
                block_active |= ox[:, None, None] & oy[None, :, None] & oz[None, None, :]

    # If still zero active blocks, skip dense fallback only when conservative finite bounds
    # are provably disjoint from eval_bounds and all coarse corners are positive; otherwise
    # fall back to dense evaluation before concluding empty.
    if not bool(np.any(block_active)):
        if (
            sb is not None
            and sb.is_valid
            and bool(np.all(c_min > 0.0))
            and any(
                sb.bmax[i] < float(bmin[i]) - float(spacing[i])
                or sb.bmin[i] > float(bmax[i]) + float(spacing[i])
                for i in range(3)
            )
        ):
            padded = np.full(
                (nx + 2, ny + 2, nz + 2), _NARROW_BAND_SENTINEL, dtype=np.float32
            )
            return padded, eval_points, True
        padded, dense_eval = _evaluate_padded_grid_dense(sdf, bmin, bmax, dims)
        return padded, eval_points + dense_eval, False

    if bool(np.all(block_active)):
        padded, dense_eval = _evaluate_padded_grid_dense(sdf, bmin, bmax, dims)
        return padded, eval_points + dense_eval, False

    nbx, nby, nbz = ncx - 1, ncy - 1, ncz - 1
    bx_of_x = np.minimum(np.arange(nx, dtype=np.int64) // B, nbx - 1)
    by_of_y = np.minimum(np.arange(ny, dtype=np.int64) // B, nby - 1)
    bz_of_z = np.minimum(np.arange(nz, dtype=np.int64) // B, nbz - 1)

    # Stage 2: Fill inactive blocks with signed coarse polarity, evaluate active blocks finely
    padded = np.full((nx + 2, ny + 2, nz + 2), _NARROW_BAND_SENTINEL, dtype=np.float32)
    grid_interior = padded[1:-1, 1:-1, 1:-1]

    block_sentinel = np.where(
        c_max < 0.0, -_NARROW_BAND_SENTINEL, _NARROW_BAND_SENTINEL
    )
    grid_interior[:, :, :] = block_sentinel[
        bx_of_x[:, None, None], by_of_y[None, :, None], bz_of_z[None, None, :]
    ]

    def _blocks_to_fine(blocks: np.ndarray) -> np.ndarray:
        fa = blocks[
            bx_of_x[:, None, None], by_of_y[None, :, None], bz_of_z[None, None, :]
        ]
        # Include the upper shared boundary voxel (+1 along X, Y, Z) of every active block
        # so every Marching Cubes cell inside an active block has 8 exact SDF corners.
        fa[1:, :, :] = np.logical_or(fa[1:, :, :], fa[:-1, :, :])
        fa[:, 1:, :] = np.logical_or(fa[:, 1:, :], fa[:, :-1, :])
        fa[:, :, 1:] = np.logical_or(fa[:, :, 1:], fa[:, :, :-1])
        return fa

    def _eval_mask_into_grid(mask: np.ndarray) -> int:
        ix, iy, iz = np.nonzero(mask)
        n_pts = int(ix.size)
        for s0 in range(0, n_pts, _EVAL_CHUNK_SIZE):
            s1 = min(n_pts, s0 + _EVAL_CHUNK_SIZE)
            pts = np.empty((s1 - s0, 3), dtype=np.float32)
            pts[:, 0] = xs[ix[s0:s1]]
            pts[:, 1] = ys[iy[s0:s1]]
            pts[:, 2] = zs[iz[s0:s1]]
            vals = _eval_sdf_chunked_f32(sdf, pts)
            grid_interior[ix[s0:s1], iy[s0:s1], iz[s0:s1]] = vals
        return n_pts

    fine_active = _blocks_to_fine(block_active)
    eval_points += _eval_mask_into_grid(fine_active)
    evaluated = fine_active

    # Stage 3: Frontier sign-consistency expansion for non-unit-Lipschitz SDFs.
    # Whenever an evaluated interior voxel 6-adjacent to an unevaluated interior voxel
    # disagrees in sign with that neighbor's ±1e3 sentinel, activate the neighbor's coarse
    # block and evaluate its fine voxels. Guarantees zero sentinel-crossing MC edges.
    while not bool(np.all(block_active)):
        conflict = np.zeros_like(evaluated)

        a_ev, b_ev = evaluated[:-1, :, :], evaluated[1:, :, :]
        a_v, b_v = grid_interior[:-1, :, :], grid_interior[1:, :, :]
        conflict[1:, :, :] |= (
            a_ev
            & (~b_ev)
            & (((a_v <= 0.0) & (b_v > 0.0)) | ((a_v >= 0.0) & (b_v < 0.0)))
        )
        conflict[:-1, :, :] |= (
            b_ev
            & (~a_ev)
            & (((b_v <= 0.0) & (a_v > 0.0)) | ((b_v >= 0.0) & (a_v < 0.0)))
        )

        a_ev, b_ev = evaluated[:, :-1, :], evaluated[:, 1:, :]
        a_v, b_v = grid_interior[:, :-1, :], grid_interior[:, 1:, :]
        conflict[:, 1:, :] |= (
            a_ev
            & (~b_ev)
            & (((a_v <= 0.0) & (b_v > 0.0)) | ((a_v >= 0.0) & (b_v < 0.0)))
        )
        conflict[:, :-1, :] |= (
            b_ev
            & (~a_ev)
            & (((b_v <= 0.0) & (a_v > 0.0)) | ((b_v >= 0.0) & (a_v < 0.0)))
        )

        a_ev, b_ev = evaluated[:, :, :-1], evaluated[:, :, 1:]
        a_v, b_v = grid_interior[:, :, :-1], grid_interior[:, :, 1:]
        conflict[:, :, 1:] |= (
            a_ev
            & (~b_ev)
            & (((a_v <= 0.0) & (b_v > 0.0)) | ((a_v >= 0.0) & (b_v < 0.0)))
        )
        conflict[:, :, :-1] |= (
            b_ev
            & (~a_ev)
            & (((b_v <= 0.0) & (a_v > 0.0)) | ((b_v >= 0.0) & (a_v < 0.0)))
        )

        cx_i, cy_i, cz_i = np.nonzero(conflict)
        if cx_i.size == 0:
            break

        new_blocks = np.zeros_like(block_active)
        new_blocks[bx_of_x[cx_i], by_of_y[cy_i], bz_of_z[cz_i]] = True
        new_blocks &= ~block_active
        if not bool(np.any(new_blocks)):
            break

        block_active |= new_blocks
        new_fine = _blocks_to_fine(new_blocks) & (~evaluated)
        eval_points += _eval_mask_into_grid(new_fine)
        evaluated |= new_fine

    return padded, eval_points, True


def _compute_face_normals_and_areas(
    v: np.ndarray,
    tris: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    v0 = v[tris[:, 0]]
    v1 = v[tris[:, 1]]
    v2 = v[tris[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    twice_area = np.linalg.norm(cross, axis=1)
    unit = cross / np.maximum(twice_area[:, None], 1e-12)
    return unit, twice_area


def _tangential_relax_smooth_vertices(
    verts_mm: np.ndarray,
    tris: np.ndarray,
    spacing: np.ndarray,
    *,
    iterations: int = 4,
    weight: float = 0.50,
    crease_vertex_deg: float = 28.0,
    freeze_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Equalize Marching Cubes sliver triangles along the local tangent plane.

    Freezes halo vertices and sharp-crease vertices (whose incident face normals
    deviate from the vertex normal by more than *crease_vertex_deg*) so crisp
    SDF edges remain sharp while curved surfaces become uniform and fold-free.
    """
    n_verts = int(verts_mm.shape[0])
    if iterations <= 0 or n_verts == 0 or tris.shape[0] == 0:
        return verts_mm

    v = np.ascontiguousarray(verts_mm, dtype=np.float64)
    f = np.ascontiguousarray(tris, dtype=np.int64)
    min_spacing = float(np.min(spacing))
    max_step = 0.30 * min_spacing

    # Detect sharp crease vertices from initial Marching Cubes normals
    fn_unit, twice_area = _compute_face_normals_and_areas(v, f)
    raw_cross = fn_unit * twice_area[:, None]
    vn = np.zeros_like(v)
    np.add.at(vn, f[:, 0], raw_cross)
    np.add.at(vn, f[:, 1], raw_cross)
    np.add.at(vn, f[:, 2], raw_cross)
    vn_len = np.linalg.norm(vn, axis=1)
    vn_unit = vn / np.maximum(vn_len[:, None], 1e-12)

    min_dot = np.ones(n_verts, dtype=np.float64)
    for col in range(3):
        vi = f[:, col]
        dots = np.einsum("ij,ij->i", fn_unit, vn_unit[vi])
        valid = twice_area > 1e-10
        np.minimum.at(min_dot, vi[valid], dots[valid])

    crease_cos = math.cos(math.radians(float(crease_vertex_deg)))
    frozen = (min_dot < crease_cos) | (vn_len <= 1e-10)
    if freeze_mask is not None:
        frozen |= np.asarray(freeze_mask, dtype=bool)

    if bool(np.all(frozen)):
        return verts_mm

    # Precompute directed half-edge adjacency for 1-ring centroid averaging
    e_src = np.concatenate((f[:, 0], f[:, 1], f[:, 1], f[:, 2], f[:, 2], f[:, 0]))
    e_dst = np.concatenate((f[:, 1], f[:, 0], f[:, 2], f[:, 1], f[:, 0], f[:, 2]))
    deg = np.bincount(e_src, minlength=n_verts).astype(np.float64)
    inv_deg = 1.0 / np.maximum(deg, 1.0)
    flip_cos = math.cos(math.radians(25.0))

    for _ in range(int(iterations)):
        fn_old, area_old = _compute_face_normals_and_areas(v, f)
        cross_old = fn_old * area_old[:, None]
        vn = np.zeros_like(v)
        np.add.at(vn, f[:, 0], cross_old)
        np.add.at(vn, f[:, 1], cross_old)
        np.add.at(vn, f[:, 2], cross_old)
        vn_unit = vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)

        avg = np.zeros_like(v)
        np.add.at(avg, e_src, v[e_dst])
        avg *= inv_deg[:, None]

        lap = avg - v
        lap_tan = lap - np.einsum("ij,ij->i", lap, vn_unit)[:, None] * vn_unit
        delta = float(weight) * lap_tan
        delta_len = np.linalg.norm(delta, axis=1)
        over = delta_len > max_step
        if bool(np.any(over)):
            delta[over] *= (max_step / delta_len[over])[:, None]
        delta[frozen] = 0.0

        v_cand = v + delta
        fn_new, area_new = _compute_face_normals_and_areas(v_cand, f)
        n_dot = np.einsum("ij,ij->i", fn_old, fn_new)
        bad_tri = (area_old > 1e-10) & ((area_new < 0.10 * area_old) | (n_dot < flip_cos))
        if bool(np.any(bad_tri)):
            bad_verts = np.unique(f[bad_tri].ravel())
            v_cand[bad_verts] = v[bad_verts]
        v = v_cand

    return v.astype(np.float32)


def _project_vertices_to_zero_level_set(
    sdf: SDF3,
    verts_mm: np.ndarray,
    spacing: np.ndarray,
    steps: int,
    *,
    freeze_mask: np.ndarray | None = None,
    tris: np.ndarray | None = None,
) -> np.ndarray:
    """Damped Newton gradient projection of surface vertices onto f(v) = 0."""
    n_steps = int(steps)
    if n_steps <= 0 or verts_mm.shape[0] == 0:
        return verts_mm

    min_spacing = float(np.min(spacing))
    h = np.float32(max(0.25 * min_spacing, 1e-4))
    max_disp = 0.45 * min_spacing
    inv_2h = 0.5 / float(h)

    v = np.ascontiguousarray(verts_mm, dtype=np.float32)
    f_arr = None if (tris is None or tris.shape[0] == 0) else np.ascontiguousarray(tris, dtype=np.int64)
    tilt_cos = math.cos(math.radians(22.0))
    f = _eval_sdf_chunked_f32(sdf, v, raise_on_nonfinite=False)

    movable = np.isfinite(f)
    if freeze_mask is not None:
        movable &= ~freeze_mask

    conv_tol = max(1e-5, 1e-4 * min_spacing)
    for _ in range(n_steps):
        active_idx = np.nonzero(movable & (np.abs(f) > conv_tol))[0]
        if active_idx.size == 0:
            break

        v_act = v[active_idx]
        f_act = f[active_idx].astype(np.float64)

        p_xp = v_act.copy()
        p_xp[:, 0] += h
        p_xm = v_act.copy()
        p_xm[:, 0] -= h
        p_yp = v_act.copy()
        p_yp[:, 1] += h
        p_ym = v_act.copy()
        p_ym[:, 1] -= h
        p_zp = v_act.copy()
        p_zp[:, 2] += h
        p_zm = v_act.copy()
        p_zm[:, 2] -= h

        gx = (
            _eval_sdf_chunked_f32(sdf, p_xp, raise_on_nonfinite=False).astype(np.float64)
            - _eval_sdf_chunked_f32(sdf, p_xm, raise_on_nonfinite=False).astype(np.float64)
        ) * inv_2h
        gy = (
            _eval_sdf_chunked_f32(sdf, p_yp, raise_on_nonfinite=False).astype(np.float64)
            - _eval_sdf_chunked_f32(sdf, p_ym, raise_on_nonfinite=False).astype(np.float64)
        ) * inv_2h
        gz = (
            _eval_sdf_chunked_f32(sdf, p_zp, raise_on_nonfinite=False).astype(np.float64)
            - _eval_sdf_chunked_f32(sdf, p_zm, raise_on_nonfinite=False).astype(np.float64)
        ) * inv_2h

        g = np.column_stack((gx, gy, gz))
        g_norm = np.linalg.norm(g, axis=1)
        g_ok = np.isfinite(g_norm) & (g_norm > 1e-8)

        safe_norm = np.where(g_ok, g_norm, 1.0)
        step_len = np.clip(f_act / safe_norm, -max_disp, max_disp)
        step_len = np.where(g_ok, step_len, 0.0)
        delta = (step_len / safe_norm)[:, None] * g

        v_cand = (v_act.astype(np.float64) - delta).astype(np.float32)
        f_cand = _eval_sdf_chunked_f32(sdf, v_cand, raise_on_nonfinite=False)

        accept = (
            g_ok
            & np.isfinite(f_cand)
            & np.all(np.isfinite(v_cand), axis=1)
            & (np.abs(f_cand) < np.abs(f_act))
        )
        if not bool(np.any(accept)):
            break

        accepted_idx = active_idx[accept]
        v_next = v.copy()
        f_next = f.copy()
        v_next[accepted_idx] = v_cand[accept]
        f_next[accepted_idx] = f_cand[accept]

        if f_arr is not None:
            fn_old, area_old = _compute_face_normals_and_areas(v.astype(np.float64), f_arr)
            fn_new, area_new = _compute_face_normals_and_areas(v_next.astype(np.float64), f_arr)
            n_dot = np.einsum("ij,ij->i", fn_old, fn_new)
            bad_tri = (area_old > 1e-10) & ((area_new < 0.15 * area_old) | (n_dot < tilt_cos))
            if bool(np.any(bad_tri)):
                bad_verts = np.unique(f_arr[bad_tri].ravel())
                v_next[bad_verts] = v[bad_verts]
                f_next[bad_verts] = f[bad_verts]

        v = v_next
        f = f_next

    return v


def _mesh_to_valid_manifold(
    verts_mm: np.ndarray,
    tris: np.ndarray,
) -> m3d.Manifold | None:
    try:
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
            return candidate
    except (m3d.ManifoldError, ValueError, RuntimeError):
        return None
    return None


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


def _sdf_to_manifold_impl(
    sdf: SDF3,
    bounds_min: Sequence[float] | None,
    bounds_max: Sequence[float] | None,
    *,
    resolution: int,
    max_resolution: int,
    clip_to_box: bool,
    simplify_tol_mm: float,
    max_tris: int,
    narrow_band: bool,
    project_steps: int,
    auto_pad_mm: float,
    compute_residuals: bool,
    keep_largest_component: bool = False,
) -> tuple[m3d.Manifold, dict[str, Any]]:
    if not isinstance(sdf, SDF3):
        raise OrganicMeshError(f"Expected SDF3, got {type(sdf).__name__}")
    if int(project_steps) < 0:
        raise OrganicMeshError(
            f"project_steps must be >= 0, got {project_steps!r}"
        )

    exact_trim = getattr(sdf, "_exact_trim", None)
    mesh_sdf = sdf
    trim_planes: tuple[tuple[tuple[float, float, float], float], ...] = ()
    eff_auto_pad = float(auto_pad_mm)
    if exact_trim is not None:
        mesh_sdf, trim_planes = exact_trim
        eff_auto_pad = max(eff_auto_pad, 3.0)

    bmin, bmax, ext = _resolve_eval_bounds(sdf, bounds_min, bounds_max, eff_auto_pad)
    eff_max_voxels = _MAX_VOXELS_NARROW_BAND if narrow_band else _MAX_VOXELS
    dims, spacing, step = _compute_grid_shape(
        ext, resolution, max_resolution, max_voxels=eff_max_voxels
    )
    total_voxels = int(dims[0] * dims[1] * dims[2])

    t_eval_start = time.perf_counter()
    if narrow_band:
        padded, eval_points, narrow_band_used = _evaluate_padded_grid_narrow_band(
            mesh_sdf, bmin, bmax, dims, spacing
        )
    else:
        padded, eval_points = _evaluate_padded_grid_dense(mesh_sdf, bmin, bmax, dims)
        narrow_band_used = False
    eval_ms = (time.perf_counter() - t_eval_start) * 1000.0

    if float(np.min(padded[1:-1, 1:-1, 1:-1])) >= 0.0:
        raise OrganicMeshError(_format_empty_volume_error(sdf, bmin, bmax))

    t_mc_start = time.perf_counter()
    verts = np.empty((0, 3), dtype=np.float64)
    tris = np.empty((0, 3), dtype=np.uint32)
    try:
        with _warnings.catch_warnings():
            _warnings.filterwarnings(
                "ignore",
                message=r"Setting the shape on a NumPy array has been deprecated.*",
                category=DeprecationWarning,
            )
            mc_verts, mc_tris = mcubes.marching_cubes(-padded, 0.0)
        if len(mc_verts) > 0 and len(mc_tris) > 0:
            verts = np.asarray(mc_verts, dtype=np.float64)
            tris = np.asarray(mc_tris, dtype=np.uint32)
    except (ValueError, RuntimeError):
        verts = np.empty((0, 3), dtype=np.float64)
        tris = np.empty((0, 3), dtype=np.uint32)
    mc_ms = (time.perf_counter() - t_mc_start) * 1000.0

    man: m3d.Manifold | None = None
    project_ms = 0.0
    if verts.shape[0] > 0 and tris.shape[0] > 0:
        verts_mm = bmin + (verts - 1.0) * spacing
        if int(project_steps) > 0:
            t_proj_start = time.perf_counter()
            # Freeze artificial halo-cap vertices generated against the +1e3 outer border
            on_halo = np.any((verts < 1.0) | (verts > dims.astype(np.float64)), axis=1)
            relaxed_verts_mm = _tangential_relax_smooth_vertices(
                verts_mm,
                tris,
                spacing,
                freeze_mask=on_halo,
            )
            try:
                proj_verts_mm = _project_vertices_to_zero_level_set(
                    mesh_sdf,
                    relaxed_verts_mm,
                    spacing,
                    int(project_steps),
                    freeze_mask=on_halo,
                    tris=tris,
                )
            except TypeError:
                proj_verts_mm = _project_vertices_to_zero_level_set(
                    mesh_sdf,
                    relaxed_verts_mm,
                    spacing,
                    int(project_steps),
                    freeze_mask=on_halo,
                )
            project_ms = (time.perf_counter() - t_proj_start) * 1000.0
            man = _mesh_to_valid_manifold(proj_verts_mm, tris)

        if man is None:
            man = _mesh_to_valid_manifold(verts_mm, tris)

    if man is None:
        t_fb_start = time.perf_counter()
        man = _extract_via_level_set_fallback(padded, bmin, bmax, spacing, step)
        mc_ms += (time.perf_counter() - t_fb_start) * 1000.0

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

    if trim_planes:
        for normal, offset in trim_planes:
            man = man.trim_by_plane(normal, offset)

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

    parts = man.decompose()
    raw_num_components = int(len(parts))
    part_vols = sorted((float(p.volume()) for p in parts), reverse=True)
    warnings: list[str] = []

    if raw_num_components > 1:
        total_vol = sum(part_vols)
        largest_pct = (100.0 * part_vols[0] / total_vol) if total_vol > 0.0 else 0.0
        if keep_largest_component:
            man = max(parts, key=lambda p: float(p.volume()))
            warnings.append(
                f"Removed {raw_num_components - 1} disconnected fragment(s) "
                f"(kept largest component representing {largest_pct:.1f}% of volume)."
            )
        else:
            warnings.append(
                f"Mesh has {raw_num_components} disconnected components "
                f"(largest={largest_pct:.1f}% of volume); check thin walls or pass "
                "keep_largest_component=True."
            )

    mesh = man.to_mesh()
    if mesh.vert_properties.shape[0] == 0 or not np.all(
        np.isfinite(mesh.vert_properties[:, :3])
    ):
        raise OrganicMeshError("Final organic manifold contains non-finite vertices")

    mean_abs_residual_mm = 0.0
    max_abs_residual_mm = 0.0
    if compute_residuals:
        final_verts = np.ascontiguousarray(mesh.vert_properties[:, :3], dtype=np.float32)
        res_vals = np.abs(_eval_sdf_chunked_f32(sdf, final_verts))
        if res_vals.size > 0:
            mean_abs_residual_mm = float(np.mean(res_vals))
            max_abs_residual_mm = float(np.max(res_vals))

    final_num_components = 1 if (keep_largest_component and raw_num_components > 1) else raw_num_components
    stats: dict[str, Any] = {
        "eval_points": int(eval_points),
        "total_voxels": int(total_voxels),
        "narrow_band_used": bool(narrow_band_used),
        "eval_ms": float(eval_ms),
        "mc_ms": float(mc_ms),
        "project_ms": float(project_ms),
        "mean_abs_residual_mm": float(mean_abs_residual_mm),
        "max_abs_residual_mm": float(max_abs_residual_mm),
        "num_components": int(final_num_components),
        "raw_num_components": int(raw_num_components),
        "component_volumes_mm3": [round(v, 3) for v in part_vols[:16]],
        "warnings": warnings,
    }
    return man, stats


def sdf_to_manifold_with_stats(
    sdf: SDF3,
    bounds_min: Sequence[float] | None = None,
    bounds_max: Sequence[float] | None = None,
    *,
    resolution: int = 72,
    max_resolution: int = _MAX_RESOLUTION,
    clip_to_box: bool = False,
    simplify_tol_mm: float = 0.05,
    max_tris: int = 40_000,
    narrow_band: bool = True,
    project_steps: int = 2,
    auto_pad_mm: float = 2.0,
    keep_largest_component: bool = False,
) -> tuple[m3d.Manifold, dict[str, Any]]:
    """Evaluate an SDF3 on a bounded millimeter grid and return (Manifold, stats)."""
    return _sdf_to_manifold_impl(
        sdf,
        bounds_min,
        bounds_max,
        resolution=resolution,
        max_resolution=max_resolution,
        clip_to_box=clip_to_box,
        simplify_tol_mm=simplify_tol_mm,
        max_tris=max_tris,
        narrow_band=narrow_band,
        project_steps=project_steps,
        auto_pad_mm=auto_pad_mm,
        compute_residuals=True,
        keep_largest_component=keep_largest_component,
    )


def sdf_to_manifold(
    sdf: SDF3,
    bounds_min: Sequence[float] | None = None,
    bounds_max: Sequence[float] | None = None,
    *,
    resolution: int = 72,
    max_resolution: int = _MAX_RESOLUTION,
    clip_to_box: bool = False,
    simplify_tol_mm: float = 0.05,
    max_tris: int = 40_000,
    narrow_band: bool = True,
    project_steps: int = 2,
    auto_pad_mm: float = 2.0,
    keep_largest_component: bool = False,
) -> m3d.Manifold:
    """Evaluate an SDF3 on a bounded millimeter grid and extract a watertight Manifold."""
    man, _ = _sdf_to_manifold_impl(
        sdf,
        bounds_min,
        bounds_max,
        resolution=resolution,
        max_resolution=max_resolution,
        clip_to_box=clip_to_box,
        simplify_tol_mm=simplify_tol_mm,
        max_tris=max_tris,
        narrow_band=narrow_band,
        project_steps=project_steps,
        auto_pad_mm=auto_pad_mm,
        compute_residuals=False,
        keep_largest_component=keep_largest_component,
    )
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
