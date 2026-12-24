from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .bounds import Bounds3
from .primitives import AlignSpec, SDF3, Vec3Like, _apply_align, _as_vec3, _catmull_rom_eval


# ---------------------------------------------------------------------------
# 2D Geometry & Spline Helpers
# ---------------------------------------------------------------------------


def _clean_2d_points(
    points: Sequence[Sequence[float]],
    *,
    name: str,
    closed: bool = False,
) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] == 0:
        raise ValueError(f"{name} must be a sequence of (x, y) pairs, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")

    cleaned: list[np.ndarray] = [arr[0]]
    for pt in arr[1:]:
        if float(np.hypot(pt[0] - cleaned[-1][0], pt[1] - cleaned[-1][1])) > 1e-12:
            cleaned.append(pt)
    if closed and len(cleaned) > 1:
        if float(np.hypot(cleaned[-1][0] - cleaned[0][0], cleaned[-1][1] - cleaned[0][1])) <= 1e-12:
            cleaned.pop()
    return np.asarray(cleaned, dtype=np.float64)


def _as_vec2(v: Sequence[float] | np.ndarray, *, name: str) -> tuple[float, float]:
    arr = np.asarray(v, dtype=np.float64)
    if arr.shape != (2,):
        raise ValueError(f"{name} must have length 2, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain finite values")
    return (float(arr[0]), float(arr[1]))


def _as_pos_vec2(v: Sequence[float] | np.ndarray, *, name: str) -> tuple[float, float]:
    x, y = _as_vec2(v, name=name)
    if x <= 0.0 or y <= 0.0:
        raise ValueError(f"{name} must be strictly positive, got ({x}, {y})")
    return (x, y)


def _prepare_polygon_edges(
    poly64: np.ndarray,
    *,
    skip_axis_edges: bool = False,
) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    """Precompute segment parameters for both float64 and float32 evaluation."""
    n = poly64.shape[0]
    edges64: list[tuple[Any, ...]] = []
    edges32: list[tuple[Any, ...]] = []

    for i in range(n):
        ax = float(poly64[i, 0])
        ay = float(poly64[i, 1])
        j = (i + 1) % n
        bx = float(poly64[j, 0])
        by = float(poly64[j, 1])
        ex = bx - ax
        ey = by - ay
        e2 = ex * ex + ey * ey
        if e2 <= 1e-24:
            continue
        inv_e2 = 1.0 / e2
        slope_x = None if abs(ey) <= 1e-18 else (ex / ey)
        is_axis = bool(skip_axis_edges and abs(ax) <= 1e-12 and abs(bx) <= 1e-12)

        edges64.append(
            (
                np.float64(ax),
                np.float64(ay),
                np.float64(by),
                np.float64(ex),
                np.float64(ey),
                np.float64(inv_e2),
                None if slope_x is None else np.float64(slope_x),
                is_axis,
            )
        )
        edges32.append(
            (
                np.float32(ax),
                np.float32(ay),
                np.float32(by),
                np.float32(ex),
                np.float32(ey),
                np.float32(inv_e2),
                None if slope_x is None else np.float32(slope_x),
                is_axis,
            )
        )

    if not edges64:
        raise ValueError("Polygon must have at least one non-degenerate edge")
    return edges64, edges32


def _eval_polygon_edges_2d(
    px: np.ndarray,
    py: np.ndarray,
    edges64: list[tuple[Any, ...]],
    edges32: list[tuple[Any, ...]],
) -> np.ndarray:
    """Exact winding-invariant 2D polygon SDF preserving input float dtype."""
    dtype = px.dtype
    dtype_t = dtype.type
    zero = dtype_t(0.0)
    one = dtype_t(1.0)
    edges = edges32 if dtype == np.float32 else edges64

    min_d2 = np.full(px.shape, np.inf, dtype=dtype)
    inside = np.zeros(px.shape, dtype=bool)

    for ax, ay, by, ex, ey, inv_e2, slope_x, is_axis in edges:
        if not is_axis:
            wx = px - ax
            wy = py - ay
            t = np.clip((wx * ex + wy * ey) * inv_e2, zero, one)
            dx = wx - ex * t
            dy = wy - ey * t
            d2 = dx * dx + dy * dy
            np.minimum(min_d2, d2, out=min_d2)
            if slope_x is not None:
                cross = ((ay > py) != (by > py)) & (px < ax + (py - ay) * slope_x)
                inside ^= cross

    dist = np.sqrt(min_d2)
    return np.where(inside, -dist, dist)


def _polygon_sdf_2d(
    px: np.ndarray,
    py: np.ndarray,
    poly: np.ndarray,
    *,
    skip_axis_edges: bool = False,
) -> np.ndarray:
    """Exact vectorized 2D signed distance to a closed polygon (CW/CCW invariant)."""
    poly64 = np.asarray(poly, dtype=np.float64)
    edges64, edges32 = _prepare_polygon_edges(poly64, skip_axis_edges=skip_axis_edges)
    return _eval_polygon_edges_2d(px, py, edges64, edges32)


def _cubic_coeffs_catmull_rom(
    knots: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return per-segment cubic coefficients (c0, c1, c2, c3) for uniform Catmull-Rom."""
    n = knots.shape[0]
    m = n - 1
    c0 = np.empty(m, dtype=np.float64)
    c1 = np.empty(m, dtype=np.float64)
    c2 = np.empty(m, dtype=np.float64)
    c3 = np.empty(m, dtype=np.float64)
    for i in range(m):
        v1 = float(knots[i])
        v2 = float(knots[i + 1])
        v0 = float(knots[i - 1]) if i > 0 else (2.0 * v1 - v2)
        v3 = float(knots[i + 2]) if (i + 2) < n else (2.0 * v2 - v1)
        c0[i] = v1
        c1[i] = 0.5 * (-v0 + v2)
        c2[i] = 0.5 * (2.0 * v0 - 5.0 * v1 + 4.0 * v2 - v3)
        c3[i] = 0.5 * (-v0 + 3.0 * v1 - 3.0 * v2 + v3)
    return c0, c1, c2, c3


def _cubic_interval_bounds(c0: float, c1: float, c2: float, c3: float) -> tuple[float, float]:
    """Exact [min, max] of c3*t^3 + c2*t^2 + c1*t + c0 on t in [0, 1]."""
    ts = [0.0, 1.0]
    a = 3.0 * c3
    b = 2.0 * c2
    c = c1
    if abs(a) <= 1e-14:
        if abs(b) > 1e-14:
            t_root = -c / b
            if 0.0 < t_root < 1.0:
                ts.append(t_root)
    else:
        disc = b * b - 4.0 * a * c
        if disc >= 0.0:
            sqrt_disc = math.sqrt(disc)
            for t_root in ((-b - sqrt_disc) / (2.0 * a), (-b + sqrt_disc) / (2.0 * a)):
                if 0.0 < t_root < 1.0:
                    ts.append(t_root)
    vals = [((c3 * t + c2) * t + c1) * t + c0 for t in ts]
    return (min(vals), max(vals))


def _cubic_derivative_max_abs(c1: float, c2: float, c3: float) -> float:
    """Exact max |3*c3*t^2 + 2*c2*t + c1| on t in [0, 1]."""
    ts = [0.0, 1.0]
    if abs(c3) > 1e-14:
        t_v = -c2 / (3.0 * c3)
        if 0.0 < t_v < 1.0:
            ts.append(t_v)
    return max(abs((3.0 * c3 * t + 2.0 * c2) * t + c1) for t in ts)


def _rotated_local_bounds_2d(
    aabb: tuple[float, float, float, float],
    r_max: float,
    ang_lo: float,
    ang_hi: float,
) -> tuple[float, float, float, float]:
    """Conservative 2D AABB for a shape rotated through angle interval [ang_lo, ang_hi]."""
    x0, y0, x1, y1 = aabb
    if abs(ang_lo) <= 1e-12 and abs(ang_hi) <= 1e-12:
        return aabb

    corners = ((x0, y0), (x0, y1), (x1, y0), (x1, y1))
    if abs(ang_hi - ang_lo) <= 1e-12:
        ca = math.cos(ang_lo)
        sa = math.sin(ang_lo)
        xs = [cx * ca - cy * sa for cx, cy in corners]
        ys = [cx * sa + cy * ca for cx, cy in corners]
        return (
            max(min(xs), -r_max),
            max(min(ys), -r_max),
            min(max(xs), r_max),
            min(max(ys), r_max),
        )

    if ang_hi - ang_lo >= 2.0 * math.pi:
        return (-r_max, -r_max, r_max, r_max)

    half_pi = 0.5 * math.pi
    xs_all: list[float] = []
    ys_all: list[float] = []
    for cx, cy in corners:
        rc = math.hypot(cx, cy)
        if rc <= 1e-12:
            xs_all.append(0.0)
            ys_all.append(0.0)
            continue
        phi0 = math.atan2(cy, cx)
        a0 = phi0 + ang_lo
        a1 = phi0 + ang_hi
        cands = [a0, a1]
        k_start = math.floor(a0 / half_pi) + 1
        k_end = math.ceil(a1 / half_pi) - 1
        for k in range(k_start, k_end + 1):
            cands.append(k * half_pi)
        for ang in cands:
            xs_all.append(rc * math.cos(ang))
            ys_all.append(rc * math.sin(ang))

    return (
        max(min(xs_all), -r_max),
        max(min(ys_all), -r_max),
        min(max(xs_all), r_max),
        min(max(ys_all), r_max),
    )


# ---------------------------------------------------------------------------
# 2D -> 3D Primitives
# ---------------------------------------------------------------------------


def revolve(
    profile_rz: Sequence[Sequence[float]],
    *,
    close_to_axis: bool = True,
    smooth_profile: bool = False,
    samples_per_seg: int = 6,
    center: Vec3Like = (0.0, 0.0, 0.0),
    align: AlignSpec = None,
) -> SDF3:
    """Revolve a 2D (r, z) polyline/Catmull-Rom profile around the +Z axis."""
    steps = int(samples_per_seg)
    if steps < 1:
        raise ValueError(f"samples_per_seg must be >= 1, got {steps}")
    c64 = _as_vec3(center, name="center")
    c32 = c64.astype(np.float32)

    pts = _clean_2d_points(profile_rz, name="profile_rz", closed=not close_to_axis)
    if np.any(pts[:, 0] < 0.0):
        raise ValueError("revolve profile_rz radial coordinates r must be >= 0")

    if close_to_axis:
        if pts.shape[0] < 2:
            raise ValueError(
                f"revolve(..., close_to_axis=True) requires at least 2 points, got {pts.shape[0]}"
            )
        if smooth_profile:
            n = pts.shape[0]
            sampled: list[np.ndarray] = []
            for i in range(n - 1):
                p1 = pts[i]
                p2 = pts[i + 1]
                p0 = pts[i - 1] if i > 0 else (2.0 * p1 - p2)
                p3 = pts[i + 2] if (i + 2) < n else (2.0 * p2 - p1)
                for j in range(steps):
                    t = j / steps
                    sp = _catmull_rom_eval(p0, p1, p2, p3, t)
                    if sp[0] < 0.0:
                        sp = np.array([0.0, float(sp[1])], dtype=np.float64)
                    sampled.append(sp)
            sampled.append(pts[-1])
            contour = np.asarray(sampled, dtype=np.float64)
        else:
            contour = pts

        poly_pts: list[np.ndarray] = [row for row in contour]
        if float(contour[-1, 0]) > 1e-9:
            poly_pts.append(np.array([0.0, float(contour[-1, 1])], dtype=np.float64))
        if float(contour[0, 0]) > 1e-9:
            poly_pts.append(np.array([0.0, float(contour[0, 1])], dtype=np.float64))
        poly64 = _clean_2d_points(poly_pts, name="revolve polygon", closed=True)
    else:
        if pts.shape[0] < 3:
            raise ValueError(
                f"revolve(..., close_to_axis=False) requires at least 3 distinct points, got {pts.shape[0]}"
            )
        if smooth_profile:
            n = pts.shape[0]
            sampled_closed: list[np.ndarray] = []
            for i in range(n):
                p0 = pts[(i - 1) % n]
                p1 = pts[i]
                p2 = pts[(i + 1) % n]
                p3 = pts[(i + 2) % n]
                for j in range(steps):
                    t = j / steps
                    sp = _catmull_rom_eval(p0, p1, p2, p3, t)
                    if sp[0] < 0.0:
                        sp = np.array([0.0, float(sp[1])], dtype=np.float64)
                    sampled_closed.append(sp)
            poly64 = _clean_2d_points(sampled_closed, name="revolve smooth loop", closed=True)
        else:
            poly64 = pts

    if poly64.shape[0] < 3:
        raise ValueError("revolve profile collapsed to fewer than 3 distinct vertices")
    r_max = float(np.max(poly64[:, 0]))
    if r_max <= 1e-9:
        raise ValueError("revolve profile must have positive maximum radius r > 0")

    edges64, edges32 = _prepare_polygon_edges(poly64, skip_axis_edges=True)

    def _eval(p: np.ndarray) -> np.ndarray:
        q = p - (c32 if p.dtype == np.float32 else c64)
        rq = np.hypot(q[:, 0], q[:, 1])
        zq = q[:, 2]
        return _eval_polygon_edges_2d(rq, zq, edges64, edges32)

    z_min = float(np.min(poly64[:, 1]))
    z_max = float(np.max(poly64[:, 1]))
    cx, cy, cz = float(c64[0]), float(c64[1]), float(c64[2])
    bounds = Bounds3(
        (cx - r_max, cy - r_max, cz + z_min),
        (cx + r_max, cy + r_max, cz + z_max),
    )
    return _apply_align(SDF3(_eval, bounds), align, c64)


def extrude_polygon(
    points_2d: Sequence[Sequence[float]],
    height: float,
    *,
    bevel: float = 0.0,
    center: Vec3Like = (0.0, 0.0, 0.0),
    align: AlignSpec = None,
) -> SDF3:
    """Extrude a 2D polygon along Z (winding-invariant) with optional rounded bevel."""
    poly64 = _clean_2d_points(points_2d, name="points_2d", closed=True)
    if poly64.shape[0] < 3:
        raise ValueError(
            f"extrude_polygon requires at least 3 distinct 2D points, got {poly64.shape[0]}"
        )

    h = float(height)
    if not math.isfinite(h) or h <= 0.0:
        raise ValueError(f"extrude_polygon height must be finite and positive, got {height!r}")

    b = float(bevel)
    if not math.isfinite(b) or b < 0.0:
        raise ValueError(f"extrude_polygon bevel must be finite and non-negative, got {bevel!r}")

    half_h = 0.5 * h
    b_eff = min(b, half_h)
    c64 = _as_vec3(center, name="center")
    c32 = c64.astype(np.float32)
    edges64, edges32 = _prepare_polygon_edges(poly64, skip_axis_edges=False)

    half_h_inner = half_h - b_eff

    def _eval(p: np.ndarray) -> np.ndarray:
        dtype_t = p.dtype.type
        zero = dtype_t(0.0)
        q = p - (c32 if p.dtype == np.float32 else c64)
        d2 = _eval_polygon_edges_2d(q[:, 0], q[:, 1], edges64, edges32)
        if b_eff > 0.0:
            be = dtype_t(b_eff)
            d2_adj = d2 + be
            d_z = np.abs(q[:, 2]) - dtype_t(half_h_inner)
            outside = np.hypot(np.maximum(d2_adj, zero), np.maximum(d_z, zero))
            inside = np.minimum(np.maximum(d2_adj, d_z), zero)
            return outside + inside - be
        d_z = np.abs(q[:, 2]) - dtype_t(half_h)
        outside = np.hypot(np.maximum(d2, zero), np.maximum(d_z, zero))
        inside = np.minimum(np.maximum(d2, d_z), zero)
        return outside + inside

    x_min = float(np.min(poly64[:, 0]))
    x_max = float(np.max(poly64[:, 0]))
    y_min = float(np.min(poly64[:, 1]))
    y_max = float(np.max(poly64[:, 1]))
    cx, cy, cz = float(c64[0]), float(c64[1]), float(c64[2])
    bounds = Bounds3(
        (cx + x_min, cy + y_min, cz - half_h),
        (cx + x_max, cy + y_max, cz + half_h),
    )
    return _apply_align(SDF3(_eval, bounds), align, c64)


# ---------------------------------------------------------------------------
# Loft Sections
# ---------------------------------------------------------------------------

_SECTION_SHAPE_KEYS = ("circle", "ellipse", "rect", "polygon")
_SECTION_ALLOWED_KEYS = frozenset(
    {"z", "circle", "ellipse", "rect", "polygon", "radius", "offset", "angle_deg"}
)


def _compile_section_2d(
    sec: Mapping[str, Any],
    idx: int,
) -> tuple[
    float,
    float,
    float,
    float,
    Callable[[np.ndarray, np.ndarray], np.ndarray],
    tuple[float, float, float, float],
    float,
]:
    if not isinstance(sec, Mapping):
        raise TypeError(f"loft_sections[{idx}] must be a mapping, got {type(sec).__name__}")

    unknown = set(sec.keys()) - _SECTION_ALLOWED_KEYS
    if unknown:
        raise ValueError(f"loft_sections[{idx}] has unknown keys: {sorted(unknown)}")

    if "z" not in sec:
        raise ValueError(f"loft_sections[{idx}] is missing required key 'z'")
    z_val = float(sec["z"])
    if not math.isfinite(z_val):
        raise ValueError(f"loft_sections[{idx}]['z'] must be finite, got {sec['z']!r}")

    present_shapes = [k for k in _SECTION_SHAPE_KEYS if k in sec]
    if len(present_shapes) != 1:
        raise ValueError(
            f"loft_sections[{idx}] must specify exactly one of {_SECTION_SHAPE_KEYS}, "
            f"got {present_shapes}"
        )
    shape_key = present_shapes[0]

    if "radius" in sec and shape_key != "rect":
        raise ValueError(
            f"loft_sections[{idx}] 'radius' is only valid with 'rect' sections"
        )

    ox, oy = _as_vec2(sec.get("offset", (0.0, 0.0)), name=f"loft_sections[{idx}]['offset']")
    ang_deg = float(sec.get("angle_deg", 0.0))
    if not math.isfinite(ang_deg):
        raise ValueError(
            f"loft_sections[{idx}]['angle_deg'] must be finite, got {sec.get('angle_deg')!r}"
        )
    ang_rad = math.radians(ang_deg)

    if shape_key == "circle":
        r = float(sec["circle"])
        if not math.isfinite(r) or r <= 0.0:
            raise ValueError(
                f"loft_sections[{idx}]['circle'] radius must be positive, got {sec['circle']!r}"
            )

        def _circle_sdf(lx: np.ndarray, ly: np.ndarray, _r: float = r) -> np.ndarray:
            return np.hypot(lx, ly) - lx.dtype.type(_r)

        return z_val, ox, oy, ang_rad, _circle_sdf, (-r, -r, r, r), r

    if shape_key == "ellipse":
        rx, ry = _as_pos_vec2(sec["ellipse"], name=f"loft_sections[{idx}]['ellipse']")
        inv_rx = 1.0 / rx
        inv_ry = 1.0 / ry
        inv_rx2 = inv_rx * inv_rx
        inv_ry2 = inv_ry * inv_ry
        min_r = min(rx, ry)

        def _ellipse_sdf(
            lx: np.ndarray,
            ly: np.ndarray,
            _irx: float = inv_rx,
            _iry: float = inv_ry,
            _irx2: float = inv_rx2,
            _iry2: float = inv_ry2,
            _min_r: float = min_r,
        ) -> np.ndarray:
            dt = lx.dtype.type
            k0 = np.hypot(lx * dt(_irx), ly * dt(_iry))
            k1 = np.hypot(lx * dt(_irx2), ly * dt(_iry2))
            return np.where(
                k0 < dt(1e-7),
                dt(-_min_r),
                k0 * (k0 - dt(1.0)) / np.maximum(k1, dt(1e-12)),
            )

        return z_val, ox, oy, ang_rad, _ellipse_sdf, (-rx, -ry, rx, ry), max(rx, ry)

    if shape_key == "rect":
        wx, wy = _as_pos_vec2(sec["rect"], name=f"loft_sections[{idx}]['rect']")
        r_corner = float(sec.get("radius", 0.0))
        if not math.isfinite(r_corner) or r_corner < 0.0:
            raise ValueError(
                f"loft_sections[{idx}]['radius'] must be non-negative, got {r_corner!r}"
            )
        r_eff = min(r_corner, 0.5 * min(wx, wy))
        hx_in = 0.5 * wx - r_eff
        hy_in = 0.5 * wy - r_eff

        def _rect_sdf(
            lx: np.ndarray,
            ly: np.ndarray,
            _hx: float = hx_in,
            _hy: float = hy_in,
            _re: float = r_eff,
        ) -> np.ndarray:
            dt = lx.dtype.type
            zero = dt(0.0)
            dx = np.abs(lx) - dt(_hx)
            dy = np.abs(ly) - dt(_hy)
            outside = np.hypot(np.maximum(dx, zero), np.maximum(dy, zero))
            inside = np.minimum(np.maximum(dx, dy), zero)
            if _re > 0.0:
                return outside + inside - dt(_re)
            return outside + inside

        hx = 0.5 * wx
        hy = 0.5 * wy
        return (
            z_val,
            ox,
            oy,
            ang_rad,
            _rect_sdf,
            (-hx, -hy, hx, hy),
            math.hypot(hx, hy),
        )

    # shape_key == "polygon"
    poly64 = _clean_2d_points(sec["polygon"], name=f"loft_sections[{idx}]['polygon']", closed=True)
    if poly64.shape[0] < 3:
        raise ValueError(
            f"loft_sections[{idx}]['polygon'] requires at least 3 distinct points, got {poly64.shape[0]}"
        )
    edges64, edges32 = _prepare_polygon_edges(poly64, skip_axis_edges=False)

    def _poly_sdf(
        lx: np.ndarray,
        ly: np.ndarray,
        _e64: list[tuple[Any, ...]] = edges64,
        _e32: list[tuple[Any, ...]] = edges32,
    ) -> np.ndarray:
        return _eval_polygon_edges_2d(lx, ly, _e64, _e32)

    aabb = (
        float(np.min(poly64[:, 0])),
        float(np.min(poly64[:, 1])),
        float(np.max(poly64[:, 0])),
        float(np.max(poly64[:, 1])),
    )
    r_max = float(np.max(np.hypot(poly64[:, 0], poly64[:, 1])))
    return z_val, ox, oy, ang_rad, _poly_sdf, aabb, r_max


def loft_sections(
    sections: Sequence[Mapping[str, Any]],
    *,
    interp: str = "catmull_rom",
    center: Vec3Like = (0.0, 0.0, 0.0),
    align: AlignSpec = None,
) -> SDF3:
    """Frame-first loft between 2+ horizontal Z cross-sections."""
    interp_mode = str(interp).strip().lower()
    if interp_mode not in ("catmull_rom", "linear", "smooth"):
        raise ValueError(
            f"loft_sections interp must be 'catmull_rom', 'linear', or 'smooth', got {interp!r}"
        )

    sec_list = list(sections)
    if len(sec_list) < 2:
        raise ValueError(f"loft_sections requires at least 2 sections, got {len(sec_list)}")

    c64 = _as_vec3(center, name="center")
    c32 = c64.astype(np.float32)

    compiled = [_compile_section_2d(sec, idx) for idx, sec in enumerate(sec_list)]
    n = len(compiled)
    z_knots64 = np.array([item[0] for item in compiled], dtype=np.float64)
    if np.any(np.diff(z_knots64) <= 0.0):
        raise ValueError(
            f"loft_sections z values must be strictly increasing, got {z_knots64.tolist()}"
        )

    ox_knots64 = np.array([item[1] for item in compiled], dtype=np.float64)
    oy_knots64 = np.array([item[2] for item in compiled], dtype=np.float64)
    ang_knots64 = np.array([item[3] for item in compiled], dtype=np.float64)
    sec_fns = [item[4] for item in compiled]
    sec_aabbs = [item[5] for item in compiled]
    sec_rmaxs = [item[6] for item in compiled]

    z_0 = float(z_knots64[0])
    z_last = float(z_knots64[-1])
    z_mid = 0.5 * (z_0 + z_last)
    half_h = 0.5 * (z_last - z_0)

    dz64 = np.diff(z_knots64)
    inv_dz64 = 1.0 / dz64

    use_cr = interp_mode == "catmull_rom" and n >= 3
    use_smooth = interp_mode == "smooth"

    # Precompute spline coefficients and conservative bounds + max centerline slope
    max_slope = 0.0
    b_x_min = math.inf
    b_y_min = math.inf
    b_x_max = -math.inf
    b_y_max = -math.inf

    if use_cr:
        ox_c64 = _cubic_coeffs_catmull_rom(ox_knots64)
        oy_c64 = _cubic_coeffs_catmull_rom(oy_knots64)
        ang_c64 = _cubic_coeffs_catmull_rom(ang_knots64)
        ox_c32 = tuple(arr.astype(np.float32) for arr in ox_c64)
        oy_c32 = tuple(arr.astype(np.float32) for arr in oy_c64)
        ang_c32 = tuple(arr.astype(np.float32) for arr in ang_c64)
        for i in range(n - 1):
            ox_lo, ox_hi = _cubic_interval_bounds(
                float(ox_c64[0][i]), float(ox_c64[1][i]), float(ox_c64[2][i]), float(ox_c64[3][i])
            )
            oy_lo, oy_hi = _cubic_interval_bounds(
                float(oy_c64[0][i]), float(oy_c64[1][i]), float(oy_c64[2][i]), float(oy_c64[3][i])
            )
            ang_lo, ang_hi = _cubic_interval_bounds(
                float(ang_c64[0][i]),
                float(ang_c64[1][i]),
                float(ang_c64[2][i]),
                float(ang_c64[3][i]),
            )
            dox_max = _cubic_derivative_max_abs(
                float(ox_c64[1][i]), float(ox_c64[2][i]), float(ox_c64[3][i])
            )
            doy_max = _cubic_derivative_max_abs(
                float(oy_c64[1][i]), float(oy_c64[2][i]), float(oy_c64[3][i])
            )
            seg_slope = math.hypot(dox_max, doy_max) / float(dz64[i])
            if seg_slope > max_slope:
                max_slope = seg_slope

            loc_a = _rotated_local_bounds_2d(sec_aabbs[i], sec_rmaxs[i], ang_lo, ang_hi)
            loc_b = _rotated_local_bounds_2d(sec_aabbs[i + 1], sec_rmaxs[i + 1], ang_lo, ang_hi)
            b_x_min = min(b_x_min, ox_lo + min(loc_a[0], loc_b[0]))
            b_y_min = min(b_y_min, oy_lo + min(loc_a[1], loc_b[1]))
            b_x_max = max(b_x_max, ox_hi + max(loc_a[2], loc_b[2]))
            b_y_max = max(b_y_max, oy_hi + max(loc_a[3], loc_b[3]))
    else:
        ox_c64 = oy_c64 = ang_c64 = None  # type: ignore[assignment]
        ox_c32 = oy_c32 = ang_c32 = None  # type: ignore[assignment]
        deriv_scale = 1.5 if use_smooth else 1.0
        for i in range(n - 1):
            ox_lo = min(float(ox_knots64[i]), float(ox_knots64[i + 1]))
            ox_hi = max(float(ox_knots64[i]), float(ox_knots64[i + 1]))
            oy_lo = min(float(oy_knots64[i]), float(oy_knots64[i + 1]))
            oy_hi = max(float(oy_knots64[i]), float(oy_knots64[i + 1]))
            ang_lo = min(float(ang_knots64[i]), float(ang_knots64[i + 1]))
            ang_hi = max(float(ang_knots64[i]), float(ang_knots64[i + 1]))
            seg_slope = (
                deriv_scale
                * math.hypot(
                    float(ox_knots64[i + 1] - ox_knots64[i]),
                    float(oy_knots64[i + 1] - oy_knots64[i]),
                )
                / float(dz64[i])
            )
            if seg_slope > max_slope:
                max_slope = seg_slope

            loc_a = _rotated_local_bounds_2d(sec_aabbs[i], sec_rmaxs[i], ang_lo, ang_hi)
            loc_b = _rotated_local_bounds_2d(sec_aabbs[i + 1], sec_rmaxs[i + 1], ang_lo, ang_hi)
            b_x_min = min(b_x_min, ox_lo + min(loc_a[0], loc_b[0]))
            b_y_min = min(b_y_min, oy_lo + min(loc_a[1], loc_b[1]))
            b_x_max = max(b_x_max, ox_hi + max(loc_a[2], loc_b[2]))
            b_y_max = max(b_y_max, oy_hi + max(loc_a[3], loc_b[3]))

    slope_factor = 1.0 / math.sqrt(1.0 + max_slope * max_slope)

    z_knots32 = z_knots64.astype(np.float32)
    inv_dz32 = inv_dz64.astype(np.float32)
    ox_knots32 = ox_knots64.astype(np.float32)
    oy_knots32 = oy_knots64.astype(np.float32)
    ang_knots32 = ang_knots64.astype(np.float32)

    def _eval(p: np.ndarray) -> np.ndarray:
        is_f32 = p.dtype == np.float32
        dt = p.dtype.type
        zero = dt(0.0)
        one = dt(1.0)

        q = p - (c32 if is_f32 else c64)
        qx = q[:, 0]
        qy = q[:, 1]
        qz = q[:, 2]

        zk = z_knots32 if is_f32 else z_knots64
        idz = inv_dz32 if is_f32 else inv_dz64
        z_eval = np.clip(qz, dt(z_0), dt(z_last))

        if n == 2:
            t = np.clip((z_eval - zk[0]) * idz[0], zero, one)
            seg = None
        else:
            seg = np.clip(np.searchsorted(zk, z_eval, side="right") - 1, 0, n - 2)
            t = np.clip((z_eval - zk[seg]) * idz[seg], zero, one)

        if use_smooth:
            w = t * t * (dt(3.0) - dt(2.0) * t)
        else:
            w = t

        if use_cr:
            assert seg is not None
            ox_c = ox_c32 if is_f32 else ox_c64
            oy_c = oy_c32 if is_f32 else oy_c64
            ang_c = ang_c32 if is_f32 else ang_c64
            ox = ((ox_c[3][seg] * t + ox_c[2][seg]) * t + ox_c[1][seg]) * t + ox_c[0][seg]
            oy = ((oy_c[3][seg] * t + oy_c[2][seg]) * t + oy_c[1][seg]) * t + oy_c[0][seg]
            ang = ((ang_c[3][seg] * t + ang_c[2][seg]) * t + ang_c[1][seg]) * t + ang_c[0][seg]
        else:
            ox_k = ox_knots32 if is_f32 else ox_knots64
            oy_k = oy_knots32 if is_f32 else oy_knots64
            ang_k = ang_knots32 if is_f32 else ang_knots64
            if n == 2:
                ox = ox_k[0] + (ox_k[1] - ox_k[0]) * w
                oy = oy_k[0] + (oy_k[1] - oy_k[0]) * w
                ang = ang_k[0] + (ang_k[1] - ang_k[0]) * w
            else:
                assert seg is not None
                seg1 = seg + 1
                ox = ox_k[seg] + (ox_k[seg1] - ox_k[seg]) * w
                oy = oy_k[seg] + (oy_k[seg1] - oy_k[seg]) * w
                ang = ang_k[seg] + (ang_k[seg1] - ang_k[seg]) * w

        # Transform query XY into the interpolated local section frame (rotate by -ang)
        dx = qx - ox
        dy = qy - oy
        ca = np.cos(ang)
        sa = np.sin(ang)
        lx = ca * dx + sa * dy
        ly = -sa * dx + ca * dy

        if n == 2:
            d2 = (one - w) * sec_fns[0](lx, ly) + w * sec_fns[1](lx, ly)
        else:
            assert seg is not None
            d2 = np.empty(p.shape[0], dtype=p.dtype)
            for i in range(n - 1):
                idx = np.flatnonzero(seg == i)
                if idx.size == 0:
                    continue
                lxi = lx[idx]
                lyi = ly[idx]
                wi = w[idx]
                d2[idx] = (one - wi) * sec_fns[i](lxi, lyi) + wi * sec_fns[i + 1](lxi, lyi)

        d2_scaled = d2 * dt(slope_factor)
        d_z = np.abs(qz - dt(z_mid)) - dt(half_h)
        outside = np.hypot(np.maximum(d2_scaled, zero), np.maximum(d_z, zero))
        inside = np.minimum(np.maximum(d2_scaled, d_z), zero)
        return outside + inside

    cx, cy, cz = float(c64[0]), float(c64[1]), float(c64[2])
    bounds = Bounds3(
        (cx + b_x_min, cy + b_y_min, cz + z_0),
        (cx + b_x_max, cy + b_y_max, cz + z_last),
    )
    return _apply_align(SDF3(_eval, bounds), align, c64)
