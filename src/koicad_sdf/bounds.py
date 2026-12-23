from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

Vec3Tuple = tuple[float, float, float]


def _to_vec3_tuple(v: Sequence[float] | np.ndarray, *, name: str = "vector") -> Vec3Tuple:
    if isinstance(v, np.ndarray):
        if v.shape != (3,):
            raise ValueError(f"{name} must have length 3, got shape {v.shape}")
        vals = (float(v[0]), float(v[1]), float(v[2]))
    else:
        seq = tuple(v)
        if len(seq) != 3:
            raise ValueError(f"{name} must have length 3, got {len(seq)}")
        vals = (float(seq[0]), float(seq[1]), float(seq[2]))
    return vals


def _axis_index(axis: str | int) -> int:
    if isinstance(axis, int):
        if axis in (0, 1, 2):
            return axis
        raise ValueError(f"axis index must be 0, 1, or 2, got {axis}")
    key = str(axis).strip().lower()
    if key == "x":
        return 0
    if key == "y":
        return 1
    if key == "z":
        return 2
    raise ValueError(f"axis must be 'x', 'y', or 'z', got {axis!r}")


def _axis_vector(axis: str | Sequence[float] | np.ndarray) -> np.ndarray:
    if isinstance(axis, str):
        idx = _axis_index(axis)
        vec = np.zeros(3, dtype=np.float64)
        vec[idx] = 1.0
        return vec
    t = _to_vec3_tuple(axis, name="axis")
    vec = np.array(t, dtype=np.float64)
    if not np.all(np.isfinite(vec)):
        raise ValueError("axis must contain finite values")
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        raise ValueError("Rotation axis must be non-zero")
    return vec / norm


def _rodrigues_matrix(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    t = 1.0 - c
    ux, uy, uz = float(axis[0]), float(axis[1]), float(axis[2])
    return np.array(
        [
            [t * ux * ux + c, t * ux * uy - s * uz, t * ux * uz + s * uy],
            [t * ux * uy + s * uz, t * uy * uy + c, t * uy * uz - s * ux],
            [t * ux * uz - s * uy, t * uy * uz + s * ux, t * uz * uz + c],
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True, slots=True)
class Bounds3:
    """Immutable conservative 3D axis-aligned bounding box in millimeters."""

    bmin: Vec3Tuple
    bmax: Vec3Tuple

    def __post_init__(self) -> None:
        object.__setattr__(self, "bmin", _to_vec3_tuple(self.bmin, name="bmin"))
        object.__setattr__(self, "bmax", _to_vec3_tuple(self.bmax, name="bmax"))

    @property
    def x_min(self) -> float:
        return self.bmin[0]

    @property
    def x_max(self) -> float:
        return self.bmax[0]

    @property
    def y_min(self) -> float:
        return self.bmin[1]

    @property
    def y_max(self) -> float:
        return self.bmax[1]

    @property
    def z_min(self) -> float:
        return self.bmin[2]

    @property
    def z_max(self) -> float:
        return self.bmax[2]

    @property
    def size(self) -> Vec3Tuple:
        return (
            self.bmax[0] - self.bmin[0],
            self.bmax[1] - self.bmin[1],
            self.bmax[2] - self.bmin[2],
        )

    @property
    def center(self) -> Vec3Tuple:
        return (
            0.5 * (self.bmin[0] + self.bmax[0]),
            0.5 * (self.bmin[1] + self.bmax[1]),
            0.5 * (self.bmin[2] + self.bmax[2]),
        )

    @property
    def is_valid(self) -> bool:
        return (
            all(math.isfinite(v) for v in self.bmin)
            and all(math.isfinite(v) for v in self.bmax)
            and self.bmin[0] <= self.bmax[0]
            and self.bmin[1] <= self.bmax[1]
            and self.bmin[2] <= self.bmax[2]
        )


def parse_box_bounds(box: Bounds3 | Mapping[str, Any] | Sequence[Any]) -> Bounds3:
    """Parse a Bounds3, {'min': ..., 'max': ...} dict, or (bmin, bmax) pair."""
    if isinstance(box, Bounds3):
        result = box
    elif isinstance(box, Mapping):
        if "min" in box and "max" in box:
            result = Bounds3(
                _to_vec3_tuple(box["min"], name="box['min']"),
                _to_vec3_tuple(box["max"], name="box['max']"),
            )
        elif "bmin" in box and "bmax" in box:
            result = Bounds3(
                _to_vec3_tuple(box["bmin"], name="box['bmin']"),
                _to_vec3_tuple(box["bmax"], name="box['bmax']"),
            )
        else:
            raise ValueError("box mapping must contain 'min' and 'max' keys")
    elif isinstance(box, Sequence) and not isinstance(box, (str, bytes)):
        if len(box) != 2:
            raise ValueError(f"box tuple/sequence must have length 2 (bmin, bmax), got {len(box)}")
        result = Bounds3(
            _to_vec3_tuple(box[0], name="box[0]"),
            _to_vec3_tuple(box[1], name="box[1]"),
        )
    else:
        raise TypeError(
            f"box must be Bounds3, {{'min', 'max'}} dict, or (bmin, bmax) tuple, got {type(box).__name__}"
        )

    if not result.is_valid:
        raise ValueError(f"Invalid box bounds (non-finite or min > max): {result}")
    return result


def union_bounds(
    a: Bounds3 | None,
    b: Bounds3 | None,
    k: float = 0.0,
) -> Bounds3 | None:
    """Conservative union of two bounds with face-proximity smooth-union padding.

    When k > 0, each outer face (lo_i or hi_i) is only padded outward by 0.25*k
    when the other shape reaches within distance k of that face
    (abs(a_face - b_face) < k).
    """
    if a is None or b is None:
        return None
    if not a.is_valid:
        return b
    if not b.is_valid:
        return a

    kf = float(k)
    lo = [min(a.bmin[i], b.bmin[i]) for i in range(3)]
    hi = [max(a.bmax[i], b.bmax[i]) for i in range(3)]

    if kf > 0.0:
        pad = 0.25 * kf
        for i in range(3):
            if abs(a.bmin[i] - b.bmin[i]) < kf:
                lo[i] -= pad
            if abs(a.bmax[i] - b.bmax[i]) < kf:
                hi[i] += pad

    return Bounds3((lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]))


def intersect_bounds(a: Bounds3 | None, b: Bounds3 | None) -> Bounds3 | None:
    """Conservative intersection of two bounds."""
    if a is None:
        return b
    if b is None:
        return a
    lo = (
        max(a.bmin[0], b.bmin[0]),
        max(a.bmin[1], b.bmin[1]),
        max(a.bmin[2], b.bmin[2]),
    )
    hi = (
        min(a.bmax[0], b.bmax[0]),
        min(a.bmax[1], b.bmax[1]),
        min(a.bmax[2], b.bmax[2]),
    )
    return Bounds3(lo, hi)


def clip_bounds_slab(
    bounds: Bounds3 | None,
    *,
    x0: float | None = None,
    x1: float | None = None,
    y0: float | None = None,
    y1: float | None = None,
    z0: float | None = None,
    z1: float | None = None,
) -> Bounds3 | None:
    """Clip bounds tightly by intersecting with an axis-aligned slab."""
    slab_lo = (x0, y0, z0)
    slab_hi = (x1, y1, z1)
    if bounds is None:
        if all(v is not None for v in slab_lo) and all(v is not None for v in slab_hi):
            return Bounds3(
                (float(x0), float(y0), float(z0)),  # type: ignore[arg-type]
                (float(x1), float(y1), float(z1)),  # type: ignore[arg-type]
            )
        return None
    if not bounds.is_valid:
        return bounds

    lo = list(bounds.bmin)
    hi = list(bounds.bmax)
    for i in range(3):
        s_lo = slab_lo[i]
        s_hi = slab_hi[i]
        if s_lo is not None:
            lo[i] = max(lo[i], float(s_lo))
        if s_hi is not None:
            hi[i] = min(hi[i], float(s_hi))
    return Bounds3((lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]))


def diff_bounds_slab(
    bounds: Bounds3 | None,
    *,
    x0: float | None = None,
    x1: float | None = None,
    y0: float | None = None,
    y1: float | None = None,
    z0: float | None = None,
    z1: float | None = None,
) -> Bounds3 | None:
    """Clip bounds tightly when subtracting an axis-aligned slab that covers the other axes."""
    if bounds is None or not bounds.is_valid:
        return bounds

    slab_lo = (x0, y0, z0)
    slab_hi = (x1, y1, z1)
    covers = [
        (slab_lo[i] is None or float(slab_lo[i]) <= bounds.bmin[i])
        and (slab_hi[i] is None or float(slab_hi[i]) >= bounds.bmax[i])
        for i in range(3)
    ]

    if all(covers):
        return Bounds3((0.0, 0.0, 0.0), (-1.0, -1.0, -1.0))

    uncovered = [i for i in range(3) if not covers[i]]
    if len(uncovered) != 1:
        return bounds

    idx = uncovered[0]
    s_lo = None if slab_lo[idx] is None else float(slab_lo[idx])
    s_hi = None if slab_hi[idx] is None else float(slab_hi[idx])
    lo = list(bounds.bmin)
    hi = list(bounds.bmax)

    if s_lo is not None and (s_hi is None or s_hi >= bounds.bmax[idx]):
        hi[idx] = min(hi[idx], s_lo)
    elif s_hi is not None and (s_lo is None or s_lo <= bounds.bmin[idx]):
        lo[idx] = max(lo[idx], s_hi)

    return Bounds3((lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]))


def clip_bounds_axis_plane(
    bounds: Bounds3 | None,
    normal: Sequence[float] | np.ndarray,
    point: Sequence[float] | np.ndarray,
    *,
    keep_negative: bool = True,
) -> Bounds3 | None:
    """Clip bounds tightly against an axis-aligned plane (p - point) . normal <= 0.

    When keep_negative=True (intersect), keeps the negative half-space.
    When keep_negative=False (diff), keeps the positive half-space.
    Non-axis-aligned planes leave bounds unchanged (conservative).
    """
    if bounds is None or not bounds.is_valid:
        return bounds

    n = np.asarray(_to_vec3_tuple(normal, name="normal"), dtype=np.float64)
    n_len = float(np.linalg.norm(n))
    if n_len <= 1e-12:
        return bounds
    n_unit = n / n_len

    abs_n = np.abs(n_unit)
    major = int(np.argmax(abs_n))
    if abs_n[major] < 1.0 - 1e-9:
        return bounds
    for j in range(3):
        if j != major and abs_n[j] > 1e-9:
            return bounds

    pt = _to_vec3_tuple(point, name="point")
    sign = 1.0 if n_unit[major] > 0.0 else -1.0
    if not keep_negative:
        sign = -sign

    lo = list(bounds.bmin)
    hi = list(bounds.bmax)
    # Keep sign * (coord - pt[major]) <= 0
    if sign > 0.0:
        hi[major] = min(hi[major], pt[major])
    else:
        lo[major] = max(lo[major], pt[major])

    return Bounds3((lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]))


def transform_bounds_translate(
    bounds: Bounds3 | None,
    delta: Sequence[float] | np.ndarray,
) -> Bounds3 | None:
    if bounds is None:
        return None
    dx, dy, dz = _to_vec3_tuple(delta, name="delta")
    return Bounds3(
        (bounds.bmin[0] + dx, bounds.bmin[1] + dy, bounds.bmin[2] + dz),
        (bounds.bmax[0] + dx, bounds.bmax[1] + dy, bounds.bmax[2] + dz),
    )


def transform_bounds_rotate(
    bounds: Bounds3 | None,
    angle_deg: float,
    axis: str | Sequence[float] | np.ndarray = "z",
    center: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
) -> Bounds3 | None:
    if bounds is None or not bounds.is_valid:
        return bounds
    ang = float(angle_deg)
    if abs(ang) <= 1e-12:
        return bounds
    u = _axis_vector(axis)
    c = np.array(_to_vec3_tuple(center, name="center"), dtype=np.float64)
    rot_t = _rodrigues_matrix(u, math.radians(ang)).T

    x0, y0, z0 = bounds.bmin
    x1, y1, z1 = bounds.bmax
    corners = np.array(
        [
            [x0, y0, z0],
            [x0, y0, z1],
            [x0, y1, z0],
            [x0, y1, z1],
            [x1, y0, z0],
            [x1, y0, z1],
            [x1, y1, z0],
            [x1, y1, z1],
        ],
        dtype=np.float64,
    )
    rotated = (corners - c) @ rot_t + c
    lo = np.min(rotated, axis=0)
    hi = np.max(rotated, axis=0)
    return Bounds3(
        (float(lo[0]), float(lo[1]), float(lo[2])),
        (float(hi[0]), float(hi[1]), float(hi[2])),
    )


def transform_bounds_scale(
    bounds: Bounds3 | None,
    factor: float | int | Sequence[float] | np.ndarray,
    center: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
) -> Bounds3 | None:
    if bounds is None or not bounds.is_valid:
        return bounds
    if isinstance(factor, (int, float)):
        sf = float(factor)
        s = (sf, sf, sf)
    else:
        s = _to_vec3_tuple(factor, name="factor")
    c = _to_vec3_tuple(center, name="center")
    lo = [0.0, 0.0, 0.0]
    hi = [0.0, 0.0, 0.0]
    for i in range(3):
        a = c[i] + (bounds.bmin[i] - c[i]) * s[i]
        b = c[i] + (bounds.bmax[i] - c[i]) * s[i]
        lo[i] = min(a, b)
        hi[i] = max(a, b)
    return Bounds3((lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]))


def transform_bounds_mirror(
    bounds: Bounds3 | None,
    axis: str | int = "x",
    center: float = 0.0,
) -> Bounds3 | None:
    if bounds is None or not bounds.is_valid:
        return bounds
    idx = _axis_index(axis)
    c = float(center)
    extent = max(abs(bounds.bmin[idx] - c), abs(bounds.bmax[idx] - c))
    lo = list(bounds.bmin)
    hi = list(bounds.bmax)
    lo[idx] = c - extent
    hi[idx] = c + extent
    return Bounds3((lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]))


def transform_bounds_reflect(
    bounds: Bounds3 | None,
    axis: str | int = "x",
    center: float = 0.0,
) -> Bounds3 | None:
    if bounds is None or not bounds.is_valid:
        return bounds
    idx = _axis_index(axis)
    c = float(center)
    lo = list(bounds.bmin)
    hi = list(bounds.bmax)
    lo[idx] = 2.0 * c - bounds.bmax[idx]
    hi[idx] = 2.0 * c - bounds.bmin[idx]
    return Bounds3((lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]))


def transform_bounds_pad(bounds: Bounds3 | None, pad: float) -> Bounds3 | None:
    if bounds is None or not bounds.is_valid:
        return bounds
    p = float(pad)
    if p == 0.0:
        return bounds
    lo = (bounds.bmin[0] - p, bounds.bmin[1] - p, bounds.bmin[2] - p)
    hi = (bounds.bmax[0] + p, bounds.bmax[1] + p, bounds.bmax[2] + p)
    if p < 0.0 and (lo[0] > hi[0] or lo[1] > hi[1] or lo[2] > hi[2]):
        return bounds
    return Bounds3(lo, hi)


def transform_bounds_taper_z(
    bounds: Bounds3 | None,
    scale_bottom: float,
    scale_top: float,
    z0: float,
    z1: float,
) -> Bounds3 | None:
    if bounds is None or not bounds.is_valid:
        return bounds
    sb = float(scale_bottom)
    st = float(scale_top)
    s_lo = min(sb, st)
    s_hi = max(sb, st, 1.0)
    x0 = min(bounds.bmin[0] * s_lo, bounds.bmin[0] * s_hi)
    x1 = max(bounds.bmax[0] * s_lo, bounds.bmax[0] * s_hi)
    y0 = min(bounds.bmin[1] * s_lo, bounds.bmin[1] * s_hi)
    y1 = max(bounds.bmax[1] * s_lo, bounds.bmax[1] * s_hi)
    return Bounds3((x0, y0, bounds.bmin[2]), (x1, y1, bounds.bmax[2]))


def transform_bounds_twist(
    bounds: Bounds3 | None,
    deg_per_mm: float,
) -> Bounds3 | None:
    if bounds is None or not bounds.is_valid:
        return bounds
    if abs(float(deg_per_mm)) <= 1e-12:
        return bounds
    rx = max(abs(bounds.bmin[0]), abs(bounds.bmax[0]))
    ry = max(abs(bounds.bmin[1]), abs(bounds.bmax[1]))
    r = math.hypot(rx, ry)
    return Bounds3((-r, -r, bounds.bmin[2]), (r, r, bounds.bmax[2]))


def transform_bounds_bend(
    bounds: Bounds3 | None,
    angle_deg: float,
    length: float,
    axis: str = "x",
) -> Bounds3 | None:
    if bounds is None or not bounds.is_valid:
        return bounds
    ang = float(angle_deg)
    length_f = float(length)
    if abs(ang) <= 1e-6:
        return bounds
    if abs(ang) > 180.0 or length_f <= 0.0:
        return None
    idx = _axis_index(axis)
    if idx not in (0, 1):
        raise ValueError("bend axis must be 'x' or 'y'")

    theta = math.radians(ang)
    sign = 1.0 if theta > 0.0 else -1.0
    r_abs = length_f / abs(theta)

    u0, u1 = bounds.bmin[idx], bounds.bmax[idx]
    z0, z1 = bounds.bmin[2], bounds.bmax[2]

    rho0 = r_abs - sign * u0
    rho1 = r_abs - sign * u1

    if rho0 < 0.0 or rho1 < 0.0:
        rho_max = max(abs(rho0), abs(rho1))
        u_lo = sign * r_abs - rho_max
        u_hi = sign * r_abs + rho_max
        z_lo = -rho_max
        z_hi = rho_max
    else:
        rho_min = min(rho0, rho1)
        rho_max = max(rho0, rho1)
        phi0 = z0 / r_abs
        phi1 = z1 / r_abs
        if phi1 - phi0 >= 2.0 * math.pi:
            u_lo = sign * r_abs - rho_max
            u_hi = sign * r_abs + rho_max
            z_lo = -rho_max
            z_hi = rho_max
        else:
            candidates = [phi0, phi1]
            half_pi = 0.5 * math.pi
            k_start = math.floor(phi0 / half_pi) + 1
            k_end = math.ceil(phi1 / half_pi) - 1
            for k in range(k_start, k_end + 1):
                candidates.append(k * half_pi)
            c_vals = [math.cos(phi) for phi in candidates]
            s_vals = [math.sin(phi) for phi in candidates]
            c_min, c_max = min(c_vals), max(c_vals)
            s_min, s_max = min(s_vals), max(s_vals)
            u_vals = [
                sign * (r_abs - rho * c)
                for rho in (rho_min, rho_max)
                for c in (c_min, c_max)
            ]
            z_vals = [
                rho * s
                for rho in (rho_min, rho_max)
                for s in (s_min, s_max)
            ]
            u_lo, u_hi = min(u_vals), max(u_vals)
            z_lo, z_hi = min(z_vals), max(z_vals)

    lo = list(bounds.bmin)
    hi = list(bounds.bmax)
    lo[idx], hi[idx] = u_lo, u_hi
    lo[2], hi[2] = z_lo, z_hi
    return Bounds3((lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]))


def transform_bounds_circular_array(
    bounds: Bounds3 | None,
    count: int,
    center: Sequence[float] = (0.0, 0.0),
) -> Bounds3 | None:
    if bounds is None or not bounds.is_valid:
        return bounds
    if int(count) <= 1:
        return bounds
    cx, cy = float(center[0]), float(center[1])
    dx = max(abs(bounds.bmin[0] - cx), abs(bounds.bmax[0] - cx))
    dy = max(abs(bounds.bmin[1] - cy), abs(bounds.bmax[1] - cy))
    r = math.hypot(dx, dy)
    return Bounds3((cx - r, cy - r, bounds.bmin[2]), (cx + r, cy + r, bounds.bmax[2]))


def transform_bounds_repeat(
    bounds: Bounds3 | None,
    spacing: float | int | Sequence[float] | np.ndarray,
    count: int | Sequence[int | None] | None = None,
) -> Bounds3 | None:
    if bounds is None or not bounds.is_valid:
        return bounds

    if isinstance(spacing, (int, float)):
        sp = [float(spacing), float(spacing), float(spacing)]
    else:
        sp = list(_to_vec3_tuple(spacing, name="spacing"))

    if count is None:
        cnt: list[int | None] = [None, None, None]
    elif isinstance(count, int):
        cnt = [int(count), int(count), int(count)]
    else:
        cnt_list = list(count)
        if len(cnt_list) != 3:
            raise ValueError(f"count must be int or length 3, got {len(cnt_list)}")
        cnt = [None if c is None else int(c) for c in cnt_list]

    lo = list(bounds.bmin)
    hi = list(bounds.bmax)
    for i in range(3):
        si = sp[i]
        if si <= 0.0:
            continue
        ci = cnt[i]
        if ci is None or ci < 1:
            return None
        half_span = 0.5 * (ci - 1) * si
        lo[i] -= half_span
        hi[i] += half_span
    return Bounds3((lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]))
