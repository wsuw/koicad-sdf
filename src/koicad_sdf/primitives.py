from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import itertools
import math
from typing import Any, Callable, Iterator, Mapping, Sequence

import manifold3d as m3d
import numpy as np

from .bounds import (
    Bounds3,
    clip_bounds_axis_plane,
    clip_bounds_slab,
    diff_bounds_slab,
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

Vec3Like = Sequence[float] | np.ndarray
ScalarOrVec3 = float | int | Sequence[float] | np.ndarray
AlignSpec = str | Sequence[str | None] | None


class Align:
    """build123d-compatible alignment constants ('min', 'center', 'max')."""

    MIN: str = "min"
    CENTER: str = "center"
    MAX: str = "max"


def _normalize_align(align: AlignSpec) -> tuple[str | None, str | None, str | None] | None:
    if align is None:
        return None
    if isinstance(align, str):
        a = align.strip().lower()
        return (a, a, a)
    seq = tuple(align)
    if len(seq) != 3:
        raise ValueError(f"align must be a string or 3-tuple of ('min'|'center'|'max'|None), got {align!r}")
    return (
        None if seq[0] is None else str(seq[0]).strip().lower(),
        None if seq[1] is None else str(seq[1]).strip().lower(),
        None if seq[2] is None else str(seq[2]).strip().lower(),
    )


def _apply_align(shape: SDF3, align: AlignSpec, to: Vec3Like) -> SDF3:
    norm = _normalize_align(align)
    if norm is None:
        return shape
    return shape.align(x=norm[0], y=norm[1], z=norm[2], to=to)


_SIDE_MAP: dict[str, tuple[int, int]] = {
    "+x": (0, 1),
    "x+": (0, 1),
    "right": (0, 1),
    "-x": (0, -1),
    "x-": (0, -1),
    "left": (0, -1),
    "+y": (1, 1),
    "y+": (1, 1),
    "back": (1, 1),
    "-y": (1, -1),
    "y-": (1, -1),
    "front": (1, -1),
    "+z": (2, 1),
    "z+": (2, 1),
    "top": (2, 1),
    "-z": (2, -1),
    "z-": (2, -1),
    "bottom": (2, -1),
}


def _parse_side(side: str) -> tuple[int, int]:
    key = str(side).strip().lower()
    if key not in _SIDE_MAP:
        raise ValueError(
            f"side must be one of '+x','-x','+y','-y','+z','-z','top','bottom','left','right','front','back', got {side!r}"
        )
    return _SIDE_MAP[key]


def _as_vec3(v: Vec3Like, *, name: str = "vector") -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"{name} must have length 3, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain finite values")
    return arr


def _as_size3(v: ScalarOrVec3, *, name: str = "size") -> np.ndarray:
    if isinstance(v, (int, float)):
        s = float(v)
        arr = np.array([s, s, s], dtype=np.float64)
    else:
        arr = _as_vec3(v, name=name)
    if np.any(arr <= 0.0):
        raise ValueError(f"{name} must be strictly positive, got {arr.tolist()}")
    return arr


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


def _axis_vector(axis: str | Vec3Like) -> np.ndarray:
    if isinstance(axis, str):
        idx = _axis_index(axis)
        vec = np.zeros(3, dtype=np.float64)
        vec[idx] = 1.0
        return vec
    vec = _as_vec3(axis, name="axis")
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


def _smin(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    if k <= 0.0:
        return np.minimum(a, b)
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * (0.25 * k)


def _smax(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    if k <= 0.0:
        return np.maximum(a, b)
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.maximum(a, b) + h * h * (0.25 * k)


def _apply_axis_clip(
    bounds: Bounds3 | None,
    axis_clip: tuple[Any, ...] | None,
    *,
    mode: str,
) -> Bounds3 | None:
    if axis_clip is None:
        return bounds
    kind = axis_clip[0]
    if kind == "slab":
        x0, x1, y0, y1, z0, z1 = axis_clip[1]
        if mode == "intersect":
            return clip_bounds_slab(bounds, x0=x0, x1=x1, y0=y0, y1=y1, z0=z0, z1=z1)
        return diff_bounds_slab(bounds, x0=x0, x1=x1, y0=y0, y1=y1, z0=z0, z1=z1)
    if kind == "plane":
        normal, point = axis_clip[1], axis_clip[2]
        return clip_bounds_axis_plane(
            bounds,
            normal,
            point,
            keep_negative=(mode == "intersect"),
        )
    return bounds


def _translate_axis_clip(
    axis_clip: tuple[Any, ...] | None,
    delta: np.ndarray,
) -> tuple[Any, ...] | None:
    if axis_clip is None:
        return None
    dx, dy, dz = float(delta[0]), float(delta[1]), float(delta[2])
    kind = axis_clip[0]
    if kind == "slab":
        x0, x1, y0, y1, z0, z1 = axis_clip[1]
        return (
            "slab",
            (
                None if x0 is None else x0 + dx,
                None if x1 is None else x1 + dx,
                None if y0 is None else y0 + dy,
                None if y1 is None else y1 + dy,
                None if z0 is None else z0 + dz,
                None if z1 is None else z1 + dz,
            ),
        )
    if kind == "plane":
        normal, point = axis_clip[1], axis_clip[2]
        return (
            "plane",
            normal,
            (point[0] + dx, point[1] + dy, point[2] + dz),
        )
    return None


def _rotate_axis_clip(
    axis_clip: tuple[Any, ...] | None,
    rot_mat: np.ndarray,
    center: np.ndarray,
) -> tuple[Any, ...] | None:
    if axis_clip is None:
        return None
    if axis_clip[0] == "plane":
        normal = np.array(axis_clip[1], dtype=np.float64)
        point = np.array(axis_clip[2], dtype=np.float64)
        new_n = rot_mat @ normal
        new_pt = rot_mat @ (point - center) + center
        return (
            "plane",
            (float(new_n[0]), float(new_n[1]), float(new_n[2])),
            (float(new_pt[0]), float(new_pt[1]), float(new_pt[2])),
        )
    return None


def _reflect_axis_clip(
    axis_clip: tuple[Any, ...] | None,
    idx: int,
    center: float,
) -> tuple[Any, ...] | None:
    if axis_clip is None:
        return None
    kind = axis_clip[0]
    if kind == "slab":
        vals = list(axis_clip[1])
        lo = vals[2 * idx]
        hi = vals[2 * idx + 1]
        vals[2 * idx] = None if hi is None else 2.0 * center - hi
        vals[2 * idx + 1] = None if lo is None else 2.0 * center - lo
        return ("slab", tuple(vals))
    if kind == "plane":
        normal = list(axis_clip[1])
        point = list(axis_clip[2])
        normal[idx] = -normal[idx]
        point[idx] = 2.0 * center - point[idx]
        return ("plane", tuple(normal), tuple(point))
    return None


_EVAL_MEMO: ContextVar[dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] | None] = (
    ContextVar("_koicad_sdf_eval_memo", default=None)
)
_NEXT_NODE_ID = itertools.count(1)


@contextmanager
def eval_memo_context() -> Iterator[None]:
    """Enable per-call DAG subexpression memoization for shared SDF3 graphs."""
    token = _EVAL_MEMO.set({})
    try:
        yield
    finally:
        _EVAL_MEMO.reset(token)


def _exceeds_polar_sector(
    bounds: Bounds3 | None,
    n: int,
    cx: float,
    cy: float,
) -> bool:
    """Return True if *bounds* extends outside the fundamental polar fold wedge [-pi/n, +pi/n]."""
    if bounds is None or not bounds.is_valid:
        return False
    half_sector = math.pi / n
    if bounds.x_min < cx - 1e-9:
        return True
    if n >= 3 and bounds.x_min <= cx + 1e-9 and (
        bounds.y_min < cy - 1e-9 or bounds.y_max > cy + 1e-9
    ):
        return True
    for x in (bounds.x_min, bounds.x_max):
        for y in (bounds.y_min, bounds.y_max):
            dx = x - cx
            dy = y - cy
            if math.hypot(dx, dy) <= 1e-9:
                continue
            if abs(math.atan2(dy, dx)) > half_sector - 1e-6:
                return True
    return False


class SDF3:
    """Vectorized 3D Signed Distance Field in millimeters (+Z up, negative inside)."""

    __slots__ = ("_fn", "_bounds", "_axis_clip", "_exact_trim")

    def __init__(
        self,
        fn: Callable[[np.ndarray], np.ndarray],
        bounds: Bounds3 | None = None,
        *,
        _axis_clip: tuple[Any, ...] | None = None,
        _exact_trim: tuple[Any, ...] | None = None,
    ) -> None:
        node_id = next(_NEXT_NODE_ID)

        def _memoized(p: np.ndarray) -> np.ndarray:
            memo = _EVAL_MEMO.get()
            if memo is None:
                return fn(p)
            key = (node_id, id(p))
            hit = memo.get(key)
            if hit is not None and hit[0] is p:
                return hit[1]
            res = fn(p)
            memo[key] = (p, res)
            return res

        self._fn = _memoized
        self._bounds = bounds
        self._axis_clip = _axis_clip
        self._exact_trim = _exact_trim

    def __call__(self, pts: np.ndarray) -> np.ndarray:
        arr = np.asarray(pts)
        if arr.dtype != np.float32:
            arr = np.asarray(arr, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError(f"Expected pts of shape (M, 3), got {arr.shape}")
        return np.asarray(self._fn(arr), dtype=arr.dtype)

    # --- Bounds Inspection Properties ---

    def _require_bounds(self, op_name: str) -> Bounds3:
        if self._bounds is None:
            raise ValueError(
                f"Cannot {op_name} on an unbounded SDF3 (bounds is None); "
                "clip or intersect with a bounded shape first."
            )
        if not self._bounds.is_valid:
            raise ValueError(
                f"Cannot {op_name} on an SDF3 with empty or invalid bounds: {self._bounds}"
            )
        return self._bounds

    @property
    def bounds(self) -> Bounds3 | None:
        return self._bounds

    @property
    def size(self) -> tuple[float, float, float]:
        return self._require_bounds("read size").size

    @property
    def center(self) -> tuple[float, float, float]:
        return self._require_bounds("read center").center

    @property
    def x_min(self) -> float:
        return self._require_bounds("read x_min").x_min

    @property
    def x_max(self) -> float:
        return self._require_bounds("read x_max").x_max

    @property
    def y_min(self) -> float:
        return self._require_bounds("read y_min").y_min

    @property
    def y_max(self) -> float:
        return self._require_bounds("read y_max").y_max

    @property
    def z_min(self) -> float:
        return self._require_bounds("read z_min").z_min

    @property
    def z_max(self) -> float:
        return self._require_bounds("read z_max").z_max

    def face_center(self, side: str) -> tuple[float, float, float]:
        """Return the (x, y, z) center of one bounding face ('top','bottom','+x','-x','+y','-y',...)."""
        b = self._require_bounds("read face_center")
        axis_idx, sign = _parse_side(side)
        c = list(b.center)
        c[axis_idx] = b.bmax[axis_idx] if sign > 0 else b.bmin[axis_idx]
        return (float(c[0]), float(c[1]), float(c[2]))

    # --- Declarative Spatial Layout ---

    def move(
        self,
        dx: float | Vec3Like,
        dy: float = 0.0,
        dz: float = 0.0,
    ) -> SDF3:
        """Translate by (dx, dy, dz) or a 3-vector delta."""
        if isinstance(dx, (int, float)) and not isinstance(dx, bool):
            return self.translate((float(dx), float(dy), float(dz)))
        return self.translate(dx)

    def at(
        self,
        x: float | Vec3Like,
        y: float = 0.0,
        z: float = 0.0,
    ) -> SDF3:
        """Move this bounded shape so its bounding-box center lands at (x, y, z)."""
        if isinstance(x, (int, float)) and not isinstance(x, bool):
            target = (float(x), float(y), float(z))
        else:
            t = _as_vec3(x, name="target")
            target = (float(t[0]), float(t[1]), float(t[2]))
        return self.align(x="center", y="center", z="center", to=target)

    def rx(self, angle_deg: float, center: Vec3Like = (0.0, 0.0, 0.0)) -> SDF3:
        return self.rotate(angle_deg, axis="x", center=center)

    def ry(self, angle_deg: float, center: Vec3Like = (0.0, 0.0, 0.0)) -> SDF3:
        return self.rotate(angle_deg, axis="y", center=center)

    def rz(self, angle_deg: float, center: Vec3Like = (0.0, 0.0, 0.0)) -> SDF3:
        return self.rotate(angle_deg, axis="z", center=center)

    def attach_to(
        self,
        target: SDF3,
        side: str = "+z",
        *,
        overlap: float = 0.0,
        align: str | None = "center",
    ) -> SDF3:
        """Attach this shape flush against one face of *target* with optional overlap."""
        b = self._require_bounds("attach_to")
        if not isinstance(target, SDF3):
            raise TypeError(f"attach_to target must be SDF3, got {type(target).__name__}")
        tb = target._require_bounds("attach_to target")
        axis_idx, sign = _parse_side(side)
        ov = float(overlap)
        if not math.isfinite(ov):
            raise ValueError(f"attach_to overlap must be finite, got {overlap!r}")

        modes: list[str | None] = [None, None, None]
        to_pt = list(tb.center)

        if align is not None:
            al = str(align).strip().lower()
            if al not in ("min", "center", "max"):
                raise ValueError(f"attach_to align must be 'min', 'center', 'max', or None, got {align!r}")
            for i in range(3):
                if i != axis_idx:
                    modes[i] = al
                    if al == "min":
                        to_pt[i] = tb.bmin[i]
                    elif al == "max":
                        to_pt[i] = tb.bmax[i]
                    else:
                        to_pt[i] = tb.center[i]

        if sign > 0:
            modes[axis_idx] = "min"
            to_pt[axis_idx] = tb.bmax[axis_idx] - ov
        else:
            modes[axis_idx] = "max"
            to_pt[axis_idx] = tb.bmin[axis_idx] + ov

        # Ensure bounds validity check is satisfied
        _ = b
        return self.align(x=modes[0], y=modes[1], z=modes[2], to=(to_pt[0], to_pt[1], to_pt[2]))

    def clip(
        self,
        *,
        x_min: float | None = None,
        x_max: float | None = None,
        y_min: float | None = None,
        y_max: float | None = None,
        z_min: float | None = None,
        z_max: float | None = None,
        k: float = 0.0,
    ) -> SDF3:
        """Clip this shape to an axis-aligned half-space or slab without plane-normal sign guesswork."""
        kf = float(k)
        cutter = slab(x0=x_min, x1=x_max, y0=y_min, y1=y_max, z0=z_min, z1=z_max)
        clipped = self.intersect(cutter, k=kf)
        if kf <= 1e-12:
            pad = 6.0
            loose_cutter = slab(
                x0=None if x_min is None else float(x_min) - pad,
                x1=None if x_max is None else float(x_max) + pad,
                y0=None if y_min is None else float(y_min) - pad,
                y1=None if y_max is None else float(y_max) + pad,
                z0=None if z_min is None else float(z_min) - pad,
                z1=None if z_max is None else float(z_max) + pad,
            )
            planes: list[tuple[tuple[float, float, float], float]] = []
            if x_min is not None:
                planes.append(((1.0, 0.0, 0.0), float(x_min)))
            if x_max is not None:
                planes.append(((-1.0, 0.0, 0.0), -float(x_max)))
            if y_min is not None:
                planes.append(((0.0, 1.0, 0.0), float(y_min)))
            if y_max is not None:
                planes.append(((0.0, -1.0, 0.0), -float(y_max)))
            if z_min is not None:
                planes.append(((0.0, 0.0, 1.0), float(z_min)))
            if z_max is not None:
                planes.append(((0.0, 0.0, -1.0), -float(z_max)))
            if self._exact_trim is not None:
                prev_loose, prev_planes = self._exact_trim
                loose_base = prev_loose.intersect(loose_cutter, k=0.0)
                all_planes = prev_planes + tuple(planes)
            else:
                loose_base = self.intersect(loose_cutter, k=0.0)
                all_planes = tuple(planes)
            clipped._exact_trim = (loose_base, all_planes)
        return clipped

    def flat_bottom(self, z: float = 0.0, *, k: float = 0.0) -> SDF3:
        """Trim everything below Z = *z* to create a flat bottom seating plane."""
        return self.clip(z_min=float(z), k=float(k))

    def flat_top(self, z: float, *, k: float = 0.0) -> SDF3:
        """Trim everything above Z = *z* to create a flat top plane."""
        return self.clip(z_max=float(z), k=float(k))

    def round_edges(self, radius: float) -> SDF3:
        """Size-preserving morphological edge rounding (dilate then fit back to original bounds)."""
        b = self._require_bounds("round_edges")
        r = float(radius)
        if not math.isfinite(r) or r < 0.0:
            raise ValueError(f"round_edges radius must be finite and non-negative, got {radius!r}")
        if r <= 1e-12:
            return self
        return self.dilate(r).fit_box(b, keep_aspect=False, anchor_z="center")

    def hollow(
        self,
        wall: float,
        *,
        open_top: bool = True,
        open_bottom: bool = False,
        bottom_thickness: float | None = None,
        top_thickness: float | None = None,
        k: float = 0.0,
    ) -> SDF3:
        """Hollow a bounded solid inward by *wall* mm while preserving exact outer dimensions.

        Supports open-top vessels (vases, bowls), open-both-ends sleeves/shades, and
        explicit bottom/top floor thicknesses without manually writing an inner contour.
        """
        b = self._require_bounds("hollow")
        w = float(wall)
        if not math.isfinite(w) or w <= 0.0:
            raise ValueError(f"hollow wall thickness must be finite and positive, got {wall!r}")
        kf = float(k)
        if not math.isfinite(kf) or kf < 0.0:
            raise ValueError(f"hollow k must be finite and non-negative, got {k!r}")

        cavity = self.erode(w)
        if open_top:
            top_plug = (
                self.erode(w)
                .translate((0.0, 0.0, w * 1.5))
                .intersect(slab(z0=b.z_max - 2.0 * w))
            )
            cavity = cavity.union(top_plug, k=0.0)
        elif top_thickness is not None:
            tt = float(top_thickness)
            if not math.isfinite(tt) or tt < 0.0:
                raise ValueError(f"top_thickness must be finite and non-negative, got {top_thickness!r}")
            cavity = cavity.intersect(slab(z1=b.z_max - tt))

        if open_bottom:
            bot_plug = (
                self.erode(w)
                .translate((0.0, 0.0, -w * 1.5))
                .intersect(slab(z1=b.z_min + 2.0 * w))
            )
            cavity = cavity.union(bot_plug, k=0.0)
        elif bottom_thickness is not None:
            bt = float(bottom_thickness)
            if not math.isfinite(bt) or bt < 0.0:
                raise ValueError(f"bottom_thickness must be finite and non-negative, got {bottom_thickness!r}")
            cavity = cavity.intersect(slab(z0=b.z_min + bt))

        return self.diff(cavity, k=kf)

    def perforate(
        self,
        pattern: SDF3,
        *,
        x: tuple[float, float] | None = None,
        y: tuple[float, float] | None = None,
        z: tuple[float, float] | None = None,
        k: float = 2.0,
        overlap: float = 2.0,
    ) -> SDF3:
        """Replace a bounded axis window of this shape with *pattern* (e.g. gyroid), keeping solid rims."""
        if not isinstance(pattern, SDF3):
            raise TypeError(f"perforate pattern must be SDF3, got {type(pattern).__name__}")
        kf = float(k)
        ov = float(overlap)
        if not math.isfinite(kf) or kf < 0.0:
            raise ValueError(f"perforate k must be finite and >= 0, got {k!r}")
        if not math.isfinite(ov) or ov < 0.0:
            raise ValueError(f"perforate overlap must be finite and >= 0, got {overlap!r}")

        def _parse_range(rng: tuple[float, float] | None, name: str) -> tuple[float | None, float | None]:
            if rng is None:
                return (None, None)
            vals = tuple(float(v) for v in rng)
            if len(vals) != 2 or not (math.isfinite(vals[0]) and math.isfinite(vals[1])):
                raise ValueError(f"perforate {name} must be a (min, max) pair of finite numbers, got {rng!r}")
            if vals[1] <= vals[0]:
                raise ValueError(f"perforate {name} max must be > min, got {rng!r}")
            return vals

        x0, x1 = _parse_range(x, "x")
        y0, y1 = _parse_range(y, "y")
        z0, z1 = _parse_range(z, "z")
        if x0 is None and y0 is None and z0 is None:
            return self.intersect(pattern, k=kf)

        window = slab(x0=x0, x1=x1, y0=y0, y1=y1, z0=z0, z1=z1)
        window_pad = slab(
            x0=None if x0 is None else x0 - ov,
            x1=None if x1 is None else x1 + ov,
            y0=None if y0 is None else y0 - ov,
            y1=None if y1 is None else y1 + ov,
            z0=None if z0 is None else z0 - ov,
            z1=None if z1 is None else z1 + ov,
        )
        solid_rims = self.diff(window, k=kf)
        lattice_band = self.intersect(window_pad, k=kf).intersect(pattern, k=kf)
        return solid_rims.union(lattice_band, k=kf)

    def align(
        self,
        x: str | None = None,
        y: str | None = None,
        z: str | None = None,
        to: Vec3Like = (0.0, 0.0, 0.0),
    ) -> SDF3:
        b = self._require_bounds("align")
        target = _as_vec3(to, name="to")
        delta = [0.0, 0.0, 0.0]
        for idx, mode in ((0, x), (1, y), (2, z)):
            if mode is None:
                continue
            key = str(mode).strip().lower()
            if key == "min":
                delta[idx] = float(target[idx]) - b.bmin[idx]
            elif key == "center":
                delta[idx] = float(target[idx]) - b.center[idx]
            elif key == "max":
                delta[idx] = float(target[idx]) - b.bmax[idx]
            else:
                raise ValueError(
                    f"align mode must be 'min', 'center', or 'max', got {mode!r}"
                )
        if delta[0] == 0.0 and delta[1] == 0.0 and delta[2] == 0.0:
            return self
        return self.translate(delta)

    def center_xy(self, x: float = 0.0, y: float = 0.0) -> SDF3:
        return self.align(x="center", y="center", to=(float(x), float(y), 0.0))

    def sit_on(self, target: SDF3 | float | int, *, overlap: float = 0.0) -> SDF3:
        b = self._require_bounds("sit_on")
        if isinstance(target, SDF3):
            tb = target._require_bounds("sit_on target")
            target_z = tb.z_max
        else:
            target_z = float(target)
            if not math.isfinite(target_z):
                raise ValueError(f"sit_on target Z must be finite, got {target!r}")
        ov = float(overlap)
        if not math.isfinite(ov):
            raise ValueError(f"sit_on overlap must be finite, got {overlap!r}")
        dz = (target_z - ov) - b.z_min
        if abs(dz) <= 1e-12:
            return self
        return self.translate((0.0, 0.0, dz))

    def fit_box(
        self,
        box: Bounds3 | Mapping[str, Any] | Sequence[Any],
        *,
        margin: float = 0.0,
        keep_aspect: bool = True,
        anchor_z: str = "min",
    ) -> SDF3:
        b = self._require_bounds("fit_box")
        target = parse_box_bounds(box)
        m = float(margin)
        if not math.isfinite(m) or m < 0.0:
            raise ValueError(f"fit_box margin must be finite and non-negative, got {margin!r}")

        inner = Bounds3(
            (target.bmin[0] + m, target.bmin[1] + m, target.bmin[2] + m),
            (target.bmax[0] - m, target.bmax[1] - m, target.bmax[2] - m),
        )
        inner_size = inner.size
        if inner_size[0] <= 0.0 or inner_size[1] <= 0.0 or inner_size[2] <= 0.0:
            raise ValueError(
                f"Target box {target} is too small for margin={m}"
            )

        cur_size = b.size
        if cur_size[0] <= 1e-12 or cur_size[1] <= 1e-12 or cur_size[2] <= 1e-12:
            raise ValueError(
                f"Cannot fit_box an SDF3 with degenerate zero-extent bounds: {b}"
            )

        ratios = (
            inner_size[0] / cur_size[0],
            inner_size[1] / cur_size[1],
            inner_size[2] / cur_size[2],
        )
        if keep_aspect:
            s = min(ratios)
            scaled = self.scale(s, center=b.center)
        else:
            scaled = self.scale(ratios, center=b.center)

        az = str(anchor_z).strip().lower()
        if az == "min":
            z_target = inner.z_min
        elif az == "center":
            z_target = inner.center[2]
        elif az == "max":
            z_target = inner.z_max
        else:
            raise ValueError(
                f"fit_box anchor_z must be 'min', 'center', or 'max', got {anchor_z!r}"
            )

        return scaled.align(
            x="center",
            y="center",
            z=az,
            to=(inner.center[0], inner.center[1], z_target),
        )

    def tight_bounds(self, resolution: int = 24) -> Bounds3:
        b = self._require_bounds("tight_bounds")
        res = int(resolution)
        if res < 4:
            raise ValueError(f"tight_bounds resolution must be >= 4, got {res}")

        xs = np.linspace(b.bmin[0], b.bmax[0], res, dtype=np.float32)
        ys = np.linspace(b.bmin[1], b.bmax[1], res, dtype=np.float32)
        zs = np.linspace(b.bmin[2], b.bmax[2], res, dtype=np.float32)

        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)
        vals = self(pts)

        inside = vals <= 0.0
        if not np.any(inside):
            steps = np.array(
                [
                    (b.bmax[i] - b.bmin[i]) / max(res - 1, 1)
                    for i in range(3)
                ],
                dtype=np.float64,
            )
            diag = float(np.linalg.norm(steps))
            inside = vals <= diag
            if not np.any(inside):
                return b

        in_pts = pts[inside]
        raw_min = np.min(in_pts, axis=0).astype(np.float64)
        raw_max = np.max(in_pts, axis=0).astype(np.float64)
        full_step = np.array(
            [1.0 * (b.bmax[i] - b.bmin[i]) / max(res - 1, 1) for i in range(3)],
            dtype=np.float64,
        )
        lo = np.maximum(raw_min - full_step, np.array(b.bmin, dtype=np.float64))
        hi = np.minimum(raw_max + full_step, np.array(b.bmax, dtype=np.float64))
        return Bounds3(
            (float(lo[0]), float(lo[1]), float(lo[2])),
            (float(hi[0]), float(hi[1]), float(hi[2])),
        )

    # --- CSG Operators ---

    def __or__(self, other: SDF3) -> SDF3:
        return self.union(other, k=0.0)

    def __and__(self, other: SDF3) -> SDF3:
        return self.intersect(other, k=0.0)

    def __sub__(self, other: SDF3) -> SDF3:
        return self.diff(other, k=0.0)

    def union(self, other: SDF3, k: float = 0.0) -> SDF3:
        if not isinstance(other, SDF3):
            raise TypeError(f"Expected SDF3, got {type(other).__name__}")
        kf = float(k)
        f1, f2 = self._fn, other._fn

        def _eval(p: np.ndarray) -> np.ndarray:
            return _smin(f1(p), f2(p), kf)

        return SDF3(_eval, union_bounds(self._bounds, other._bounds, k=kf))

    def intersect(self, other: SDF3, k: float = 0.0) -> SDF3:
        if not isinstance(other, SDF3):
            raise TypeError(f"Expected SDF3, got {type(other).__name__}")
        kf = float(k)
        f1, f2 = self._fn, other._fn

        def _eval(p: np.ndarray) -> np.ndarray:
            return _smax(f1(p), f2(p), kf)

        new_bounds = intersect_bounds(self._bounds, other._bounds)
        if other._axis_clip is not None:
            new_bounds = _apply_axis_clip(new_bounds, other._axis_clip, mode="intersect")
        if self._axis_clip is not None:
            new_bounds = _apply_axis_clip(new_bounds, self._axis_clip, mode="intersect")
        return SDF3(_eval, new_bounds)

    def diff(self, other: SDF3, k: float = 0.0) -> SDF3:
        if not isinstance(other, SDF3):
            raise TypeError(f"Expected SDF3, got {type(other).__name__}")
        kf = float(k)
        f1, f2 = self._fn, other._fn

        def _eval(p: np.ndarray) -> np.ndarray:
            return _smax(f1(p), -f2(p), kf)

        new_bounds = self._bounds
        if other._axis_clip is not None:
            new_bounds = _apply_axis_clip(new_bounds, other._axis_clip, mode="diff")
        return SDF3(_eval, new_bounds)

    # --- Rigid Transforms ---

    def translate(self, delta: Vec3Like) -> SDF3:
        d64 = _as_vec3(delta, name="delta")
        d32 = d64.astype(np.float32)
        fn = self._fn

        def _eval(p: np.ndarray) -> np.ndarray:
            d = d32 if p.dtype == np.float32 else d64
            return fn(p - d)

        exact_trim = None
        if self._exact_trim is not None:
            prev_loose, prev_planes = self._exact_trim
            shifted_planes = tuple(
                (
                    n,
                    off
                    + n[0] * float(d64[0])
                    + n[1] * float(d64[1])
                    + n[2] * float(d64[2]),
                )
                for n, off in prev_planes
            )
            exact_trim = (prev_loose.translate(d64), shifted_planes)

        return SDF3(
            _eval,
            transform_bounds_translate(self._bounds, d64),
            _axis_clip=_translate_axis_clip(self._axis_clip, d64),
            _exact_trim=exact_trim,
        )

    def rotate(
        self,
        angle_deg: float,
        axis: str | Vec3Like = "z",
        center: Vec3Like = (0.0, 0.0, 0.0),
    ) -> SDF3:
        ang = float(angle_deg)
        if abs(ang) <= 1e-12:
            return self
        u = _axis_vector(axis)
        c64 = _as_vec3(center, name="center")
        c32 = c64.astype(np.float32)
        # Inverse rotation applied to query points
        rot_fwd = _rodrigues_matrix(u, math.radians(ang))
        rot_inv_t64 = _rodrigues_matrix(u, -math.radians(ang)).T
        rot_inv_t32 = rot_inv_t64.astype(np.float32)
        fn = self._fn

        def _eval(p: np.ndarray) -> np.ndarray:
            if p.dtype == np.float32:
                return fn((p - c32) @ rot_inv_t32 + c32)
            return fn((p - c64) @ rot_inv_t64 + c64)

        return SDF3(
            _eval,
            transform_bounds_rotate(self._bounds, ang, u, c64),
            _axis_clip=_rotate_axis_clip(self._axis_clip, rot_fwd, c64),
        )

    def scale(
        self,
        factor: ScalarOrVec3,
        center: Vec3Like = (0.0, 0.0, 0.0),
    ) -> SDF3:
        s64 = _as_size3(factor, name="factor")
        c64 = _as_vec3(center, name="center")
        c32 = c64.astype(np.float32)
        inv_s64 = 1.0 / s64
        inv_s32 = inv_s64.astype(np.float32)
        min_s = float(np.min(s64))
        fn = self._fn

        def _eval(p: np.ndarray) -> np.ndarray:
            if p.dtype == np.float32:
                return fn((p - c32) * inv_s32 + c32) * min_s
            return fn((p - c64) * inv_s64 + c64) * min_s

        exact_trim = None
        if self._exact_trim is not None:
            prev_loose, prev_planes = self._exact_trim
            scaled_planes: list[tuple[tuple[float, float, float], float]] = []
            for n, off in prev_planes:
                n_vec = np.array(n, dtype=np.float64)
                n_raw = n_vec * inv_s64
                n_norm = float(np.linalg.norm(n_raw))
                if n_norm > 1e-12:
                    n_new = n_raw / n_norm
                    off_new = (
                        float(off)
                        - float(np.dot(n_vec, c64))
                        + float(np.dot(n_raw, c64))
                    ) / n_norm
                    scaled_planes.append(
                        ((float(n_new[0]), float(n_new[1]), float(n_new[2])), float(off_new))
                    )
            if scaled_planes:
                exact_trim = (prev_loose.scale(s64, center=c64), tuple(scaled_planes))

        return SDF3(
            _eval,
            transform_bounds_scale(self._bounds, s64, c64),
            _exact_trim=exact_trim,
        )

    def mirror(self, axis: str | int = "x", center: float = 0.0) -> SDF3:
        idx = _axis_index(axis)
        c = float(center)
        fn = self._fn

        def _eval(p: np.ndarray) -> np.ndarray:
            q = p.copy()
            q[:, idx] = np.abs(q[:, idx] - c) + c
            return fn(q)

        return SDF3(_eval, transform_bounds_mirror(self._bounds, idx, c))

    def reflect(self, axis: str | int = "x", center: float = 0.0) -> SDF3:
        idx = _axis_index(axis)
        c = float(center)
        fn = self._fn

        def _eval(p: np.ndarray) -> np.ndarray:
            q = p.copy()
            q[:, idx] = 2.0 * c - q[:, idx]
            return fn(q)

        return SDF3(
            _eval,
            transform_bounds_reflect(self._bounds, idx, c),
            _axis_clip=_reflect_axis_clip(self._axis_clip, idx, c),
        )

    # --- Surface & Domain Operations ---

    def shell(self, thickness: float) -> SDF3:
        t = float(thickness)
        if t <= 0.0:
            raise ValueError(f"thickness must be positive, got {t}")
        half_t = 0.5 * t
        fn = self._fn

        def _eval(p: np.ndarray) -> np.ndarray:
            return np.abs(fn(p)) - half_t

        return SDF3(_eval, transform_bounds_pad(self._bounds, half_t))

    def dilate(self, r: float) -> SDF3:
        rf = float(r)
        fn = self._fn

        def _eval(p: np.ndarray) -> np.ndarray:
            return fn(p) - rf

        return SDF3(_eval, transform_bounds_pad(self._bounds, max(rf, 0.0)))

    def erode(self, r: float) -> SDF3:
        rf = float(r)
        fn = self._fn

        def _eval(p: np.ndarray) -> np.ndarray:
            return fn(p) + rf

        pad = -rf if rf < 0.0 else 0.0
        return SDF3(_eval, transform_bounds_pad(self._bounds, pad))

    def twist(self, deg_per_mm: float) -> SDF3:
        deg = float(deg_per_mm)
        k64 = math.radians(deg)
        k32 = np.float32(k64)
        if abs(k64) <= 1e-12:
            return self
        fn = self._fn

        def _eval(p: np.ndarray) -> np.ndarray:
            k = k32 if p.dtype == np.float32 else k64
            ang = -p[:, 2] * k
            ca = np.cos(ang)
            sa = np.sin(ang)
            q = np.empty_like(p)
            q[:, 0] = ca * p[:, 0] - sa * p[:, 1]
            q[:, 1] = sa * p[:, 0] + ca * p[:, 1]
            q[:, 2] = p[:, 2]
            return fn(q)

        return SDF3(_eval, transform_bounds_twist(self._bounds, deg))

    def bend(self, angle_deg: float, length: float, axis: str = "x") -> SDF3:
        ang = float(angle_deg)
        length_f = float(length)
        if length_f <= 0.0:
            raise ValueError(f"bend length must be positive, got {length_f}")
        if abs(ang) <= 1e-6:
            return self
        idx = _axis_index(axis)
        if idx not in (0, 1):
            raise ValueError("bend axis must be 'x' or 'y'")
        theta = math.radians(ang)
        sign = 1.0 if theta > 0.0 else -1.0
        r_abs = length_f / abs(theta)
        fn = self._fn

        def _eval(p: np.ndarray) -> np.ndarray:
            u = p[:, idx]
            z = p[:, 2]
            du = r_abs - sign * u
            phi = np.arctan2(z, du)
            rho = np.hypot(du, z)
            q = p.copy()
            q[:, idx] = sign * (r_abs - rho)
            q[:, 2] = r_abs * phi
            return fn(q)

        return SDF3(_eval, transform_bounds_bend(self._bounds, ang, length_f, axis))

    def taper_z(
        self,
        scale_bottom: float,
        scale_top: float,
        z0: float,
        z1: float,
    ) -> SDF3:
        sb = float(scale_bottom)
        st = float(scale_top)
        if sb <= 0.0 or st <= 0.0:
            raise ValueError("taper_z scales must be strictly positive")
        z0f = float(z0)
        z1f = float(z1)
        dz = z1f - z0f
        fn = self._fn

        def _eval(p: np.ndarray) -> np.ndarray:
            if abs(dz) <= 1e-12:
                s = np.full(p.shape[0], sb, dtype=p.dtype)
            else:
                t = np.clip((p[:, 2] - z0f) / dz, 0.0, 1.0)
                s = sb + (st - sb) * t
            q = p.copy()
            q[:, 0] = q[:, 0] / s
            q[:, 1] = q[:, 1] / s
            return fn(q) * np.minimum(s, 1.0)

        return SDF3(_eval, transform_bounds_taper_z(self._bounds, sb, st, z0f, z1f))

    def repeat(
        self,
        spacing: ScalarOrVec3,
        count: int | Sequence[int | None] | None = None,
    ) -> SDF3:
        if isinstance(spacing, (int, float)):
            sp = [float(spacing), float(spacing), float(spacing)]
        else:
            sp_arr = np.asarray(spacing, dtype=np.float64)
            if sp_arr.shape != (3,):
                raise ValueError(f"spacing must be scalar or length 3, got {sp_arr.shape}")
            sp = [float(sp_arr[0]), float(sp_arr[1]), float(sp_arr[2])]

        if count is None:
            cnt: list[int | None] = [None, None, None]
        elif isinstance(count, int):
            cnt = [int(count), int(count), int(count)]
        else:
            cnt_list = list(count)
            if len(cnt_list) != 3:
                raise ValueError(f"count must be int or length 3, got {len(cnt_list)}")
            cnt = [None if c is None else int(c) for c in cnt_list]

        fn = self._fn

        def _eval(p: np.ndarray) -> np.ndarray:
            q = p.copy()
            for i in range(3):
                si = sp[i]
                if si <= 0.0:
                    continue
                ci = cnt[i]
                if ci is None:
                    q[:, i] = q[:, i] - si * np.round(q[:, i] / si)
                elif ci >= 1:
                    mid = 0.5 * (ci - 1)
                    k = np.clip(np.round(q[:, i] / si + mid), 0.0, float(ci - 1))
                    q[:, i] = q[:, i] - (k - mid) * si
            return fn(q)

        return SDF3(_eval, transform_bounds_repeat(self._bounds, sp, cnt))

    def circular_array(
        self,
        count: int,
        center: Sequence[float] = (0.0, 0.0),
        *,
        start_angle: float = 0.0,
        mode: str = "auto",
        k: float = 0.0,
    ) -> SDF3:
        """Array *count* copies around Z.

        In ``mode='auto'`` (default), uses fast O(1) polar folding when the shape fits
        strictly inside ``[-pi/count, +pi/count]`` and ``k == 0``, and automatically
        switches to exact rotated union when the shape crosses a sector seam or uses
        smooth blending ``k > 0`` so geometry is never silently clipped.
        """
        n = int(count)
        if n < 1:
            raise ValueError(f"circular_array count must be >= 1, got {n}")
        cx, cy = float(center[0]), float(center[1])
        sa_deg = float(start_angle)
        kf = float(k)
        if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(sa_deg) and math.isfinite(kf)):
            raise ValueError("circular_array parameters must be finite")
        if kf < 0.0:
            raise ValueError(f"circular_array k must be >= 0, got {k!r}")

        mode_key = str(mode).strip().lower()
        if mode_key not in ("auto", "fold", "union"):
            raise ValueError(f"circular_array mode must be 'auto', 'fold', or 'union', got {mode!r}")

        if n == 1:
            return self.rotate(sa_deg, axis="z", center=(cx, cy, 0.0)) if abs(sa_deg) > 1e-12 else self

        use_union = (
            mode_key == "union"
            or kf > 0.0
            or (mode_key == "auto" and _exceeds_polar_sector(self._bounds, n, cx, cy))
        )
        if use_union:
            step_deg = 360.0 / n
            copies = [
                self.rotate(sa_deg + i * step_deg, axis="z", center=(cx, cy, 0.0))
                for i in range(n)
            ]
            return union_all(copies, k=kf)

        sector64 = 2.0 * math.pi / n
        half64 = 0.5 * sector64
        cx32, cy32 = np.float32(cx), np.float32(cy)
        sector32, half32 = np.float32(sector64), np.float32(half64)
        fn = self._fn

        def _eval(p: np.ndarray) -> np.ndarray:
            if p.dtype == np.float32:
                dx = p[:, 0] - cx32
                dy = p[:, 1] - cy32
                r = np.hypot(dx, dy)
                ang = np.arctan2(dy, dx)
                folded = np.remainder(ang + half32, sector32) - half32
                q = p.copy()
                q[:, 0] = cx32 + r * np.cos(folded)
                q[:, 1] = cy32 + r * np.sin(folded)
                return fn(q)
            dx = p[:, 0] - cx
            dy = p[:, 1] - cy
            r = np.hypot(dx, dy)
            ang = np.arctan2(dy, dx)
            folded = ((ang + half64) % sector64) - half64
            q = p.copy()
            q[:, 0] = cx + r * np.cos(folded)
            q[:, 1] = cy + r * np.sin(folded)
            return fn(q)

        folded_sdf = SDF3(_eval, transform_bounds_circular_array(self._bounds, n, (cx, cy)))
        if abs(sa_deg) > 1e-12:
            return folded_sdf.rotate(sa_deg, axis="z", center=(cx, cy, 0.0))
        return folded_sdf

    def noise(
        self,
        amplitude_mm: float = 2.0,
        freq_mm: float = 20.0,
        seed: int = 0,
    ) -> SDF3:
        amp = float(amplitude_mm)
        freq = float(freq_mm)
        if freq <= 0.0:
            raise ValueError(f"freq_mm must be positive, got {freq}")
        if abs(amp) <= 1e-12:
            return self
        rng = np.random.default_rng(int(seed))
        dirs = rng.normal(size=(3, 3))
        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
        octave_freqs = np.array([1.0, 1.73, 2.61], dtype=np.float64) * (
            2.0 * math.pi / freq
        )
        k_mat64 = (dirs * octave_freqs[:, None]).T  # (3, 3)
        k_mat32 = k_mat64.astype(np.float32)
        phases64 = rng.uniform(0.0, 2.0 * math.pi, size=(3,))
        phases32 = phases64.astype(np.float32)
        weights64 = np.array([0.55, 0.30, 0.15], dtype=np.float64) * amp
        weights32 = weights64.astype(np.float32)
        fn = self._fn

        def _eval(p: np.ndarray) -> np.ndarray:
            if p.dtype == np.float32:
                disp = np.sin(p @ k_mat32 + phases32) @ weights32
            else:
                disp = np.sin(p @ k_mat64 + phases64) @ weights64
            return fn(p) + disp

        return SDF3(_eval, transform_bounds_pad(self._bounds, abs(amp)))


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------


def sphere(
    radius: float,
    center: Vec3Like = (0.0, 0.0, 0.0),
    *,
    align: AlignSpec = None,
) -> SDF3:
    r = float(radius)
    if r <= 0.0:
        raise ValueError(f"sphere radius must be positive, got {r}")
    c64 = _as_vec3(center, name="center")
    c32 = c64.astype(np.float32)

    def _eval(p: np.ndarray) -> np.ndarray:
        c = c32 if p.dtype == np.float32 else c64
        return np.linalg.norm(p - c, axis=-1) - r

    cx, cy, cz = float(c64[0]), float(c64[1]), float(c64[2])
    shape = SDF3(_eval, Bounds3((cx - r, cy - r, cz - r), (cx + r, cy + r, cz + r)))
    return _apply_align(shape, align, c64)


def ellipsoid(
    radii: Vec3Like,
    center: Vec3Like = (0.0, 0.0, 0.0),
    *,
    align: AlignSpec = None,
) -> SDF3:
    r64 = _as_size3(radii, name="radii")
    c64 = _as_vec3(center, name="center")
    c32 = c64.astype(np.float32)
    inv_r64 = 1.0 / r64
    inv_r32 = inv_r64.astype(np.float32)
    inv_r2_64 = inv_r64 * inv_r64
    inv_r2_32 = inv_r2_64.astype(np.float32)
    min_r = float(np.min(r64))

    def _eval(p: np.ndarray) -> np.ndarray:
        if p.dtype == np.float32:
            q = p - c32
            k0 = np.linalg.norm(q * inv_r32, axis=-1)
            k1 = np.linalg.norm(q * inv_r2_32, axis=-1)
            neg_min = np.float32(-min_r)
        else:
            q = p - c64
            k0 = np.linalg.norm(q * inv_r64, axis=-1)
            k1 = np.linalg.norm(q * inv_r2_64, axis=-1)
            neg_min = np.float64(-min_r)
        return np.where(
            k0 < 1e-7,
            neg_min,
            k0 * (k0 - 1.0) / np.maximum(k1, 1e-12),
        )

    cx, cy, cz = float(c64[0]), float(c64[1]), float(c64[2])
    rx, ry, rz = float(r64[0]), float(r64[1]), float(r64[2])
    shape = SDF3(_eval, Bounds3((cx - rx, cy - ry, cz - rz), (cx + rx, cy + ry, cz + rz)))
    return _apply_align(shape, align, c64)


def box(
    size: ScalarOrVec3,
    y_or_center: float | Vec3Like | None = None,
    z: float | None = None,
    *,
    center: Vec3Like | None = None,
    align: AlignSpec = None,
) -> SDF3:
    """Create an axis-aligned box.

    Accepts ``box((sx, sy, sz))``, ``box(sx, sy, sz)``, or ``box(s)`` for a cube,
    plus optional ``center=(cx, cy, cz)`` and ``align=('center','center','min')``.
    """
    eff_size: ScalarOrVec3 = size
    eff_center: Vec3Like = (0.0, 0.0, 0.0) if center is None else center

    if y_or_center is not None:
        if (
            z is not None
            and isinstance(size, (int, float))
            and not isinstance(size, bool)
            and isinstance(y_or_center, (int, float))
            and not isinstance(y_or_center, bool)
            and isinstance(z, (int, float))
            and not isinstance(z, bool)
        ):
            eff_size = (float(size), float(y_or_center), float(z))
        elif z is None and center is None:
            eff_center = y_or_center  # type: ignore[assignment]
        else:
            raise ValueError(
                "box() accepts box(size, center=...) or box(sx, sy, sz, center=...)"
            )
    elif z is not None:
        raise ValueError("box() requires both y and z when passing separate dimensions")

    half64 = 0.5 * _as_size3(eff_size, name="size")
    half32 = half64.astype(np.float32)
    c64 = _as_vec3(eff_center, name="center")
    c32 = c64.astype(np.float32)

    def _eval(p: np.ndarray) -> np.ndarray:
        if p.dtype == np.float32:
            q = np.abs(p - c32) - half32
        else:
            q = np.abs(p - c64) - half64
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
        inside = np.minimum(np.max(q, axis=-1), 0.0)
        return outside + inside

    cx, cy, cz = float(c64[0]), float(c64[1]), float(c64[2])
    hx, hy, hz = float(half64[0]), float(half64[1]), float(half64[2])
    shape = SDF3(_eval, Bounds3((cx - hx, cy - hy, cz - hz), (cx + hx, cy + hy, cz + hz)))
    return _apply_align(shape, align, c64)


def rounded_box(
    size: ScalarOrVec3,
    radius: float,
    center: Vec3Like = (0.0, 0.0, 0.0),
    *,
    align: AlignSpec = None,
) -> SDF3:
    sz = _as_size3(size, name="size")
    r = float(radius)
    if r < 0.0:
        raise ValueError(f"rounded_box radius must be non-negative, got {r}")
    r_eff = min(r, 0.5 * float(np.min(sz)))
    half64 = 0.5 * sz - r_eff
    half32 = half64.astype(np.float32)
    c64 = _as_vec3(center, name="center")
    c32 = c64.astype(np.float32)

    def _eval(p: np.ndarray) -> np.ndarray:
        if p.dtype == np.float32:
            q = np.abs(p - c32) - half32
        else:
            q = np.abs(p - c64) - half64
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
        inside = np.minimum(np.max(q, axis=-1), 0.0)
        return outside + inside - r_eff

    cx, cy, cz = float(c64[0]), float(c64[1]), float(c64[2])
    hx, hy, hz = 0.5 * float(sz[0]), 0.5 * float(sz[1]), 0.5 * float(sz[2])
    shape = SDF3(_eval, Bounds3((cx - hx, cy - hy, cz - hz), (cx + hx, cy + hy, cz + hz)))
    return _apply_align(shape, align, c64)


def cylinder(
    radius: float,
    height: float,
    center: Vec3Like = (0.0, 0.0, 0.0),
    *,
    align: AlignSpec = None,
) -> SDF3:
    r = float(radius)
    h = float(height)
    if r <= 0.0 or h <= 0.0:
        raise ValueError(f"cylinder radius and height must be positive, got r={r}, h={h}")
    half_h = 0.5 * h
    c64 = _as_vec3(center, name="center")
    c32 = c64.astype(np.float32)

    def _eval(p: np.ndarray) -> np.ndarray:
        q = p - (c32 if p.dtype == np.float32 else c64)
        d_xy = np.hypot(q[:, 0], q[:, 1]) - r
        d_z = np.abs(q[:, 2]) - half_h
        outside = np.hypot(np.maximum(d_xy, 0.0), np.maximum(d_z, 0.0))
        inside = np.minimum(np.maximum(d_xy, d_z), 0.0)
        return outside + inside

    cx, cy, cz = float(c64[0]), float(c64[1]), float(c64[2])
    shape = SDF3(_eval, Bounds3((cx - r, cy - r, cz - half_h), (cx + r, cy + r, cz + half_h)))
    return _apply_align(shape, align, c64)


def capped_cone(
    radius_bottom: float,
    radius_top: float,
    height: float,
    center: Vec3Like = (0.0, 0.0, 0.0),
    *,
    align: AlignSpec = None,
) -> SDF3:
    r1 = float(radius_bottom)
    r2 = float(radius_top)
    h = float(height)
    if r1 < 0.0 or r2 < 0.0 or (r1 <= 0.0 and r2 <= 0.0) or h <= 0.0:
        raise ValueError(
            "capped_cone requires non-negative radii (at least one > 0) and positive height"
        )
    hh = 0.5 * h
    c64 = _as_vec3(center, name="center")
    c32 = c64.astype(np.float32)
    k2_x = r2 - r1
    k2_y = 2.0 * hh
    k2_dot = k2_x * k2_x + k2_y * k2_y

    def _eval(p: np.ndarray) -> np.ndarray:
        dtype_t = p.dtype.type
        q = p - (c32 if p.dtype == np.float32 else c64)
        qr = np.hypot(q[:, 0], q[:, 1])
        qz = q[:, 2]
        cap_r = np.where(qz < 0.0, dtype_t(r1), dtype_t(r2))
        ca_x = qr - np.minimum(qr, cap_r)
        ca_y = np.abs(qz) - hh
        t = np.clip(((r2 - qr) * k2_x + (hh - qz) * k2_y) / k2_dot, 0.0, 1.0)
        cb_x = qr - r2 + k2_x * t
        cb_y = qz - hh + k2_y * t
        s = np.where((cb_x < 0.0) & (ca_y < 0.0), dtype_t(-1.0), dtype_t(1.0))
        return s * np.sqrt(np.minimum(ca_x * ca_x + ca_y * ca_y, cb_x * cb_x + cb_y * cb_y))

    rmax = max(r1, r2)
    cx, cy, cz = float(c64[0]), float(c64[1]), float(c64[2])
    shape = SDF3(_eval, Bounds3((cx - rmax, cy - rmax, cz - hh), (cx + rmax, cy + rmax, cz + hh)))
    return _apply_align(shape, align, c64)


def capsule(a: Vec3Like, b: Vec3Like, radius: float) -> SDF3:
    pa64 = _as_vec3(a, name="a")
    pb64 = _as_vec3(b, name="b")
    r = float(radius)
    if r <= 0.0:
        raise ValueError(f"capsule radius must be positive, got {r}")
    ba64 = pb64 - pa64
    ba_dot = float(np.dot(ba64, ba64))
    if ba_dot <= 1e-12:
        return sphere(r, center=pa64)
    pa32 = pa64.astype(np.float32)
    ba32 = ba64.astype(np.float32)

    def _eval(p: np.ndarray) -> np.ndarray:
        if p.dtype == np.float32:
            pa = p - pa32
            ba = ba32
        else:
            pa = p - pa64
            ba = ba64
        h = np.clip((pa @ ba) / ba_dot, 0.0, 1.0)
        return np.linalg.norm(pa - h[:, None] * ba, axis=-1) - r

    lo = np.minimum(pa64, pb64) - r
    hi = np.maximum(pa64, pb64) + r
    return SDF3(
        _eval,
        Bounds3((float(lo[0]), float(lo[1]), float(lo[2])), (float(hi[0]), float(hi[1]), float(hi[2]))),
    )


def tapered_capsule(a: Vec3Like, b: Vec3Like, r1: float, r2: float) -> SDF3:
    pa64 = _as_vec3(a, name="a")
    pb64 = _as_vec3(b, name="b")
    r1f = float(r1)
    r2f = float(r2)
    if r1f <= 0.0 or r2f <= 0.0:
        raise ValueError(f"tapered_capsule radii must be positive, got r1={r1f}, r2={r2f}")
    ba64 = pb64 - pa64
    l2 = float(np.dot(ba64, ba64))
    if l2 <= 1e-12:
        return sphere(max(r1f, r2f), center=pa64)
    rr = r1f - r2f
    a2 = l2 - rr * rr
    if a2 <= 1e-12:
        # One end sphere completely encloses the other
        return sphere(r1f, center=pa64) if r1f >= r2f else sphere(r2f, center=pb64)
    il2 = 1.0 / l2
    sign_rr = 1.0 if rr > 0.0 else (-1.0 if rr < 0.0 else 0.0)
    rr2 = rr * rr
    pa32 = pa64.astype(np.float32)
    ba32 = ba64.astype(np.float32)

    def _eval(p: np.ndarray) -> np.ndarray:
        if p.dtype == np.float32:
            pa = p - pa32
            ba = ba32
        else:
            pa = p - pa64
            ba = ba64
        y = pa @ ba
        z = y - l2
        x_vec = pa * l2 - y[:, None] * ba
        x2 = np.sum(x_vec * x_vec, axis=-1)
        y2 = y * y * l2
        z2 = z * z * l2
        k = sign_rr * rr2 * x2
        d_top = np.sqrt(x2 + z2) * il2 - r2f
        d_bot = np.sqrt(x2 + y2) * il2 - r1f
        d_mid = (np.sqrt(np.maximum(x2 * a2 * il2, 0.0)) + y * rr) * il2 - r1f
        cond_top = np.sign(z) * a2 * z2 > k
        cond_bot = np.sign(y) * a2 * y2 < k
        return np.where(cond_top, d_top, np.where(cond_bot, d_bot, d_mid))

    lo = np.minimum(pa64 - r1f, pb64 - r2f)
    hi = np.maximum(pa64 + r1f, pb64 + r2f)
    return SDF3(
        _eval,
        Bounds3((float(lo[0]), float(lo[1]), float(lo[2])), (float(hi[0]), float(hi[1]), float(hi[2]))),
    )


def torus(
    major_radius: float,
    minor_radius: float,
    center: Vec3Like = (0.0, 0.0, 0.0),
    *,
    align: AlignSpec = None,
) -> SDF3:
    r_maj = float(major_radius)
    r_min = float(minor_radius)
    if r_maj <= 0.0 or r_min <= 0.0:
        raise ValueError("torus major_radius and minor_radius must be positive")
    c64 = _as_vec3(center, name="center")
    c32 = c64.astype(np.float32)

    def _eval(p: np.ndarray) -> np.ndarray:
        q = p - (c32 if p.dtype == np.float32 else c64)
        q_xy = np.hypot(q[:, 0], q[:, 1]) - r_maj
        return np.hypot(q_xy, q[:, 2]) - r_min

    r_xy = r_maj + r_min
    cx, cy, cz = float(c64[0]), float(c64[1]), float(c64[2])
    shape = SDF3(_eval, Bounds3((cx - r_xy, cy - r_xy, cz - r_min), (cx + r_xy, cy + r_xy, cz + r_min)))
    return _apply_align(shape, align, c64)


def plane(
    normal: Vec3Like = (0.0, 0.0, 1.0),
    point: Vec3Like = (0.0, 0.0, 0.0),
) -> SDF3:
    n = _as_vec3(normal, name="normal")
    n_len = float(np.linalg.norm(n))
    if n_len <= 1e-12:
        raise ValueError("plane normal must be non-zero")
    n_unit64 = n / n_len
    n_unit32 = n_unit64.astype(np.float32)
    pt64 = _as_vec3(point, name="point")
    pt32 = pt64.astype(np.float32)

    def _eval(p: np.ndarray) -> np.ndarray:
        if p.dtype == np.float32:
            return (p - pt32) @ n_unit32
        return (p - pt64) @ n_unit64

    clip = (
        "plane",
        (float(n_unit64[0]), float(n_unit64[1]), float(n_unit64[2])),
        (float(pt64[0]), float(pt64[1]), float(pt64[2])),
    )
    return SDF3(_eval, None, _axis_clip=clip)


def slab(
    x0: float | None = None,
    x1: float | None = None,
    y0: float | None = None,
    y1: float | None = None,
    z0: float | None = None,
    z1: float | None = None,
) -> SDF3:
    x0f = None if x0 is None else float(x0)
    x1f = None if x1 is None else float(x1)
    y0f = None if y0 is None else float(y0)
    y1f = None if y1 is None else float(y1)
    z0f = None if z0 is None else float(z0)
    z1f = None if z1 is None else float(z1)

    bounds_spec = [
        (0, x0f, x1f),
        (1, y0f, y1f),
        (2, z0f, z1f),
    ]
    active: list[tuple[int, float | None, float | None]] = [
        (idx, lo, hi)
        for idx, lo, hi in bounds_spec
        if lo is not None or hi is not None
    ]
    if not active:
        raise ValueError("slab requires at least one of x0, x1, y0, y1, z0, z1")

    def _eval(p: np.ndarray) -> np.ndarray:
        d: np.ndarray | None = None
        for idx, lo, hi in active:
            coord = p[:, idx]
            if lo is not None:
                cur = lo - coord
                d = cur if d is None else np.maximum(d, cur)
            if hi is not None:
                cur = coord - hi
                d = cur if d is None else np.maximum(d, cur)
        assert d is not None
        return d

    finite_bounds: Bounds3 | None = None
    if (
        x0f is not None
        and x1f is not None
        and y0f is not None
        and y1f is not None
        and z0f is not None
        and z1f is not None
    ):
        finite_bounds = Bounds3((x0f, y0f, z0f), (x1f, y1f, z1f))

    return SDF3(
        _eval,
        finite_bounds,
        _axis_clip=("slab", (x0f, x1f, y0f, y1f, z0f, z1f)),
    )


def _catmull_rom_eval(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    t: float,
) -> np.ndarray:
    t2 = t * t
    t3 = t2 * t
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )


def spline_tube(
    points: Sequence[Vec3Like],
    radius: float = 10.0,
    radii: Sequence[float] | None = None,
    closed: bool = False,
    smooth_k: float = 0.0,
    samples_per_seg: int = 6,
) -> SDF3:
    ctrl = np.asarray(points, dtype=np.float64)
    if ctrl.ndim != 2 or ctrl.shape[1] != 3 or ctrl.shape[0] < 2:
        raise ValueError("spline_tube requires at least 2 3D points")
    if not np.all(np.isfinite(ctrl)):
        raise ValueError("spline_tube points must be finite")

    n = ctrl.shape[0]
    if radii is None:
        r_ctrl = np.full(n, float(radius), dtype=np.float64)
    else:
        r_ctrl = np.asarray(radii, dtype=np.float64)
        if r_ctrl.shape != (n,):
            raise ValueError(
                f"spline_tube radii length ({r_ctrl.shape}) must match points ({n})"
            )
    if np.any(r_ctrl <= 0.0) or not np.all(np.isfinite(r_ctrl)):
        raise ValueError("spline_tube radii must be finite and positive")

    steps = max(1, int(samples_per_seg))
    num_segs = n if closed else (n - 1)
    sampled_pts: list[np.ndarray] = []
    sampled_r: list[float] = []

    for i in range(num_segs):
        p1 = ctrl[i]
        p2 = ctrl[(i + 1) % n]
        r1 = r_ctrl[i]
        r2 = r_ctrl[(i + 1) % n]
        if closed:
            p0 = ctrl[(i - 1) % n]
            p3 = ctrl[(i + 2) % n]
            r0 = r_ctrl[(i - 1) % n]
            r3 = r_ctrl[(i + 2) % n]
        else:
            p0 = ctrl[i - 1] if i > 0 else (2.0 * p1 - p2)
            p3 = ctrl[i + 2] if (i + 2) < n else (2.0 * p2 - p1)
            r0 = r_ctrl[i - 1] if i > 0 else (2.0 * r1 - r2)
            r3 = r_ctrl[i + 2] if (i + 2) < n else (2.0 * r2 - r1)

        for j in range(steps):
            t = j / steps
            sampled_pts.append(_catmull_rom_eval(p0, p1, p2, p3, t))
            r_val = float(_catmull_rom_eval(r0, r1, r2, r3, t))
            sampled_r.append(max(r_val, 1e-3))

    if closed:
        sampled_pts.append(sampled_pts[0])
        sampled_r.append(sampled_r[0])
    else:
        sampled_pts.append(ctrl[-1])
        sampled_r.append(float(r_ctrl[-1]))

    segs: list[SDF3] = []
    for i in range(len(sampled_pts) - 1):
        segs.append(
            tapered_capsule(
                sampled_pts[i],
                sampled_pts[i + 1],
                sampled_r[i],
                sampled_r[i + 1],
            )
        )
    return union_all(segs, k=float(smooth_k))


# ---------------------------------------------------------------------------
# TPMS Lattices (Lipschitz-normalized to true millimeter wall thickness)
# ---------------------------------------------------------------------------


def gyroid(period: float = 20.0, thickness: float = 3.0) -> SDF3:
    per = float(period)
    thick = float(thickness)
    if per <= 0.0 or thick <= 0.0:
        raise ValueError("gyroid period and thickness must be positive")
    k = 2.0 * math.pi / per
    inv_grad = 1.0 / (k * 1.15)
    half_t = 0.5 * thick

    def _eval(p: np.ndarray) -> np.ndarray:
        kx = p[:, 0] * k
        ky = p[:, 1] * k
        kz = p[:, 2] * k
        val = np.sin(kx) * np.cos(ky) + np.sin(ky) * np.cos(kz) + np.sin(kz) * np.cos(kx)
        return np.abs(val) * inv_grad - half_t

    return SDF3(_eval, None)


def schwarz_p(period: float = 20.0, thickness: float = 3.0) -> SDF3:
    per = float(period)
    thick = float(thickness)
    if per <= 0.0 or thick <= 0.0:
        raise ValueError("schwarz_p period and thickness must be positive")
    k = 2.0 * math.pi / per
    inv_grad = 1.0 / k
    half_t = 0.5 * thick

    def _eval(p: np.ndarray) -> np.ndarray:
        val = np.cos(p[:, 0] * k) + np.cos(p[:, 1] * k) + np.cos(p[:, 2] * k)
        return np.abs(val) * inv_grad - half_t

    return SDF3(_eval, None)


def diamond_tpms(period: float = 20.0, thickness: float = 3.0) -> SDF3:
    per = float(period)
    thick = float(thickness)
    if per <= 0.0 or thick <= 0.0:
        raise ValueError("diamond_tpms period and thickness must be positive")
    k = 2.0 * math.pi / per
    inv_grad = 1.0 / (k * 1.4)
    half_t = 0.5 * thick

    def _eval(p: np.ndarray) -> np.ndarray:
        kx = p[:, 0] * k
        ky = p[:, 1] * k
        kz = p[:, 2] * k
        sx, cx = np.sin(kx), np.cos(kx)
        sy, cy = np.sin(ky), np.cos(ky)
        sz, cz = np.sin(kz), np.cos(kz)
        val = sx * sy * sz + sx * cy * cz + cx * sy * cz + cx * cy * sz
        return np.abs(val) * inv_grad - half_t

    return SDF3(_eval, None)


# ---------------------------------------------------------------------------
# Smooth CSG & Layout Helpers
# ---------------------------------------------------------------------------


def smooth_union(a: SDF3, b: SDF3, k: float) -> SDF3:
    return a.union(b, k=k)


def smooth_diff(a: SDF3, b: SDF3, k: float) -> SDF3:
    return a.diff(b, k=k)


def smooth_intersect(a: SDF3, b: SDF3, k: float) -> SDF3:
    return a.intersect(b, k=k)


def union_all(shapes: Sequence[SDF3], k: float = 0.0) -> SDF3:
    items = list(shapes)
    if not items:
        raise ValueError("union_all requires at least one SDF3 shape")
    kf = float(k)
    while len(items) > 1:
        nxt: list[SDF3] = []
        for i in range(0, len(items), 2):
            if i + 1 < len(items):
                nxt.append(items[i].union(items[i + 1], k=kf))
            else:
                nxt.append(items[i])
        items = nxt
    return items[0]


def stack(
    shapes: Sequence[SDF3],
    *,
    axis: str = "z",
    overlap: float = 0.0,
    k: float = 0.0,
    start: float = 0.0,
    align_other: str | None = "center",
) -> SDF3:
    """Declaratively stack bounded SDF3 shapes along 'x', 'y', or 'z'."""
    items = list(shapes)
    if not items:
        raise ValueError("stack requires at least one SDF3 shape")
    idx = _axis_index(axis)
    side = ("+x", "+y", "+z")[idx]
    for i, shape in enumerate(items):
        if not isinstance(shape, SDF3):
            raise TypeError(f"stack item {i} must be SDF3, got {type(shape).__name__}")
        shape._require_bounds(f"stack item {i}")

    ov = float(overlap)
    kf = float(k)
    s0 = float(start)
    if not (math.isfinite(ov) and math.isfinite(kf) and math.isfinite(s0)):
        raise ValueError("stack overlap, k, and start must be finite")

    first = items[0]
    modes: list[str | None] = [None, None, None]
    to_pt = [0.0, 0.0, 0.0]
    modes[idx] = "min"
    to_pt[idx] = s0
    if align_other is not None:
        al = str(align_other).strip().lower()
        if al not in ("min", "center", "max"):
            raise ValueError(
                f"stack align_other must be 'min', 'center', 'max', or None, got {align_other!r}"
            )
        for j in range(3):
            if j != idx:
                modes[j] = al
    placed_first = first.align(x=modes[0], y=modes[1], z=modes[2], to=(to_pt[0], to_pt[1], to_pt[2]))

    placed: list[SDF3] = [placed_first]
    prev = placed_first
    for shape in items[1:]:
        cur = shape.attach_to(prev, side=side, overlap=ov, align=align_other)
        placed.append(cur)
        prev = cur

    return union_all(placed, k=kf)


def stack_z(
    shapes: Sequence[SDF3],
    *,
    overlap: float = 0.0,
    k: float = 0.0,
    z0: float = 0.0,
    center_xy: bool = True,
) -> SDF3:
    """Declaratively stack bounded SDF3 shapes bottom-to-top along +Z."""
    return stack(
        shapes,
        axis="z",
        overlap=overlap,
        k=k,
        start=z0,
        align_other="center" if center_xy else None,
    )


# ---------------------------------------------------------------------------
# build123d-Style Pos / Rot Transform Algebra & Declarative Part Builder
# ---------------------------------------------------------------------------


class Transform:
    """Composable right-to-left rigid transform (``Pos(x, y, z) * Rot(rx, ry, rz) * shape``)."""

    __slots__ = ("_ops",)

    def __init__(self, ops: Sequence[tuple[str, Any]]) -> None:
        self._ops = tuple(ops)

    def apply(self, shape: Any) -> Any:
        if isinstance(shape, SDF3):
            cur = shape
            # Apply from right to left so (Pos * Rot) * shape rotates first, then translates
            for kind, val in reversed(self._ops):
                if kind == "translate":
                    cur = cur.translate(val)
                elif kind == "rotate":
                    rx, ry, rz = val
                    if abs(rx) > 1e-12:
                        cur = cur.rotate(rx, axis="x")
                    if abs(ry) > 1e-12:
                        cur = cur.rotate(ry, axis="y")
                    if abs(rz) > 1e-12:
                        cur = cur.rotate(rz, axis="z")
            return cur
        if isinstance(shape, m3d.Manifold):
            cur_m = shape
            for kind, val in reversed(self._ops):
                if kind == "translate":
                    cur_m = cur_m.translate(val)
                elif kind == "rotate":
                    cur_m = cur_m.rotate(val)
            return cur_m
        raise TypeError(f"Transform.apply expects SDF3 or Manifold, got {type(shape).__name__}")

    def __mul__(self, other: Any) -> Any:
        if isinstance(other, Transform):
            return Transform(self._ops + other._ops)
        if isinstance(other, LocationSet):
            return LocationSet([Transform(self._ops + t._ops) for t in other._transforms])
        if isinstance(other, (SDF3, m3d.Manifold)):
            return self.apply(other)
        return NotImplemented


class LocationSet:
    """Collection of build123d-style placement transforms (``PolarLocations``, ``GridLocations``, ``Locations``)."""

    __slots__ = ("_transforms",)

    def __init__(self, transforms: Sequence[Transform]) -> None:
        self._transforms = tuple(transforms)

    @property
    def transforms(self) -> tuple[Transform, ...]:
        return self._transforms

    def __len__(self) -> int:
        return len(self._transforms)

    def __iter__(self) -> Iterator[Transform]:
        return iter(self._transforms)

    def apply(self, shape: Any, *, k: float = 0.0) -> Any:
        if not self._transforms:
            raise ValueError("Cannot apply empty LocationSet to shape")
        if isinstance(shape, SDF3):
            copies = [tf.apply(shape) for tf in self._transforms]
            return union_all(copies, k=float(k))
        if isinstance(shape, m3d.Manifold):
            copies_m = [tf.apply(shape) for tf in self._transforms]
            if len(copies_m) == 1:
                return copies_m[0]
            return m3d.Manifold.batch_boolean(copies_m, m3d.OpType.Add)
        raise TypeError(f"LocationSet expects SDF3 or Manifold, got {type(shape).__name__}")

    def __mul__(self, other: Any) -> Any:
        if isinstance(other, Transform):
            return LocationSet([Transform(t._ops + other._ops) for t in self._transforms])
        if isinstance(other, LocationSet):
            return LocationSet(
                [Transform(t1._ops + t2._ops) for t1 in self._transforms for t2 in other._transforms]
            )
        if isinstance(other, (SDF3, m3d.Manifold)):
            return self.apply(other)
        return NotImplemented


def Pos(
    x: float | Vec3Like = 0.0,
    y: float = 0.0,
    z: float = 0.0,
) -> Transform:
    """build123d-style translation transform (``Pos(10, 20, 30) * shape``)."""
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        delta = (float(x), float(y), float(z))
    else:
        v = _as_vec3(x, name="Pos")
        delta = (float(v[0]), float(v[1]), float(v[2]))
    if not all(math.isfinite(c) for c in delta):
        raise ValueError(f"Pos coordinates must be finite, got {delta}")
    return Transform((("translate", delta),))


def Rot(
    rx: float | Vec3Like = 0.0,
    ry: float = 0.0,
    rz: float = 0.0,
) -> Transform:
    """build123d-style Euler XYZ rotation transform in degrees (``Rot(0, 0, 45) * shape``)."""
    if isinstance(rx, (int, float)) and not isinstance(rx, bool):
        angles = (float(rx), float(ry), float(rz))
    else:
        v = _as_vec3(rx, name="Rot")
        angles = (float(v[0]), float(v[1]), float(v[2]))
    if not all(math.isfinite(a) for a in angles):
        raise ValueError(f"Rot angles must be finite, got {angles}")
    return Transform((("rotate", angles),))


def Locations(*items: Transform | Sequence[float]) -> LocationSet:
    """build123d-style explicit placement list (``Locations((-15, 0, 0), (15, 0, 0)) * hole``)."""
    if len(items) == 1 and isinstance(items[0], LocationSet):
        return items[0]
    tfs: list[Transform] = []
    for item in items:
        if isinstance(item, Transform):
            tfs.append(item)
        else:
            seq = tuple(float(v) for v in item)
            if len(seq) == 2:
                tfs.append(Pos(seq[0], seq[1], 0.0))
            elif len(seq) == 3:
                tfs.append(Pos(seq[0], seq[1], seq[2]))
            else:
                raise ValueError(f"Locations item must be 2D/3D point or Transform, got {item!r}")
    if not tfs:
        raise ValueError("Locations requires at least one point or Transform")
    return LocationSet(tfs)


def PolarLocations(
    radius: float,
    count: int,
    start_angle: float = 0.0,
    *,
    angle: float = 360.0,
    rotate: bool = True,
    center: Vec3Like = (0.0, 0.0, 0.0),
) -> LocationSet:
    """build123d-style polar placement pattern around +Z."""
    r = float(radius)
    n = int(count)
    sa = float(start_angle)
    ang = float(angle)
    if n < 1:
        raise ValueError(f"PolarLocations count must be >= 1, got {count}")
    if not (math.isfinite(r) and math.isfinite(sa) and math.isfinite(ang)):
        raise ValueError("PolarLocations radius, start_angle, and angle must be finite")
    c64 = _as_vec3(center, name="center")
    cx, cy, cz = float(c64[0]), float(c64[1]), float(c64[2])
    step = ang / n
    tfs: list[Transform] = []
    for i in range(n):
        deg = sa + i * step
        rad = math.radians(deg)
        p_tf = Pos(cx + r * math.cos(rad), cy + r * math.sin(rad), cz)
        tfs.append(p_tf * Rot(0.0, 0.0, deg) if rotate else p_tf)
    return LocationSet(tfs)


def GridLocations(
    x_spacing: float,
    y_spacing: float,
    x_count: int,
    y_count: int,
    *,
    z: float = 0.0,
    center: Sequence[float] = (0.0, 0.0),
    align: tuple[str, str] = (Align.CENTER, Align.CENTER),
) -> LocationSet:
    """build123d-style 2D rectangular grid placement pattern."""
    xs = float(x_spacing)
    ys = float(y_spacing)
    nx = int(x_count)
    ny = int(y_count)
    zf = float(z)
    if nx < 1 or ny < 1:
        raise ValueError(f"GridLocations counts must be >= 1, got ({x_count}, {y_count})")
    if not (math.isfinite(xs) and math.isfinite(ys) and math.isfinite(zf)):
        raise ValueError("GridLocations spacing and z must be finite")
    cx, cy = float(center[0]), float(center[1])

    def _axis_coords(spacing: float, count: int, origin: float, mode: str) -> list[float]:
        span = spacing * (count - 1)
        m = str(mode).strip().lower()
        if m == "min":
            lo = origin
        elif m == "center":
            lo = origin - 0.5 * span
        elif m == "max":
            lo = origin - span
        else:
            raise ValueError(f"GridLocations align must be 'min'|'center'|'max', got {mode!r}")
        return [lo + i * spacing for i in range(count)]

    x_coords = _axis_coords(xs, nx, cx, align[0])
    y_coords = _axis_coords(ys, ny, cy, align[1])
    tfs = [Pos(x, y, zf) for x in x_coords for y in y_coords]
    return LocationSet(tfs)


def _shape_face_center(target: Any, side: str, offset: float = 0.0) -> tuple[float, float, float]:
    axis_idx, sign = _parse_side(side)
    if isinstance(target, SDF3):
        fc = list(target.face_center(side))
    elif isinstance(target, m3d.Manifold):
        bb = target.bounding_box()
        fc = [
            0.5 * (float(bb[0]) + float(bb[3])),
            0.5 * (float(bb[1]) + float(bb[4])),
            0.5 * (float(bb[2]) + float(bb[5])),
        ]
        fc[axis_idx] = float(bb[3 + axis_idx]) if sign > 0 else float(bb[axis_idx])
    else:
        raise TypeError(f"on_face target must be SDF3 or Manifold, got {type(target).__name__}")
    fc[axis_idx] += sign * float(offset)
    return (float(fc[0]), float(fc[1]), float(fc[2]))


class Part:
    """build123d-style context manager for declarative SDF3 + exact Manifold CSG assembly.

    Supports nested placement contexts (``on_face``, ``polar``, ``grid``, ``at``) and
    seamless hybrid exact ``manifold3d.Manifold`` boolean operations.
    """

    def __init__(self, k: float = 0.0) -> None:
        kf = float(k)
        if not math.isfinite(kf) or kf < 0.0:
            raise ValueError(f"Part default smooth radius k must be finite and >= 0, got {k!r}")
        self._default_k = kf
        self._current: SDF3 | None = None
        self._mesh_current: SDF3 | None = None
        self._exact_ops: list[tuple[str, Any]] = []
        self._loc_stack: list[tuple[Transform, ...]] = []

    def __enter__(self) -> Part:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False

    @contextmanager
    def _push_locations(self, tfs: Sequence[Transform]) -> Iterator[Part]:
        self._loc_stack.append(tuple(tfs))
        try:
            yield self
        finally:
            self._loc_stack.pop()

    def locations(self, loc: Transform | LocationSet) -> Any:
        if isinstance(loc, Transform):
            return self._push_locations((loc,))
        if isinstance(loc, LocationSet):
            return self._push_locations(loc.transforms)
        raise TypeError(f"Part.locations expects Transform or LocationSet, got {type(loc).__name__}")

    def at(self, x: float | Vec3Like, y: float = 0.0, z: float = 0.0) -> Any:
        return self._push_locations((Pos(x, y, z),))

    def on_face(self, target: Any, side: str = "top", *, offset: float = 0.0) -> Any:
        pt = _shape_face_center(target, side, offset=offset)
        return self._push_locations((Pos(pt),))

    def polar(
        self,
        radius: float,
        count: int,
        start_angle: float = 0.0,
        *,
        angle: float = 360.0,
        rotate: bool = True,
    ) -> Any:
        return self._push_locations(
            PolarLocations(radius, count, start_angle, angle=angle, rotate=rotate).transforms
        )

    def grid(
        self,
        x_spacing: float,
        y_spacing: float,
        x_count: int,
        y_count: int,
        *,
        z: float = 0.0,
    ) -> Any:
        return self._push_locations(
            GridLocations(x_spacing, y_spacing, x_count, y_count, z=z).transforms
        )

    def _active_transforms(self) -> list[Transform]:
        if not self._loc_stack:
            return []
        acc: list[Transform] = [Transform(())]
        for layer in self._loc_stack:
            acc = [Transform(a._ops + b._ops) for a in acc for b in layer]
        return acc

    def _place(self, item: Any, *, k: float = 0.0) -> Any:
        tfs = self._active_transforms()
        if not tfs:
            return item
        if len(tfs) == 1:
            return tfs[0].apply(item)
        return LocationSet(tfs).apply(item, k=k)

    def add(self, shape: SDF3 | m3d.Manifold, *, k: float | None = None) -> Part:
        eff_k = self._default_k if k is None else float(k)
        if isinstance(shape, m3d.Manifold):
            self._exact_ops.append(("add", self._place(shape)))
            return self
        if not isinstance(shape, SDF3):
            raise TypeError(f"Part.add expects SDF3 or Manifold, got {type(shape).__name__}")
        placed = self._place(shape, k=eff_k)
        self._current = placed if self._current is None else self._current.union(placed, k=eff_k)
        self._mesh_current = self._current
        self._exact_ops = [op for op in self._exact_ops if op[0] != "trim_plane"]
        return self

    def sub(self, shape: SDF3 | m3d.Manifold, *, k: float | None = None) -> Part:
        eff_k = self._default_k if k is None else float(k)
        if isinstance(shape, m3d.Manifold):
            self._exact_ops.append(("sub", self._place(shape)))
            return self
        if not isinstance(shape, SDF3):
            raise TypeError(f"Part.sub expects SDF3 or Manifold, got {type(shape).__name__}")
        if self._current is None:
            raise ValueError("Cannot subtract from an empty Part; call add() first.")
        placed = self._place(shape, k=eff_k)
        self._current = self._current.diff(placed, k=eff_k)
        self._mesh_current = self._current
        self._exact_ops = [op for op in self._exact_ops if op[0] != "trim_plane"]
        return self

    cut = sub

    def intersect(self, shape: SDF3 | m3d.Manifold, *, k: float | None = None) -> Part:
        eff_k = self._default_k if k is None else float(k)
        if isinstance(shape, m3d.Manifold):
            self._exact_ops.append(("intersect", self._place(shape)))
            return self
        if not isinstance(shape, SDF3):
            raise TypeError(f"Part.intersect expects SDF3 or Manifold, got {type(shape).__name__}")
        if self._current is None:
            raise ValueError("Cannot intersect an empty Part; call add() first.")
        placed = self._place(shape, k=eff_k)
        self._current = self._current.intersect(placed, k=eff_k)
        self._mesh_current = self._current
        self._exact_ops = [op for op in self._exact_ops if op[0] != "trim_plane"]
        return self

    keep = intersect

    def clip(
        self,
        *,
        x_min: float | None = None,
        x_max: float | None = None,
        y_min: float | None = None,
        y_max: float | None = None,
        z_min: float | None = None,
        z_max: float | None = None,
        k: float = 0.0,
    ) -> Part:
        if self._current is None:
            raise ValueError("Cannot clip an empty Part; call add() first.")
        kf = float(k)
        self._current = self._current.clip(
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            z_min=z_min,
            z_max=z_max,
            k=kf,
        )
        if kf <= 1e-12:
            # Keep a 6mm loose clip on the SDF mesh base so Marching Cubes avoids
            # staircase creases right on the cut plane, then slice analytically via trim_by_plane.
            pad = 6.0
            base_for_mesh = self._mesh_current if self._mesh_current is not None else self._current
            loose_cutter = slab(
                x0=None if x_min is None else float(x_min) - pad,
                x1=None if x_max is None else float(x_max) + pad,
                y0=None if y_min is None else float(y_min) - pad,
                y1=None if y_max is None else float(y_max) + pad,
                z0=None if z_min is None else float(z_min) - pad,
                z1=None if z_max is None else float(z_max) + pad,
            )
            self._mesh_current = base_for_mesh.intersect(loose_cutter, k=0.0)
            if x_min is not None:
                self._exact_ops.append(("trim_plane", ((1.0, 0.0, 0.0), float(x_min))))
            if x_max is not None:
                self._exact_ops.append(("trim_plane", ((-1.0, 0.0, 0.0), -float(x_max))))
            if y_min is not None:
                self._exact_ops.append(("trim_plane", ((0.0, 1.0, 0.0), float(y_min))))
            if y_max is not None:
                self._exact_ops.append(("trim_plane", ((0.0, -1.0, 0.0), -float(y_max))))
            if z_min is not None:
                self._exact_ops.append(("trim_plane", ((0.0, 0.0, 1.0), float(z_min))))
            if z_max is not None:
                self._exact_ops.append(("trim_plane", ((0.0, 0.0, -1.0), -float(z_max))))
        else:
            self._mesh_current = self._current
        return self

    def flat_bottom(self, z: float = 0.0, *, k: float = 0.0) -> Part:
        """Trim everything below Z = *z* on the organic base."""
        return self.clip(z_min=float(z), k=float(k))

    def flat_top(self, z: float, *, k: float = 0.0) -> Part:
        """Trim everything above Z = *z* on the organic base."""
        return self.clip(z_max=float(z), k=float(k))

    @property
    def has_exact_ops(self) -> bool:
        return bool(self._exact_ops)

    @property
    def exact_ops(self) -> tuple[tuple[str, m3d.Manifold], ...]:
        return tuple(self._exact_ops)

    @property
    def result(self) -> SDF3:
        if self._current is None:
            raise ValueError("Part is empty; add at least one SDF3 shape before reading .result")
        return self._current

    @property
    def part(self) -> SDF3:
        return self.result

    @property
    def shape(self) -> SDF3:
        return self.result

    def to_manifold(
        self,
        bounds_min: Sequence[float] | None = None,
        bounds_max: Sequence[float] | None = None,
        *,
        resolution: int = 72,
        clip_to_box: bool = False,
        simplify_tol_mm: float = 0.05,
        max_tris: int = 40_000,
        narrow_band: bool = True,
        project_steps: int = 2,
        keep_largest_component: bool = False,
    ) -> m3d.Manifold:
        """Mesh the organic SDF3 base and apply any queued exact Manifold booleans."""
        from .mesh_engine import sdf_to_manifold

        man: m3d.Manifold | None = None
        mesh_sdf = self._mesh_current if self._mesh_current is not None else self._current
        if mesh_sdf is not None:
            man = sdf_to_manifold(
                mesh_sdf,
                bounds_min,
                bounds_max,
                resolution=resolution,
                clip_to_box=clip_to_box,
                simplify_tol_mm=simplify_tol_mm,
                max_tris=max_tris,
                narrow_band=narrow_band,
                project_steps=project_steps,
                keep_largest_component=keep_largest_component,
            )
        for op, operand in self._exact_ops:
            if op == "add":
                man = operand if man is None else (man + operand)
            elif op == "sub":
                if man is None:
                    raise ValueError("Cannot apply exact subtraction to an empty Part")
                man = man - operand
            elif op == "intersect":
                if man is None:
                    raise ValueError("Cannot apply exact intersection to an empty Part")
                man = man ^ operand
            elif op == "trim_plane":
                if man is None:
                    raise ValueError("Cannot apply trim_plane to an empty Part")
                normal, offset = operand
                man = man.trim_by_plane(normal, offset)
        if man is None:
            raise ValueError("Part is empty; add at least one SDF3 or Manifold before meshing")
        return man


def _align_manifold(
    man: m3d.Manifold,
    align: AlignSpec,
    target: tuple[float, float, float],
) -> m3d.Manifold:
    norm = _normalize_align(align)
    if norm is None:
        return man
    bb = man.bounding_box()
    bmin = (float(bb[0]), float(bb[1]), float(bb[2]))
    bmax = (float(bb[3]), float(bb[4]), float(bb[5]))
    delta = [0.0, 0.0, 0.0]
    for i, mode in enumerate(norm):
        if mode is None:
            continue
        if mode == "min":
            delta[i] = target[i] - bmin[i]
        elif mode == "center":
            delta[i] = target[i] - 0.5 * (bmin[i] + bmax[i])
        elif mode == "max":
            delta[i] = target[i] - bmax[i]
        else:
            raise ValueError(f"align mode must be 'min', 'center', or 'max', got {mode!r}")
    if delta[0] == 0.0 and delta[1] == 0.0 and delta[2] == 0.0:
        return man
    return man.translate((delta[0], delta[1], delta[2]))


def exact_box(
    size: ScalarOrVec3,
    y_or_center: float | Vec3Like | None = None,
    z: float | None = None,
    *,
    center: Vec3Like | None = None,
    align: AlignSpec = None,
) -> m3d.Manifold:
    """Create a crisp exact ``manifold3d.Manifold`` box matching ``box()`` arguments."""
    eff_size: ScalarOrVec3 = size
    eff_center: Vec3Like = (0.0, 0.0, 0.0) if center is None else center
    if y_or_center is not None:
        if (
            z is not None
            and isinstance(size, (int, float))
            and not isinstance(size, bool)
            and isinstance(y_or_center, (int, float))
            and not isinstance(y_or_center, bool)
            and isinstance(z, (int, float))
            and not isinstance(z, bool)
        ):
            eff_size = (float(size), float(y_or_center), float(z))
        elif z is None and center is None:
            eff_center = y_or_center  # type: ignore[assignment]
        else:
            raise ValueError(
                "exact_box() accepts exact_box(size, center=...) or exact_box(sx, sy, sz, center=...)"
            )
    elif z is not None:
        raise ValueError("exact_box() requires both y and z when passing separate dimensions")
    sz = _as_size3(eff_size, name="size")
    c64 = _as_vec3(eff_center, name="center")
    c = (float(c64[0]), float(c64[1]), float(c64[2]))
    man = m3d.Manifold.cube((float(sz[0]), float(sz[1]), float(sz[2])), True).translate(c)
    return _align_manifold(man, align, c)


def exact_cylinder(
    radius: float,
    height: float,
    center: Vec3Like = (0.0, 0.0, 0.0),
    *,
    align: AlignSpec = None,
    quality: int = 32,
) -> m3d.Manifold:
    """Create a crisp exact ``manifold3d.Manifold`` cylinder with ``(radius, height)`` order."""
    r = float(radius)
    h = float(height)
    if not (math.isfinite(r) and math.isfinite(h)) or r <= 0.0 or h <= 0.0:
        raise ValueError(f"exact_cylinder radius and height must be finite and positive, got r={r}, h={h}")
    q = max(3, int(quality))
    c64 = _as_vec3(center, name="center")
    c = (float(c64[0]), float(c64[1]), float(c64[2]))
    man = m3d.Manifold.cylinder(h, r, r, q, True).translate(c)
    return _align_manifold(man, align, c)


def exact_sphere(
    radius: float,
    center: Vec3Like = (0.0, 0.0, 0.0),
    *,
    align: AlignSpec = None,
    quality: int = 32,
) -> m3d.Manifold:
    """Create a crisp exact ``manifold3d.Manifold`` sphere matching ``sphere()`` arguments."""
    r = float(radius)
    if not math.isfinite(r) or r <= 0.0:
        raise ValueError(f"exact_sphere radius must be finite and positive, got {r}")
    q = max(4, int(quality))
    c64 = _as_vec3(center, name="center")
    c = (float(c64[0]), float(c64[1]), float(c64[2]))
    man = m3d.Manifold.sphere(r, q).translate(c)
    return _align_manifold(man, align, c)
