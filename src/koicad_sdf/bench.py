"""Reproducible 6-model benchmark suite for ``koicad_sdf`` v2.0."""

from __future__ import annotations

import time
from typing import Any, Callable, Mapping

import manifold3d as m3d

from ._version import __version__
from .mesh_engine import sdf_to_manifold_with_stats
from .primitives import (
    SDF3,
    capped_cone,
    cylinder,
    ellipsoid,
    gyroid,
    slab,
    spline_tube,
    stack_z,
    torus,
)
from .profiles import extrude_polygon, loft_sections, revolve

__all__ = [
    "BENCHMARK_MODELS",
    "V19_FLUTED_VASE_SCRIPT",
    "V20_FLUTED_VASE_SCRIPT",
    "format_benchmark_table",
    "run_benchmark",
]

# Verbatim v1.9 cabinet fluted vase script from KOICAD proj_5170dfa2e749/versions/v001/track_cad/model.py
V19_FLUTED_VASE_SCRIPT = """
def build(sdf, m3d, params, box):
    sx, sy, sz = box["size"]
    r_max = min(sx, sy) * 0.44
    body = sdf.capped_cone(r_max * 0.58, r_max * 0.88, sz * 0.56, center=(0.0, 0.0, sz * 0.28))
    belly = sdf.ellipsoid((r_max * 0.96, r_max * 0.96, sz * 0.30), center=(0.0, 0.0, sz * 0.46))
    neck = sdf.capped_cone(r_max * 0.56, r_max * 0.42, sz * 0.36, center=(0.0, 0.0, sz * 0.78))
    lip = sdf.torus(r_max * 0.42, max(4.5, r_max * 0.08), center=(0.0, 0.0, sz * 0.95))
    vessel = body.union(belly, k=16.0).union(neck, k=18.0).union(lip, k=6.0)
    flute = sdf.cylinder(max(4.0, r_max * 0.11), sz * 0.86, center=(r_max * 0.86, 0.0, sz * 0.48))
    ribs = flute.circular_array(10).twist(0.35)
    sculpted = vessel.union(ribs, k=5.0)
    hollow = sdf.capped_cone(r_max * 0.42, r_max * 0.32, sz * 0.88, center=(0.0, 0.0, sz * 0.58))
    final_sdf = sculpted.diff(hollow, k=3.0)
    man = sdf.to_manifold(final_sdf, box, resolution=56, clip_to_box=True)
    return man
"""

# Concise v2.0 rewrite using revolve + smooth_profile + fit_box
V20_FLUTED_VASE_SCRIPT = """
def build(sdf, m3d, params, box):
    profile = [(38.0, 0.0), (68.0, 70.0), (64.0, 145.0), (36.0, 210.0), (44.0, 248.0)]
    vessel = sdf.revolve(profile, smooth_profile=True)
    flute = sdf.cylinder(8.5, 215.0, center=(62.0, 0.0, 116.0)).circular_array(12).twist(0.45)
    ribs = flute.intersect(vessel.dilate(4.5), k=4.0)
    hollow_pts = [(0.0, 14.0), (24.0, 24.0), (48.0, 75.0), (44.0, 145.0), (22.0, 210.0), (30.0, 260.0)]
    hollow = sdf.revolve(hollow_pts, smooth_profile=True)
    vase = vessel.union(ribs, k=4.0).diff(hollow, k=2.5)
    return vase.fit_box(box, anchor_z="min") if box else vase
"""

_VASE_BOX = {
    "min": (-75.0, -75.0, 0.0),
    "max": (75.0, 75.0, 240.0),
    "size": (150.0, 150.0, 240.0),
    "center": (0.0, 0.0, 120.0),
}


def _build_v19_fluted_vase() -> tuple[
    SDF3,
    tuple[float, float, float] | None,
    tuple[float, float, float] | None,
    bool,
    Callable[[m3d.Manifold], m3d.Manifold] | None,
]:
    sx, sy, sz = _VASE_BOX["size"]
    r_max = min(sx, sy) * 0.44
    body = capped_cone(r_max * 0.58, r_max * 0.88, sz * 0.56, center=(0.0, 0.0, sz * 0.28))
    belly = ellipsoid((r_max * 0.96, r_max * 0.96, sz * 0.30), center=(0.0, 0.0, sz * 0.46))
    neck = capped_cone(r_max * 0.56, r_max * 0.42, sz * 0.36, center=(0.0, 0.0, sz * 0.78))
    lip = torus(r_max * 0.42, max(4.5, r_max * 0.08), center=(0.0, 0.0, sz * 0.95))
    vessel = body.union(belly, k=16.0).union(neck, k=18.0).union(lip, k=6.0)
    flute = cylinder(max(4.0, r_max * 0.11), sz * 0.86, center=(r_max * 0.86, 0.0, sz * 0.48))
    ribs = flute.circular_array(10).twist(0.35)
    sculpted = vessel.union(ribs, k=5.0)
    hollow = capped_cone(r_max * 0.42, r_max * 0.32, sz * 0.88, center=(0.0, 0.0, sz * 0.58))
    final_sdf = sculpted.diff(hollow, k=3.0)
    return final_sdf, _VASE_BOX["min"], _VASE_BOX["max"], True, None


def _build_v20_fluted_vase() -> tuple[
    SDF3,
    tuple[float, float, float] | None,
    tuple[float, float, float] | None,
    bool,
    Callable[[m3d.Manifold], m3d.Manifold] | None,
]:
    profile = [(38.0, 0.0), (68.0, 70.0), (64.0, 145.0), (36.0, 210.0), (44.0, 248.0)]
    vessel = revolve(profile, smooth_profile=True)
    flute = cylinder(8.5, 215.0, center=(62.0, 0.0, 116.0)).circular_array(12).twist(0.45)
    ribs = flute.intersect(vessel.dilate(4.5), k=4.0)
    hollow_pts = [(0.0, 14.0), (24.0, 24.0), (48.0, 75.0), (44.0, 145.0), (22.0, 210.0), (30.0, 260.0)]
    hollow = revolve(hollow_pts, smooth_profile=True)
    vase = vessel.union(ribs, k=4.0).diff(hollow, k=2.5).fit_box(_VASE_BOX, anchor_z="min")
    return vase, _VASE_BOX["min"], _VASE_BOX["max"], True, None


def _build_gyroid_lamp_shade() -> tuple[
    SDF3,
    tuple[float, float, float] | None,
    tuple[float, float, float] | None,
    bool,
    Callable[[m3d.Manifold], m3d.Manifold] | None,
]:
    outer = revolve([(62.0, 0.0), (74.0, 65.0), (54.0, 130.0), (40.0, 165.0)], smooth_profile=True)
    wall = outer.shell(7.0).intersect(slab(z0=0.0, z1=165.0))
    lattice = wall.intersect(gyroid(period=26.0, thickness=4.8))
    bot_ring = torus(62.0, 4.5, center=(0.0, 0.0, 4.5))
    top_ring = torus(40.0, 4.5, center=(0.0, 0.0, 160.5))
    shade = lattice.union(bot_ring, k=2.0).union(top_ring, k=2.0)
    return shade, None, None, False, None


def _build_ergonomic_lofted_shell() -> tuple[
    SDF3,
    tuple[float, float, float] | None,
    tuple[float, float, float] | None,
    bool,
    Callable[[m3d.Manifold], m3d.Manifold] | None,
]:
    shell = loft_sections(
        [
            {"z": 0.0, "rect": (140.0, 110.0), "radius": 24.0, "offset": (0.0, 0.0)},
            {"z": 55.0, "ellipse": (82.0, 56.0), "offset": (0.0, 24.0), "angle_deg": 4.0},
            {"z": 120.0, "rect": (146.0, 44.0), "radius": 18.0, "offset": (0.0, 52.0)},
            {"z": 185.0, "ellipse": (64.0, 20.0), "offset": (0.0, 66.0), "angle_deg": -4.0},
        ],
        interp="catmull_rom",
    )
    return shell, None, None, False, None


def _build_extruded_bracket_with_holes() -> tuple[
    SDF3,
    tuple[float, float, float] | None,
    tuple[float, float, float] | None,
    bool,
    Callable[[m3d.Manifold], m3d.Manifold] | None,
]:
    poly = [
        (-55.0, -30.0),
        (55.0, -30.0),
        (55.0, -4.0),
        (16.0, 4.0),
        (10.0, 45.0),
        (-28.0, 45.0),
        (-55.0, 12.0),
    ]
    bracket = extrude_polygon(poly, height=22.0, bevel=3.0).align(z="min")

    def _drill_holes(man: m3d.Manifold) -> m3d.Manifold:
        h1 = m3d.Manifold.cylinder(40.0, 5.5, 5.5, 32, True).translate((-32.0, -14.0, 11.0))
        h2 = m3d.Manifold.cylinder(40.0, 5.5, 5.5, 32, True).translate((32.0, -16.0, 11.0))
        h3 = m3d.Manifold.cylinder(40.0, 6.0, 6.0, 32, True).translate((-9.0, 26.0, 11.0))
        return man - (h1 + h2 + h3)

    return bracket, None, None, False, _drill_holes


def _build_spline_crystal_horn() -> tuple[
    SDF3,
    tuple[float, float, float] | None,
    tuple[float, float, float] | None,
    bool,
    Callable[[m3d.Manifold], m3d.Manifold] | None,
]:
    plinth = revolve([(34.0, 0.0), (30.0, 16.0), (22.0, 22.0)], smooth_profile=True)
    horn = spline_tube(
        [
            (0.0, 0.0, 0.0),
            (10.0, 6.0, 48.0),
            (-8.0, 16.0, 105.0),
            (6.0, -6.0, 155.0),
        ],
        radii=[20.0, 15.0, 10.5, 4.5],
        smooth_k=3.0,
        samples_per_seg=6,
    ).twist(0.4)
    sculpture = stack_z([plinth, horn], overlap=4.0, k=5.0, z0=0.0, center_xy=False)
    return sculpture, None, None, False, None


BENCHMARK_MODELS: tuple[
    tuple[
        str,
        int,
        Callable[
            [],
            tuple[
                SDF3,
                tuple[float, float, float] | None,
                tuple[float, float, float] | None,
                bool,
                Callable[[m3d.Manifold], m3d.Manifold] | None,
            ],
        ],
    ],
    ...,
] = (
    (
        "v19_fluted_vase_baseline",
        len([ln for ln in V19_FLUTED_VASE_SCRIPT.strip().splitlines() if ln.strip()]),
        _build_v19_fluted_vase,
    ),
    (
        "v20_fluted_vase_revolve",
        len([ln for ln in V20_FLUTED_VASE_SCRIPT.strip().splitlines() if ln.strip()]),
        _build_v20_fluted_vase,
    ),
    ("gyroid_lamp_shade", 7, _build_gyroid_lamp_shade),
    ("ergonomic_lofted_shell", 10, _build_ergonomic_lofted_shell),
    ("extruded_bracket_with_holes", 12, _build_extruded_bracket_with_holes),
    ("spline_crystal_horn", 13, _build_spline_crystal_horn),
)


def _run_single(
    shape: SDF3,
    bmin: tuple[float, float, float] | None,
    bmax: tuple[float, float, float] | None,
    clip_to_box: bool,
    post_op: Callable[[m3d.Manifold], m3d.Manifold] | None,
    *,
    resolution: int,
    narrow_band: bool,
    project_steps: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    man, stats = sdf_to_manifold_with_stats(
        shape,
        bmin,
        bmax,
        resolution=resolution,
        clip_to_box=clip_to_box,
        simplify_tol_mm=0.0,
        max_tris=0,
        narrow_band=narrow_band,
        project_steps=project_steps,
    )
    if post_op is not None:
        man = post_op(man)
    total_ms = (time.perf_counter() - t0) * 1000.0
    watertight = bool(
        man.status() == m3d.Error.NoError and man.num_tri() > 0 and man.volume() > 0.0
    )
    total_voxels = max(1, int(stats["total_voxels"]))
    eval_points = int(stats["eval_points"])
    return {
        "eval_ms": round(float(stats["eval_ms"]), 2),
        "mc_ms": round(float(stats["mc_ms"]), 2),
        "project_ms": round(float(stats["project_ms"]), 2),
        "total_ms": round(float(total_ms), 2),
        "eval_points": eval_points,
        "total_voxels": total_voxels,
        "voxel_ratio": round(eval_points / float(total_voxels), 4),
        "narrow_band_used": bool(stats["narrow_band_used"]),
        "num_vert": int(man.num_vert()),
        "num_tri": int(man.num_tri()),
        "volume_mm3": round(float(man.volume()), 2),
        "watertight": watertight,
        "mean_abs_residual_mm": round(float(stats["mean_abs_residual_mm"]), 6),
        "max_abs_residual_mm": round(float(stats["max_abs_residual_mm"]), 6),
    }


def run_benchmark(*, compare: bool = False, resolution: int = 96) -> dict[str, Any]:
    """Run the 6-model benchmark suite (optionally comparing v1 dense vs v2 narrow-band+projection)."""
    res = int(resolution)
    results: list[dict[str, Any]] = []

    total_v2_ms = 0.0
    total_v2_eval_ms = 0.0
    total_v1_ms = 0.0
    total_v1_eval_ms = 0.0
    res_ratios: list[float] = []
    all_watertight = True

    for name, script_lines, builder in BENCHMARK_MODELS:
        shape, bmin, bmax, clip_to_box, post_op = builder()
        v2_metrics = _run_single(
            shape,
            bmin,
            bmax,
            clip_to_box,
            post_op,
            resolution=res,
            narrow_band=True,
            project_steps=2,
        )
        total_v2_ms += v2_metrics["total_ms"]
        total_v2_eval_ms += v2_metrics["eval_ms"]
        all_watertight = all_watertight and v2_metrics["watertight"]

        entry: dict[str, Any] = {
            "name": name,
            "script_lines": script_lines,
            "v2": v2_metrics,
        }

        if compare:
            v1_metrics = _run_single(
                shape,
                bmin,
                bmax,
                clip_to_box,
                post_op,
                resolution=res,
                narrow_band=False,
                project_steps=0,
            )
            total_v1_ms += v1_metrics["total_ms"]
            total_v1_eval_ms += v1_metrics["eval_ms"]
            all_watertight = all_watertight and v1_metrics["watertight"]

            eval_speedup = v1_metrics["eval_ms"] / max(v2_metrics["eval_ms"], 1e-6)
            total_speedup = v1_metrics["total_ms"] / max(v2_metrics["total_ms"], 1e-6)
            mean_res_red = v1_metrics["mean_abs_residual_mm"] / max(
                v2_metrics["mean_abs_residual_mm"], 1e-9
            )
            max_res_red = v1_metrics["max_abs_residual_mm"] / max(
                v2_metrics["max_abs_residual_mm"], 1e-9
            )
            res_ratios.append(mean_res_red)

            entry["v1_dense"] = v1_metrics
            entry["speedup_eval"] = round(eval_speedup, 2)
            entry["speedup_total"] = round(total_speedup, 2)
            entry["residual_reduction_mean"] = round(mean_res_red, 2)
            entry["residual_reduction_max"] = round(max_res_red, 2)

        results.append(entry)

    summary: dict[str, Any] = {
        "model_count": len(results),
        "all_watertight": all_watertight,
        "total_v2_ms": round(total_v2_ms, 2),
        "total_v2_eval_ms": round(total_v2_eval_ms, 2),
    }
    if compare:
        summary["total_v1_dense_ms"] = round(total_v1_ms, 2)
        summary["total_v1_eval_ms"] = round(total_v1_eval_ms, 2)
        summary["overall_eval_speedup"] = round(
            total_v1_eval_ms / max(total_v2_eval_ms, 1e-6), 2
        )
        summary["overall_total_speedup"] = round(
            total_v1_ms / max(total_v2_ms, 1e-6), 2
        )
        summary["avg_mean_residual_reduction"] = round(
            sum(res_ratios) / max(len(res_ratios), 1), 2
        )

    return {
        "engine_version": __version__,
        "resolution": res,
        "compare": bool(compare),
        "models": results,
        "summary": summary,
    }


def format_benchmark_table(report: Mapping[str, Any]) -> str:
    """Format benchmark report dictionary into a compact ASCII table."""
    res = report["resolution"]
    compare = bool(report["compare"])
    lines: list[str] = [
        f"koicad-sdf v{report['engine_version']} benchmark (resolution={res}, compare={compare})",
        "",
    ]

    if compare:
        header = (
            f"{'Model':<28} {'v1_eval':>8} {'v2_eval':>8} {'EvalX':>6} "
            f"{'v1_tot':>8} {'v2_tot':>8} {'TotX':>6} {'Vox%':>6} "
            f"{'v1_res':>8} {'v2_res':>8} {'ResX':>6} {'Tris':>7} {'WT':>3}"
        )
        lines.append(header)
        lines.append("-" * len(header))
        for m in report["models"]:
            v2 = m["v2"]
            v1 = m["v1_dense"]
            lines.append(
                f"{m['name']:<28} "
                f"{v1['eval_ms']:>7.1f}ms "
                f"{v2['eval_ms']:>7.1f}ms "
                f"{m['speedup_eval']:>5.2f}x "
                f"{v1['total_ms']:>7.1f}ms "
                f"{v2['total_ms']:>7.1f}ms "
                f"{m['speedup_total']:>5.2f}x "
                f"{v2['voxel_ratio'] * 100.0:>5.1f}% "
                f"{v1['mean_abs_residual_mm']:>8.4f} "
                f"{v2['mean_abs_residual_mm']:>8.4f} "
                f"{m['residual_reduction_mean']:>5.1f}x "
                f"{v2['num_tri']:>7d} "
                f"{'OK' if v2['watertight'] else 'NO':>3}"
            )
        s = report["summary"]
        lines.append("-" * len(header))
        lines.append(
            f"Summary: all_watertight={s['all_watertight']} | "
            f"eval {s['total_v1_eval_ms']:.1f}ms -> {s['total_v2_eval_ms']:.1f}ms ({s['overall_eval_speedup']:.2f}x) | "
            f"total {s['total_v1_dense_ms']:.1f}ms -> {s['total_v2_ms']:.1f}ms ({s['overall_total_speedup']:.2f}x) | "
            f"avg mean-residual reduction {s['avg_mean_residual_reduction']:.1f}x"
        )
    else:
        header = (
            f"{'Model':<28} {'Eval':>8} {'MC':>7} {'Proj':>7} {'Total':>8} "
            f"{'Vox%':>6} {'MeanRes':>9} {'MaxRes':>9} {'Tris':>7} {'WT':>3}"
        )
        lines.append(header)
        lines.append("-" * len(header))
        for m in report["models"]:
            v2 = m["v2"]
            lines.append(
                f"{m['name']:<28} "
                f"{v2['eval_ms']:>7.1f}ms "
                f"{v2['mc_ms']:>6.1f}ms "
                f"{v2['project_ms']:>6.1f}ms "
                f"{v2['total_ms']:>7.1f}ms "
                f"{v2['voxel_ratio'] * 100.0:>5.1f}% "
                f"{v2['mean_abs_residual_mm']:>9.5f} "
                f"{v2['max_abs_residual_mm']:>9.5f} "
                f"{v2['num_tri']:>7d} "
                f"{'OK' if v2['watertight'] else 'NO':>3}"
            )
        s = report["summary"]
        lines.append("-" * len(header))
        lines.append(
            f"Summary: {s['model_count']} models | all_watertight={s['all_watertight']} | "
            f"total={s['total_v2_ms']:.1f}ms"
        )

    return "\n".join(lines)
