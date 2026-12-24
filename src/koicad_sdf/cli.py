"""Minimal stdlib CLI for ``koicad-sdf`` (``build``, ``doc``, ``bench``)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import sys
import time
from typing import Any

import manifold3d as m3d

from ._version import __version__
from .bench import format_benchmark_table, run_benchmark
from .docs import format_sdk_reference_markdown, get_sdk_reference
from .exporters import export_mesh
from .mesh_engine import OrganicMeshError
from .sandbox import (
    SdfSandboxViolationError,
    _execute_sdf_script_with_sdf,
)

__all__ = ["main"]


def _parse_box_flag(raw: str) -> dict[str, Any]:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 6:
        raise ValueError(
            f"--box must have 6 comma-separated numbers x0,y0,z0,x1,y1,z1, got {raw!r}"
        )
    vals = [float(p) for p in parts]
    bmin = (vals[0], vals[1], vals[2])
    bmax = (vals[3], vals[4], vals[5])
    size = (bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2])
    center = (
        0.5 * (bmin[0] + bmax[0]),
        0.5 * (bmin[1] + bmax[1]),
        0.5 * (bmin[2] + bmax[2]),
    )
    return {"min": bmin, "max": bmax, "size": size, "center": center}


def _cmd_build(args: argparse.Namespace) -> int:
    if args.script == "-":
        script_text = sys.stdin.read()
    else:
        script_path = Path(args.script)
        if not script_path.is_file():
            print(f"Error: script file not found: {script_path}", file=sys.stderr)
            return 1
        script_text = script_path.read_text(encoding="utf-8")

    try:
        params = json.loads(args.params)
        if not isinstance(params, dict):
            raise ValueError("--params must decode to a JSON object")
        box = _parse_box_flag(args.box) if args.box is not None else None
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    t0 = time.perf_counter()
    try:
        man, stats, organic_sdf = _execute_sdf_script_with_sdf(
            script_text,
            params=params,
            box=box,
            resolution=args.res,
            clip_to_box=bool(args.clip_to_box),
            simplify_tol_mm=float(args.simplify_tol),
            max_tris=int(args.max_tris),
            timeout_s=float(args.timeout),
            narrow_band=not bool(args.no_narrow_band),
            project_steps=int(args.project_steps),
        )
        out_path = export_mesh(man, args.out, sdf=organic_sdf)
    except (SdfSandboxViolationError, OrganicMeshError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    bb = man.bounding_box()
    summary: dict[str, Any] = {
        "ok": True,
        "out": str(out_path),
        "resolution": int(args.res),
        "total_ms": round(elapsed_ms, 2),
        "num_vert": int(man.num_vert()),
        "num_tri": int(man.num_tri()),
        "volume_mm3": round(float(man.volume()), 3),
        "bounding_box_mm": [round(float(v), 3) for v in bb],
        "watertight": bool(
            man.status() == m3d.Error.NoError and man.num_tri() > 0 and man.volume() > 0.0
        ),
        "num_components": int(stats.get("num_components", len(man.decompose()))),
        "raw_num_components": int(stats.get("raw_num_components", stats.get("num_components", 1))),
        "warnings": list(stats.get("warnings", [])),
    }
    if "mean_abs_residual_mm" in stats:
        summary["mean_abs_residual_mm"] = round(float(stats["mean_abs_residual_mm"]), 5)
        summary["max_abs_residual_mm"] = round(float(stats["max_abs_residual_mm"]), 5)
    if "narrow_band_used" in stats:
        summary["narrow_band_used"] = bool(stats["narrow_band_used"])
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_doc(args: argparse.Namespace) -> int:
    ref = get_sdk_reference()
    if args.format == "json":
        print(json.dumps(ref, indent=2))
    else:
        print(format_sdk_reference_markdown(ref), end="")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    report = run_benchmark(compare=bool(args.compare), resolution=int(args.res))
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_benchmark_table(report))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="koicad-sdf",
        description="Standalone AI-friendly semantic SDF DSL & watertight manifold3d mesh engine.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser(
        "build",
        help="Execute a sandboxed SDF script and export a watertight .glb, .stl, or .obj mesh.",
    )
    p_build.add_argument("script", help="Path to Python SDF script, or '-' to read from stdin.")
    p_build.add_argument("--out", required=True, help="Output mesh path (.glb, .stl, or .obj).")
    p_build.add_argument(
        "--box",
        default=None,
        help="Optional bounding box 'x0,y0,z0,x1,y1,z1' in mm (omit for auto-bounds).",
    )
    p_build.add_argument("--res", type=int, default=96, help="Grid resolution (default: 96, max: 256).")
    p_build.add_argument("--params", default="{}", help="JSON object of script parameters (default: '{}').")
    p_build.add_argument("--clip-to-box", action="store_true", help="Clip output mesh to --box.")
    p_build.add_argument("--simplify-tol", type=float, default=0.05, help="Mesh simplification tolerance in mm.")
    p_build.add_argument("--max-tris", type=int, default=40_000, help="Maximum triangle count (0 to disable).")
    p_build.add_argument("--timeout", type=float, default=15.0, help="Sandbox wall-clock timeout in seconds.")
    p_build.add_argument("--no-narrow-band", action="store_true", help="Disable narrow-band evaluation.")
    p_build.add_argument("--project-steps", type=int, default=2, help="Zero-level-set gradient projection steps.")
    p_build.set_defaults(func=_cmd_build)

    p_doc = sub.add_parser("doc", help="Emit the live AI/LLM SDK reference for koicad_sdf.")
    p_doc.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format (default: markdown).",
    )
    p_doc.set_defaults(func=_cmd_doc)

    p_bench = sub.add_parser("bench", help="Run the 6-model koicad-sdf benchmark suite.")
    p_bench.add_argument(
        "--compare",
        action="store_true",
        help="Compare v1 dense (no projection) vs v2 narrow-band + gradient projection.",
    )
    p_bench.add_argument("--res", type=int, default=96, help="Benchmark grid resolution (default: 96).")
    p_bench.add_argument("--json", action="store_true", help="Print structured JSON output.")
    p_bench.set_defaults(func=_cmd_bench)

    return parser


def _normalize_argv(raw_argv: Sequence[str]) -> list[str]:
    """Allow negative coordinate values after ``--box`` (e.g. ``--box -45,-45,0,45,45,85``)."""
    out: list[str] = []
    it = iter(raw_argv)
    for tok in it:
        if tok == "--box":
            try:
                nxt = next(it)
            except StopIteration:
                out.append(tok)
                break
            out.append(f"--box={nxt}")
        else:
            out.append(tok)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(_normalize_argv(raw_argv))
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
