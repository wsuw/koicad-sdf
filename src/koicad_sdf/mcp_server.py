"""Optional Model Context Protocol (MCP) server for ``koicad-sdf``.

Install optional dependency::

    pip install "koicad-sdf[mcp]"
    # or run directly with uvx:
    uvx --from "koicad-sdf[mcp]" koicad-sdf-mcp

Exposes four AI-friendly tools over stdio (default) or streamable-http:
  - ``koicad_sdf_docs``: Fetch the live SDK API contract (Markdown or JSON).
  - ``koicad_sdf_validate``: Fast AST + sandbox pre-flight validation.
  - ``koicad_sdf_build``: Execute a sandboxed SDF script, export ``.glb``/``.stl``/``.obj``,
    and return watertightness, component count, surface residuals, and warnings.
  - ``koicad_sdf_benchmark``: Run the 6-model benchmark suite.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import time
from typing import Any

import manifold3d as m3d

from ._version import __version__
from .bench import run_benchmark
from .cli import _parse_box_flag
from .docs import format_sdk_reference_markdown, get_sdk_reference
from .exporters import export_mesh
from .mesh_engine import OrganicMeshError
from .sandbox import (
    SdfSandboxViolationError,
    _execute_sdf_script_with_sdf,
    validate_sdf_script_ast,
)

__all__ = [
    "create_mcp_server",
    "main",
    "tool_benchmark",
    "tool_build",
    "tool_docs",
    "tool_validate",
]

_SERVER_INSTRUCTIONS = (
    "Use koicad_sdf_docs first to inspect the live koicad-sdf API contract, "
    "optionally call koicad_sdf_validate for instant sandbox AST checks, and "
    "call koicad_sdf_build to compile a `def build(sdf, m3d, params, box):` "
    "script into a watertight .glb/.stl/.obj mesh. Always inspect the returned "
    "watertight, num_components, warnings, and residual fields."
)


def tool_docs(format: str = "markdown") -> str:
    """Return the live koicad-sdf SDK reference in Markdown or JSON."""
    fmt = str(format).strip().lower()
    ref = get_sdk_reference()
    if fmt == "json":
        return json.dumps(ref, indent=2)
    return format_sdk_reference_markdown(ref)


def tool_validate(script: str) -> dict[str, Any]:
    """Validate a koicad-sdf Python script against the AST sandbox whitelist."""
    try:
        validate_sdf_script_ast(script)
    except (SdfSandboxViolationError, SyntaxError, ValueError) as exc:
        return {
            "valid": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    return {"valid": True}


def tool_build(
    script: str,
    out_path: str,
    *,
    resolution: int = 96,
    params_json: str = "{}",
    box: str | None = None,
    clip_to_box: bool = False,
    simplify_tol_mm: float = 0.05,
    max_tris: int = 80_000,
    timeout_s: float = 30.0,
    narrow_band: bool = True,
    project_steps: int = 2,
    keep_largest_component: bool = False,
) -> dict[str, Any]:
    """Execute a sandboxed koicad-sdf script and export a watertight .glb, .stl, or .obj mesh."""
    t0 = time.perf_counter()
    try:
        params = json.loads(params_json) if params_json else {}
        if not isinstance(params, dict):
            raise ValueError("params_json must decode to a JSON object")
        box_dict = _parse_box_flag(box) if box else None

        man, stats, organic_sdf = _execute_sdf_script_with_sdf(
            script,
            params=params,
            box=box_dict,
            resolution=int(resolution),
            clip_to_box=bool(clip_to_box),
            simplify_tol_mm=float(simplify_tol_mm),
            max_tris=int(max_tris),
            timeout_s=float(timeout_s),
            narrow_band=bool(narrow_band),
            project_steps=int(project_steps),
            keep_largest_component=bool(keep_largest_component),
        )
        exported = export_mesh(man, out_path, sdf=organic_sdf)
    except (SdfSandboxViolationError, OrganicMeshError, ValueError, OSError) as exc:
        return {
            "ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    bb = man.bounding_box()
    summary: dict[str, Any] = {
        "ok": True,
        "out": str(exported),
        "resolution": int(resolution),
        "total_ms": round(elapsed_ms, 2),
        "num_vert": int(man.num_vert()),
        "num_tri": int(man.num_tri()),
        "volume_mm3": round(float(man.volume()), 3),
        "bounding_box_mm": [round(float(v), 3) for v in bb],
        "watertight": bool(
            man.status() == m3d.Error.NoError and man.num_tri() > 0 and man.volume() > 0.0
        ),
        "num_components": int(stats.get("num_components", len(man.decompose()))),
        "raw_num_components": int(
            stats.get("raw_num_components", stats.get("num_components", 1))
        ),
        "warnings": list(stats.get("warnings", [])),
    }
    if "mean_abs_residual_mm" in stats:
        summary["mean_abs_residual_mm"] = round(float(stats["mean_abs_residual_mm"]), 5)
        summary["max_abs_residual_mm"] = round(float(stats["max_abs_residual_mm"]), 5)
    if "narrow_band_used" in stats:
        summary["narrow_band_used"] = bool(stats["narrow_band_used"])
    return summary


def tool_benchmark(resolution: int = 72, compare: bool = False) -> dict[str, Any]:
    """Run the 6-model koicad-sdf benchmark suite and return structured telemetry."""
    return run_benchmark(compare=bool(compare), resolution=int(resolution))


def _load_mcp_server_class() -> type[Any]:
    """Lazily import MCPServer (mcp>=2) or FastMCP (mcp 1.x)."""
    try:
        from mcp.server.mcpserver import MCPServer

        return MCPServer
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP  # type: ignore[import-not-found]

            return FastMCP
        except ImportError as exc:
            raise RuntimeError(
                "Optional MCP dependency is not installed. "
                "Install it with: pip install 'koicad-sdf[mcp]' "
                "(or run: uvx --from 'koicad-sdf[mcp]' koicad-sdf-mcp)"
            ) from exc


def create_mcp_server() -> Any:
    """Create and configure the ``koicad-sdf`` MCP server instance."""
    server_cls = _load_mcp_server_class()
    try:
        server = server_cls(
            name="koicad-sdf",
            instructions=_SERVER_INSTRUCTIONS,
            version=__version__,
        )
    except TypeError:
        server = server_cls(
            name="koicad-sdf",
            instructions=_SERVER_INSTRUCTIONS,
        )

    @server.tool(
        name="koicad_sdf_docs",
        description=(
            "Return the live koicad-sdf SDK API reference, coordinate conventions, "
            "sandbox limits, and examples ('markdown' or 'json'). Call this before writing scripts."
        ),
    )
    def koicad_sdf_docs(format: str = "markdown") -> str:
        return tool_docs(format=format)

    @server.tool(
        name="koicad_sdf_validate",
        description=(
            "Fast (<1ms) AST and sandbox whitelist pre-flight validation of a "
            "koicad-sdf Python script before meshing."
        ),
    )
    def koicad_sdf_validate(script: str) -> dict[str, Any]:
        return tool_validate(script=script)

    @server.tool(
        name="koicad_sdf_build",
        description=(
            "Execute a sandboxed `def build(sdf, m3d, params, box):` Python script, "
            "export a watertight .glb/.stl/.obj mesh to out_path, and return metrology "
            "diagnostics (watertight, num_components, warnings, surface residuals, bbox, volume)."
        ),
    )
    def koicad_sdf_build(
        script: str,
        out_path: str,
        resolution: int = 96,
        params_json: str = "{}",
        box: str | None = None,
        clip_to_box: bool = False,
        simplify_tol_mm: float = 0.05,
        max_tris: int = 80_000,
        timeout_s: float = 30.0,
        narrow_band: bool = True,
        project_steps: int = 2,
        keep_largest_component: bool = False,
    ) -> dict[str, Any]:
        return tool_build(
            script=script,
            out_path=out_path,
            resolution=resolution,
            params_json=params_json,
            box=box,
            clip_to_box=clip_to_box,
            simplify_tol_mm=simplify_tol_mm,
            max_tris=max_tris,
            timeout_s=timeout_s,
            narrow_band=narrow_band,
            project_steps=project_steps,
            keep_largest_component=keep_largest_component,
        )

    @server.tool(
        name="koicad_sdf_benchmark",
        description="Run the 6-model koicad-sdf benchmark suite and return timing/residual metrics.",
    )
    def koicad_sdf_benchmark(resolution: int = 72, compare: bool = False) -> dict[str, Any]:
        return tool_benchmark(resolution=resolution, compare=compare)

    return server


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="koicad-sdf-mcp",
        description="Run the Model Context Protocol (MCP) server for koicad-sdf.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http", "sse"),
        default="stdio",
        help="MCP transport protocol (default: stdio).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    server = create_mcp_server()
    server.run(transport=args.transport)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
