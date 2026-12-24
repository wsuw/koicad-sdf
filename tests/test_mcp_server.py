"""TDD tests for the optional koicad-sdf MCP server."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

from koicad_sdf.mcp_server import (
    create_mcp_server,
    tool_benchmark,
    tool_build,
    tool_docs,
    tool_validate,
)


def test_importing_koicad_sdf_does_not_load_mcp() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, koicad_sdf; assert 'mcp' not in sys.modules; print('OK')",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    assert "OK" in proc.stdout


def test_mcp_tool_docs_markdown_and_json() -> None:
    md = tool_docs(format="markdown")
    assert "koicad-sdf" in md
    assert "sdf.Part" in md
    assert ".perforate(" in md

    raw_json = tool_docs(format="json")
    parsed = json.loads(raw_json)
    assert parsed["engine"]["name"] == "koicad-sdf"


def test_mcp_tool_validate_valid_and_sandbox_violation() -> None:
    ok = tool_validate("def build(sdf, m3d, params, box):\n    return sdf.sphere(20.0)\n")
    assert ok == {"valid": True}

    bad = tool_validate("import os\ndef build(sdf, m3d, params, box):\n    return sdf.sphere(20.0)\n")
    assert bad["valid"] is False
    assert "os" in bad["error"]


def test_mcp_tool_build_watertight_glb_and_error_recovery(tmp_path: Path) -> None:
    out_glb = tmp_path / "cup.glb"
    script = """
def build(sdf, m3d, params, box):
    cup = sdf.cylinder(30.0, 60.0, align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN)).hollow(
        6.0, open_top=True, bottom_thickness=8.0
    )
    return cup.flat_bottom(0.0)
"""
    res = tool_build(script=script, out_path=str(out_glb), resolution=48)
    assert res["ok"] is True
    assert out_glb.is_file() and out_glb.stat().st_size > 1000
    assert res["watertight"] is True
    assert res["num_components"] == 1
    assert res["warnings"] == []
    assert "mean_abs_residual_mm" in res

    # Sandbox violation returns structured error dict instead of raising unhandled exception
    err_res = tool_build(
        script="import subprocess\ndef build(sdf, m3d, params, box): return sdf.box(10)",
        out_path=str(tmp_path / "fail.glb"),
        resolution=32,
    )
    assert err_res["ok"] is False
    assert err_res["error_type"] == "SdfSandboxViolationError"


def test_mcp_tool_benchmark_runs() -> None:
    rep = tool_benchmark(resolution=32, compare=False)
    assert rep["summary"]["all_watertight"] is True
    assert len(rep["models"]) == 6


def test_create_mcp_server_registers_all_tools() -> None:
    server = create_mcp_server()
    tools = asyncio.run(server.list_tools())
    names = {t.name for t in tools}
    assert {
        "koicad_sdf_docs",
        "koicad_sdf_validate",
        "koicad_sdf_build",
        "koicad_sdf_benchmark",
    }.issubset(names)
