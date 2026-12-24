# `koicad-sdf` v2.3

Standalone, zero-bloat AI-friendly Signed Distance Field (SDF) DSL and watertight `manifold3d 4.0` mesh engine.

> **Documentation**
> - **在线渐进式学习手册（10 课入门 + 3D 交互预览）**: https://wsuw.github.io/koicad-sdf/
> - **实战案例图鉴（Cookbook）**: https://wsuw.github.io/koicad-sdf/cookbook/
> - **用户使用手册（中文完整单页版）**: https://wsuw.github.io/koicad-sdf/USER_GUIDE/
> - **AI / LLM 编程指南**: https://wsuw.github.io/koicad-sdf/AI_GUIDE/
> - **Agent Skill Playbook**: https://github.com/wsuw/koicad-sdf/blob/main/skills/koicad-sdf/SKILL.md

## Installation & Quickstart

```bash
# Install from PyPI
pip install koicad-sdf
# or with uv:
uv add koicad-sdf

# Run from source (development)
uv sync --extra dev
uv run pytest -v

# Emit the live AI/LLM SDK reference
koicad-sdf doc --format markdown

# Build a sandboxed SDF script into a watertight GLB / STL / OBJ mesh
koicad-sdf build examples/coral_medusa_lantern.py --out out/lantern.glb --res 96

# Compare v1 dense vs v2 narrow-band + gradient-projection meshing
koicad-sdf bench --compare --res 72
```

## AI-Friendly Semantic DSL

`koicad-sdf` v2 adds `build123d`-style spatial semantics and 2D→3D primitives while keeping every generated mesh 100% watertight via `manifold3d`:

```python
def build(sdf, m3d, params, box):
    profile = [(38.0, 0.0), (68.0, 70.0), (64.0, 145.0), (36.0, 210.0), (44.0, 248.0)]
    vessel = sdf.revolve(profile, smooth_profile=True)
    flute = sdf.cylinder(8.5, 215.0, center=(62.0, 0.0, 116.0)).circular_array(12).twist(0.45)
    ribs = flute.intersect(vessel.dilate(4.5), k=4.0)
    hollow_pts = [(0.0, 14.0), (24.0, 24.0), (48.0, 75.0), (44.0, 145.0), (22.0, 210.0), (30.0, 260.0)]
    hollow = sdf.revolve(hollow_pts, smooth_profile=True)
    vase = vessel.union(ribs, k=4.0).diff(hollow, k=2.5)
    return vase.fit_box(box, anchor_z="min") if box else vase
```

### Core Capabilities

- **2D → 3D Primitives (`profiles.py`)**: `revolve(profile_rz, ...)`, `extrude_polygon(points_2d, height, bevel=...)`, `loft_sections(sections, interp="catmull_rom")`.
- **`build123d`-Style Ergonomics (`primitives.py`)**: `with sdf.Part(k=...) as p:` (unified organic SDF + exact `Manifold` booleans, nested `p.on_face(...)` / `p.polar(...)` / `p.grid(...)` / `p.at(...)`), `Pos` / `Rot` / `Align`, `PolarLocations` / `GridLocations` / `Locations`, `.hollow(...)`, `.perforate(...)`, `.attach_to(...)`, `.flat_bottom()`, and seam-safe `.circular_array(..., mode="auto")`.
- **Conservative `Bounds3` & Declarative Layout (`bounds.py`, `primitives.py`)**: `.bounds`, `.size`, `.center`, `.z_min`, `.z_max`, `.align(...)`, `.center_xy(...)`, `.sit_on(...)`, `.fit_box(...)`, `.tight_bounds(...)`, and `stack(...)` / `stack_z(...)`.
- **Accelerated High-Quality Mesher (`mesh_engine.py`)**: `float32` vectorized evaluation with per-chunk DAG subexpression memoization, two-stage `B=4` coarse-to-fine narrow-band grid sampling (up to 8M voxels at `resolution <= 256`) with frontier sign-consistency expansion, crease-safe tangential Laplacian relaxation + fold-guarded zero-level-set gradient projection, analytic `manifold3d.Manifold.trim_by_plane` for `clip()`/`flat_bottom()`/`flat_top()`, default `simplify_tol_mm=0.05`, auto-bounding (`box=None`), and connected-component diagnostics.
- **Hardened Sandbox (`sandbox.py`)**: AST whitelist, operator/collection/DAG-cost/wall-clock guards, read-only `_SafeSDF3` / `_SafeBounds3` / `_SafeManifold` / `_SafeCrossSection` proxies, resolution cap `256`.
- **Zero-Dep Exporters (`exporters.py`)**: Pure-Python binary glTF 2.0 (`.glb`, auto-converted to meters & `+Y` up) and ASCII `.obj` (`mm, +Z up`) with crease-aware normal splitting (`crease_angle_deg=35.0`) and 4-gate analytic SDF gradient normals (`analytic_normals=True`), plus binary `.stl` (`mm, +Z up`).
- **Single-Source AI Docs (`docs.py`) & Benchmark (`bench.py`)**: `get_sdk_reference()`, `format_sdk_reference_markdown()`, `run_benchmark()`.

## CLI Commands

- `koicad-sdf build <script.py|-> --out <mesh.glb|stl|obj> [--box x0,y0,z0,x1,y1,z1] [--res 96] [--params '{}']`
- `koicad-sdf doc [--format markdown|json]`
- `koicad-sdf bench [--compare] [--res 96] [--json]`
- `koicad-sdf-mcp [--transport stdio|streamable-http|sse]` (requires `pip install "koicad-sdf[mcp]"`)

## Use with AI Agents (MCP Server & Agent Skill)

### Option 1: MCP Server (Claude Desktop, Cursor, Antigravity, Windsurf, etc.)

Add to your MCP client config (zero manual install via `uvx`):

```json
{
  "mcpServers": {
    "koicad-sdf": {
      "command": "uvx",
      "args": ["--from", "koicad-sdf[mcp]", "koicad-sdf-mcp"]
    }
  }
}
```

Exposes 4 tools: `koicad_sdf_docs`, `koicad_sdf_validate`, `koicad_sdf_build`, and `koicad_sdf_benchmark`.

### Option 2: Standalone Agent Skill (`SKILL.md`)

Copy [`skills/koicad-sdf/SKILL.md`](https://github.com/wsuw/koicad-sdf/blob/main/skills/koicad-sdf/SKILL.md) into your coding agent's skills directory (e.g. `~/.gemini/antigravity/skills/koicad-sdf/SKILL.md` or `~/.claude/skills/koicad-sdf/SKILL.md`), so the agent automatically queries `koicad-sdf doc` and builds verified watertight meshes via `uvx --from koicad-sdf koicad-sdf build`.

## Isolation Contract

- Runtime dependencies: Python stdlib, `numpy>=2.0`, `PyMCubes>=0.1.6`, and `manifold3d>=4.0.0,<5` only.
- Zero imports from `koicad`, `koicad_sdk`, `koicad_rig`, `trimesh`, `build123d`, `OCP`, `fastapi`, `starlette`, `google`, `pydantic`, `scipy`, or `shapely` (enforced by `tests/test_isolation.py`).
- Coordinate & sign conventions: millimeters (`mm`), right-handed `+Z` up, negative inside / positive outside (`f(p) < 0` inside).
