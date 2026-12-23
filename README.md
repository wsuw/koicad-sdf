# `koicad-sdf` v2.0

Standalone, zero-bloat AI-friendly Signed Distance Field (SDF) DSL and watertight `manifold3d 4.0` mesh engine.

## Quickstart

```bash
uv sync --extra dev
uv run pytest -v

# Emit the live AI/LLM SDK reference
uv run koicad-sdf doc --format markdown

# Build a sandboxed SDF script into a watertight GLB / STL / OBJ mesh
uv run koicad-sdf build my_vase.py --out out/vase.glb --res 96

# Compare v1 dense vs v2 narrow-band + gradient-projection meshing
uv run koicad-sdf bench --compare --res 72
```

## AI-Friendly Semantic DSL

`koicad-sdf` v2 adds `build123d`-style spatial semantics and 2D→3D primitives while keeping every generated mesh 100% watertight via `manifold3d`:

```python
def build(sdf, m3d, params, box):
    profile = [(38.0, 0.0), (63.0, 105.0), (52.0, 155.0), (28.0, 210.0), (33.0, 236.0)]
    vessel = sdf.revolve(profile, smooth_profile=True)
    ribs = sdf.cylinder(7.2, 205.0, center=(56.0, 0.0, 115.0)).circular_array(10).twist(0.35)
    hollow = sdf.revolve([(26.0, 26.0), (34.0, 110.0), (22.0, 250.0)], smooth_profile=True)
    vase = vessel.union(ribs, k=5.0).diff(hollow, k=3.0)
    return vase.fit_box(box, anchor_z="min") if box else vase
```

### Core Capabilities

- **2D → 3D Primitives (`profiles.py`)**: `revolve(profile_rz, ...)`, `extrude_polygon(points_2d, height, bevel=...)`, `loft_sections(sections, interp="catmull_rom")`.
- **Conservative `Bounds3` & Declarative Layout (`bounds.py`, `primitives.py`)**: `.bounds`, `.size`, `.center`, `.z_min`, `.z_max`, `.align(...)`, `.center_xy(...)`, `.sit_on(...)`, `.fit_box(...)`, `.tight_bounds(...)`, and `stack_z(...)`.
- **Accelerated Smooth Mesher (`mesh_engine.py`)**: `float32` vectorized evaluation, two-stage `B=4` coarse-to-fine narrow-band grid sampling with frontier sign-consistency expansion, zero-level-set gradient projection, auto-bounding (`box=None`), and spatial diagnostics on empty-volume errors.
- **Hardened Sandbox (`sandbox.py`)**: AST whitelist, operator/collection/DAG-cost/wall-clock guards, read-only `_SafeSDF3` / `_SafeBounds3` / `_SafeManifold` / `_SafeCrossSection` proxies, resolution cap `160`.
- **Zero-Dep Exporters (`exporters.py`)**: Pure-Python binary glTF 2.0 (`.glb`, auto-converted to meters & `+Y` up with angle-weighted smooth normals), binary `.stl` (`mm, +Z up`), and ASCII `.obj` (`mm, +Z up`).
- **Single-Source AI Docs (`docs.py`) & Benchmark (`bench.py`)**: `get_sdk_reference()`, `format_sdk_reference_markdown()`, `run_benchmark()`.

## CLI Commands

- `koicad-sdf build <script.py|-> --out <mesh.glb|stl|obj> [--box x0,y0,z0,x1,y1,z1] [--res 96] [--params '{}']`
- `koicad-sdf doc [--format markdown|json]`
- `koicad-sdf bench [--compare] [--res 96] [--json]`

## Isolation Contract

- Runtime dependencies: Python stdlib, `numpy>=2.0`, `PyMCubes>=0.1.6`, and `manifold3d>=4.0.0,<5` only.
- Zero imports from `koicad`, `koicad_sdk`, `koicad_rig`, `trimesh`, `build123d`, `OCP`, `fastapi`, `starlette`, `google`, `pydantic`, `scipy`, or `shapely` (enforced by `tests/test_isolation.py`).
- Coordinate & sign conventions: millimeters (`mm`), right-handed `+Z` up, negative inside / positive outside (`f(p) < 0` inside).
