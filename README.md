# `koicad-sdf`

Standalone vectorized NumPy Signed Distance Field (SDF) DSL and watertight `manifold3d 4.0` mesh engine.

## Isolation Contract

- Depends **only** on the Python standard library, `numpy`, `PyMCubes` (`mcubes`), and `manifold3d>=4.0.0,<5`.
- Zero imports from `koicad`, `koicad_sdk`, `koicad_rig`, `trimesh`, `build123d`, `OCP`, `fastapi`, `starlette`, `google`, `pydantic`, `scipy`, or `shapely`.
- All mesh interchange uses plain NumPy `(vertices, faces)` arrays (`arrays_to_manifold` / `manifold_to_arrays`).

## Coordinate & Sign Conventions

- Units: **millimeters (`mm`)**, right-handed **`+Z` up**.
- `SDF3(pts)` takes `(M, 3)` points and returns `(M,)` signed distances: **negative inside, positive outside**.
- `PyMCubes` and `manifold3d.Manifold.level_set` expect positive-inside fields, so the mesh engine negates the sampled SDF internally.

## Development

```bash
uv sync --extra dev
uv run pytest -q
```
