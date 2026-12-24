---
name: koicad-sdf
description: Author, validate, export, and verify watertight parametric organic, lattice, and hybrid 3D models (.glb, .stl, .obj) using the PyPI koicad-sdf engine via CLI (`uvx`/`koicad-sdf`) or MCP tools (`koicad_sdf_docs`, `koicad_sdf_build`).
---

# `koicad-sdf` Agent Skill Playbook

Use this skill whenever the user wants to generate or edit a **watertight organic, sculptural, lattice, curved, or hybrid 3D model** (`.glb`, `.stl`, `.obj`) using `koicad-sdf` — zero Blender/OCCT/GPU required.

## 1. Choose Execution Channel

- **If `koicad-sdf` MCP tools are connected** (`koicad_sdf_docs`, `koicad_sdf_validate`, `koicad_sdf_build`): prefer calling them directly.
- **Otherwise use the PyPI CLI** (works anywhere without cloning the repo):
  - Zero-install via `uvx`: `uvx --from koicad-sdf koicad-sdf ...`
  - Or installed in env: `pip install koicad-sdf` → `koicad-sdf ...`

## 2. Step-by-Step Authoring Workflow

### Step 1 — Load the live API contract (never guess signatures)
- MCP: call `koicad_sdf_docs(format="markdown")`
- CLI: `uvx --from koicad-sdf koicad-sdf doc --format markdown`

### Step 2 — Write a clean `def build(sdf, m3d, params, box):` script
- **Units & sign**: millimeters (`mm`), right-handed **`+Z` up**, negative inside (`f(p) < 0`).
- **Sandbox rules**: only `math` and `typing` may be imported. No `numpy`, `os`, `sys`, `while`, `class`, or private attributes.
- **Prefer high-level 2D→3D & declarative primitives**:
  - Vessels / shades / cups: `sdf.revolve(profile_rz, smooth_profile=True).hollow(wall, open_top=True, bottom_thickness=...)`
  - Organic TPMS lattice windows: `shell.perforate(sdf.gyroid(period=34.0, thickness=5.8), z=(z0, z1), k=2.0)`
  - Sculpted plates / brackets: `sdf.extrude_polygon(pts_2d, height, bevel=..., align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN))`
  - Twisted / organic lofts: `sdf.loft_sections(sections, interp="catmull_rom")` (add a small top cap section + `.dilate(1.6)` for soft botanical tips)
  - 3D variable-radius ribs / tendrils: `sdf.spline_tube(points, radii=[...], smooth_k=3.5, samples_per_seg=5)`
  - Helical arrays: build rib in X-Z plane (`theta=0`), call `.circular_array(n)` FIRST, then `.twist(deg_per_mm)`.
- **Declarative assembly & crisp hybrid cuts inside one `Part`**:
  ```python
  with sdf.Part(k=4.0) as p:
      p.add(body)
      with p.on_face(body, "top", offset=-2.0):
          with p.polar(radius=30.0, count=6, start_angle=30.0):
              p.add(feature, k=3.0)
      p.flat_bottom(0.0)
      with p.on_face(body, "bottom", offset=2.0):
          p.sub(sdf.exact_cylinder(8.0, 30.0, align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN)))
  return p
  ```
- **Guard optional `box`** when returning `SDF3`: `return shape.fit_box(box, anchor_z="min") if box else shape`.
- **Wall thickness rule**: keep walls `>= max(6.0 mm, 3.0 * voxel_step)` and TPMS `thickness >= 2.5 * voxel_step` (`voxel_step ≈ max_extent / res`).

### Step 3 — Build & Verify Metrology Diagnostics
- MCP: call `koicad_sdf_build(script=..., out_path="out/model.glb", resolution=96)`
- CLI:
  ```bash
  uvx --from koicad-sdf koicad-sdf build model.py --out out/model.glb --res 96
  ```
- **Always inspect the returned JSON before finishing**:
  - `ok == true` and `watertight == true`
  - `num_components == 1` and `warnings == []` (if `> 1`, connect floating parts with overlap/spokes or pass `keep_largest_component=True` for minor lattice dust)
  - `mean_abs_residual_mm < 0.05` and `max_abs_residual_mm < 1.0`
  - Expected `bounding_box_mm` and `z_min ≈ 0.0` (seated flat on floor)

## 3. Coordinate Export Contract

- `.glb`: automatically converted to glTF 2.0 **(meters, `+Y` up)** with crease-aware smooth normals (`crease_angle_deg=35.0`) and gated analytic SDF gradient normals (ready for Three.js / R3F / Blender / `<model-viewer>`).
- `.stl` / `.obj`: preserved in native CAD **(millimeters, `+Z` up)** (ready for 3D printing slicers).
