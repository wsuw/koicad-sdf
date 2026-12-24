---
name: koicad-sdf
description: Author, verify, export, and benchmark watertight parametric organic 3D models using the standalone koicad-sdf v2.1 semantic SDF + manifold3d engine (zero Blender/OCCT/GPU required).
---

# `koicad-sdf` Standalone Agent Playbook

Use this skill when building standalone organic, sculptural, lattice, or curved parametric 3D models (`.glb`, `.stl`, `.obj`) with `koicad-sdf` v2.1 — or when authoring `sdf_organic` sockets inside KOICAD.

## 1. Workflow

1. **Read the live contract first**:
   ```bash
   uv run koicad-sdf doc --format markdown
   ```
   Full AI authoring patterns & pitfall guide: `docs/AI_GUIDE.md`.
2. **Author a clean `def build(sdf, m3d, params, box):` script**:
   - Units: **`mm`**, right-handed **`+Z` up**, negative inside (`f(p) < 0`).
   - Allowed imports: **`math`**, **`typing`** only. No `numpy`, `os`, `sys`, `while`, `class`, or private attributes.
   - Prefer **2D→3D primitives** over stacked spheres/cones:
     - `sdf.revolve(profile_rz, close_to_axis=True|False, smooth_profile=True)`
     - `sdf.extrude_polygon(points_2d, height, bevel=...)`
     - `sdf.loft_sections(sections, interp="catmull_rom")`
   - Prefer **declarative `build123d`-style assembly** over manual center arithmetic:
     - `with sdf.Part(k=4.0) as p:` with nested `p.on_face(target, "top"|"bottom")`, `p.polar(r, n)`, `p.grid(...)`, and unified `p.sub(sdf.exact_cylinder(...))` (return `p` directly)
     - `.hollow(wall, open_top=True, ...)` + `.perforate(sdf.gyroid(...), z=(z0, z1))` for hollow coral/lattice shells
     - `sdf.stack(shapes, axis="z", overlap=..., k=...)`, `.sit_on(...)`, `.attach_to(...)`, `.align(...)`, `.fit_box(box, anchor_z="min")`
   - Keep hollow vessel walls `>= max(6.0 mm, 2.5 * voxel_step)` and hug decorative ribs to the vessel via `flute.intersect(vessel.dilate(4.5), k=4.0)`.
   - Guard optional `box`: `return shape.fit_box(box, anchor_z="min") if box else shape`.
3. **Build & verify**:
   ```bash
   uv run koicad-sdf build model.py --out out/model.glb --res 96
   # Optional explicit bounding box or STL for 3D printing:
   uv run koicad-sdf build model.py --out out/model.stl --res 96 --box -95,-95,0,95,95,300
   ```
   Check returned JSON: `ok == true`, `watertight == true`, expected `bbox_mm`, reasonable `num_tri` and `volume_mm3`.
4. **Benchmark performance & residual accuracy**:
   ```bash
   uv run koicad-sdf bench --compare --res 96
   ```

## 2. Coordinate Export Contract

- `.glb`: automatically converted to glTF 2.0 **(meters, `+Y` up)** with smooth angle-weighted vertex normals (ready for Three.js / R3F / Blender).
- `.stl` / `.obj`: preserved in native CAD **(millimeters, `+Z` up)** (ready for 3D printing slicers).
