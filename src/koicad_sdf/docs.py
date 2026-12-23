"""Single-source AI/LLM SDK reference for ``koicad_sdf`` v2.0."""

from __future__ import annotations

from typing import Any, Mapping

from .sandbox import ALLOWED_SDF_IMPORTS, SUPPORTED_SDF_PRESETS

__all__ = [
    "format_sdk_reference_markdown",
    "get_sdk_reference",
]

_EXAMPLE_REVOLVED_VASE = """\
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

_EXAMPLE_STACK_Z = """\
def build(sdf, m3d, params, box):
    foot = sdf.revolve([(48.0, 0.0), (42.0, 14.0), (20.0, 22.0)], smooth_profile=True)
    stem = sdf.cylinder(12.0, 110.0)
    shade = sdf.revolve([(55.0, 0.0), (68.0, 45.0), (38.0, 110.0)], smooth_profile=True).shell(4.0)
    lamp = sdf.stack_z([foot, stem, shade], overlap=4.0, k=6.0, z0=0.0)
    return lamp.fit_box(box) if box else lamp
"""

_EXAMPLE_HYBRID_M3D = """\
def build(sdf, m3d, params, box):
    pts = [(-40.0, -24.0), (40.0, -24.0), (40.0, 10.0), (14.0, 28.0), (-40.0, 28.0)]
    bracket_sdf = sdf.extrude_polygon(pts, height=18.0, bevel=2.5).align(z="min")
    body = sdf.to_manifold(bracket_sdf, resolution=80)
    bore = m3d.Manifold.cylinder(30.0, 5.0, 5.0, quality=32, center=True).translate((-22.0, 0.0, 9.0))
    return body - bore
"""


def get_sdk_reference() -> dict[str, Any]:
    """Return the structured, single-source AI/LLM SDK reference for ``koicad_sdf`` v2.0."""
    return {
        "engine": {
            "name": "koicad-sdf",
            "version": "2.0.0",
            "mesher": (
                "float32 two-stage B=4 narrow-band Marching Cubes + "
                "zero-level-set gradient projection -> manifold3d 4.0 watertight Manifold"
            ),
            "max_resolution": 160,
        },
        "coordinates": {
            "units": "mm",
            "up_axis": "+Z",
            "sdf_sign": "negative inside, positive outside (f(p) < 0 inside, f(p) == 0 surface)",
            "box_optional": True,
            "gltf_export": "meters, +Y up (auto-converted on .glb export; .stl and .obj stay mm, +Z up)",
        },
        "script_signature": "def build(sdf, m3d, params, box) -> SDF3 | m3d.Manifold",
        "allowed_imports": sorted(ALLOWED_SDF_IMPORTS),
        "presets": sorted(SUPPORTED_SDF_PRESETS),
        "primitives": [
            "sdf.sphere(radius, center=(0,0,0))",
            "sdf.ellipsoid(radii, center=(0,0,0))",
            "sdf.box(size, center=(0,0,0))",
            "sdf.rounded_box(size, radius, center=(0,0,0))",
            "sdf.cylinder(radius, height, center=(0,0,0))",
            "sdf.capped_cone(radius_bottom, radius_top, height, center=(0,0,0))",
            "sdf.capsule(a, b, radius)",
            "sdf.tapered_capsule(a, b, r1, r2)",
            "sdf.torus(major_radius, minor_radius, center=(0,0,0))",
            "sdf.plane(normal=(0,0,1), point=(0,0,0))",
            "sdf.slab(x0=None, x1=None, y0=None, y1=None, z0=None, z1=None)",
            "sdf.spline_tube(points, radius=10.0, radii=None, closed=False, smooth_k=0.0, samples_per_seg=6)",
        ],
        "profiles_2d_to_3d": [
            {
                "signature": "sdf.revolve(profile_rz, *, close_to_axis=True, smooth_profile=False, samples_per_seg=6, center=(0,0,0))",
                "summary": (
                    "Revolve 2D (r, z) points (r >= 0) around +Z. "
                    "close_to_axis=True closes an open outer contour to r=0; "
                    "close_to_axis=False treats profile_rz as an explicit closed wall/ring loop."
                ),
            },
            {
                "signature": "sdf.extrude_polygon(points_2d, height, *, bevel=0.0, center=(0,0,0))",
                "summary": "Exact 2D (x, y) polygon extruded along Z with optional outer-preserving rounded bevel.",
            },
            {
                "signature": "sdf.loft_sections(sections, *, interp='catmull_rom', center=(0,0,0))",
                "summary": (
                    "Frame-first loft across 2+ strictly increasing Z sections. Each section dict has "
                    "'z' + one shape key ('circle': r, 'ellipse': (rx, ry), 'rect': (wx, wy) [+ 'radius'], "
                    "or 'polygon': [(x, y), ...]) + optional 'offset': (ox, oy) and 'angle_deg'."
                ),
            },
        ],
        "layout_methods": [
            ".align(x=None, y=None, z=None, to=(0.0, 0.0, 0.0))  # 'min'|'center'|'max' per axis",
            ".center_xy(x=0.0, y=0.0)",
            ".sit_on(target_sdf_or_z, *, overlap=0.0)  # place z_min onto target z_max - overlap",
            ".fit_box(box, *, margin=0.0, keep_aspect=True, anchor_z='min')  # scale & place inside box",
            ".tight_bounds(resolution=24) -> Bounds3  # coarse numerical AABB tightening (clamped <= 32 in sandbox)",
            "sdf.stack_z(shapes, *, overlap=0.0, k=0.0, z0=0.0, center_xy=True)  # bottom-to-top declarative stack",
        ],
        "bounds_properties": {
            "sdf_properties": [".bounds -> Bounds3 | None", ".size", ".center", ".z_min", ".z_max"],
            "bounds_fields": [
                ".bmin",
                ".bmax",
                ".size",
                ".center",
                ".x_min",
                ".x_max",
                ".y_min",
                ".y_max",
                ".z_min",
                ".z_max",
                ".is_valid",
            ],
            "notes": (
                "Bounded primitives propagate conservative AABBs automatically through CSG & transforms; "
                "infinite fields (plane, gyroid, schwarz_p, diamond_tpms, open slab, infinite repeat) have bounds=None. "
                "When box=None, returning a bounded SDF3 auto-bounds meshing via shape.bounds + 2mm pad."
            ),
        },
        "operators": {
            "csg": [
                "a | b",
                "a - b",
                "a & b",
                "a.union(b, k=0.0)",
                "a.diff(b, k=0.0)",
                "a.intersect(b, k=0.0)",
                "sdf.smooth_union(a, b, k)",
                "sdf.smooth_diff(a, b, k)",
                "sdf.smooth_intersect(a, b, k)",
                "sdf.union_all(shapes, k=0.0)",
                "sdf.to_manifold(shape, box=None, *, resolution=None, clip_to_box=None, simplify_tol_mm=None, max_tris=None)",
            ],
            "transforms": [
                ".translate(delta)",
                ".rotate(angle_deg, axis='z', center=(0,0,0))",
                ".scale(factor, center=(0,0,0))",
                ".mirror(axis='x', center=0.0)",
                ".reflect(axis='x', center=0.0)",
                ".shell(thickness)",
                ".dilate(r)",
                ".erode(r)",
                ".twist(deg_per_mm)",
                ".bend(angle_deg, length, axis='x')",
                ".taper_z(scale_bottom, scale_top, z0, z1)",
                ".repeat(spacing, count=None)",
                ".circular_array(count, center=(0,0))",
                ".noise(amplitude_mm=2.0, freq_mm=20.0, seed=0)",
            ],
        },
        "tpms_presets": [
            "sdf.gyroid(period=20.0, thickness=3.0)",
            "sdf.schwarz_p(period=20.0, thickness=3.0)",
            "sdf.diamond_tpms(period=20.0, thickness=3.0)",
        ],
        "manifold_factories": [
            "m3d.Manifold.cube/cylinder/sphere/tetrahedron/extrude/revolve/batch_boolean/hull_points",
            "m3d.CrossSection.square/circle/regular_polygon/polygon/even_odd/non_zero/batch_boolean/hull_points",
            "m3d.OpType.Add/Intersect/Subtract",
            "m3d.JoinType.Bevel/Miter/Round/Square",
        ],
        "manifold_methods": [
            "+",
            "-",
            "^",
            "translate",
            "rotate",
            "scale",
            "mirror",
            "hull",
            "smooth_by_normals",
            "simplify",
            "trim_by_plane",
            "split_by_plane",
            "bounding_box",
            "volume",
            "surface_area",
            "num_tri",
            "num_vert",
            "is_empty",
            "decompose",
        ],
        "sandbox_rules": [
            "Define top-level def build(sdf, m3d, params, box): returning an SDF3 or m3d.Manifold.",
            "Only 'math' and 'typing' may be imported; no while loops, class defs, dunder access, or attribute mutation.",
            "Resolution is capped at 160; profile_rz / extrude_polygon <= 256 pts; loft_sections <= 32 sections; SDF DAG cost <= 1024.",
            "All SDF3, Bounds3, Manifold, and CrossSection objects are read-only sandbox proxies; never call SDF3 directly.",
            "Use hybrid sdf.to_manifold(...) + m3d.Manifold booleans when crisp planar/cylindrical cuts or mounting holes are needed.",
        ],
        "examples": {
            "revolved_fluted_vase_fit_box": _EXAMPLE_REVOLVED_VASE,
            "stacked_organic_lamp": _EXAMPLE_STACK_Z,
            "hybrid_sdf_and_manifold_cut": _EXAMPLE_HYBRID_M3D,
        },
    }


def format_sdk_reference_markdown(ref: Mapping[str, Any] | None = None) -> str:
    """Format the ``koicad_sdf`` SDK reference dictionary as clean LLM-ready Markdown."""
    data = get_sdk_reference() if ref is None else ref
    eng = data["engine"]
    coords = data["coordinates"]

    lines: list[str] = [
        f"# `{eng['name']}` v{eng['version']} — AI SDK Reference",
        "",
        f"- **Mesher**: {eng['mesher']}",
        f"- **Signature**: `{data['script_signature']}`",
        f"- **Coordinates**: `{coords['units']}`, `{coords['up_axis']}` up; {coords['sdf_sign']}.",
        f"- **Export**: {coords['gltf_export']}",
        f"- **Allowed imports**: `{', '.join(data['allowed_imports'])}`",
        "",
        "## 2D → 3D Modeling Primitives",
        "",
    ]
    for item in data["profiles_2d_to_3d"]:
        lines.append(f"- `{item['signature']}` — {item['summary']}")

    lines.extend(["", "## Declarative Spatial Layout & Bounds", ""])
    for item in data["layout_methods"]:
        lines.append(f"- `{item}`")
    bp = data["bounds_properties"]
    lines.append(f"- **SDF3 properties**: `{'`, `'.join(bp['sdf_properties'])}`")
    lines.append(f"- **Bounds3 fields**: `{'`, `'.join(bp['bounds_fields'])}`")
    lines.append(f"- **Notes**: {bp['notes']}")

    lines.extend(["", "## 3D Primitives & TPMS", ""])
    for item in data["primitives"]:
        lines.append(f"- `{item}`")
    for item in data["tpms_presets"]:
        lines.append(f"- `{item}`")

    lines.extend(["", "## CSG Operators & Transforms", ""])
    lines.append("**CSG & Meshing:**")
    for item in data["operators"]["csg"]:
        lines.append(f"- `{item}`")
    lines.append("")
    lines.append("**Transforms & Surface Ops:**")
    for item in data["operators"]["transforms"]:
        lines.append(f"- `{item}`")

    lines.extend(["", "## Hybrid Exact `m3d` (`manifold3d` 4.0) Surface", ""])
    for item in data["manifold_factories"]:
        lines.append(f"- `{item}`")
    lines.append(f"- **Manifold methods**: `{'`, `'.join(data['manifold_methods'])}`")

    lines.extend(["", "## Sandbox Rules", ""])
    for rule in data["sandbox_rules"]:
        lines.append(f"- {rule}")

    lines.extend(["", "## Examples", ""])
    for name, code in data["examples"].items():
        lines.append(f"### `{name}`")
        lines.append("")
        lines.append("```python")
        lines.append(code.rstrip())
        lines.append("```")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"
