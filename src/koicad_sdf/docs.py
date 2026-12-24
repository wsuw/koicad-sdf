"""Single-source AI/LLM SDK reference for ``koicad_sdf``."""

from __future__ import annotations

from typing import Any, Mapping

from ._version import __version__
from .sandbox import ALLOWED_SDF_IMPORTS, SUPPORTED_SDF_PRESETS

__all__ = [
    "format_sdk_reference_markdown",
    "get_sdk_reference",
]

_EXAMPLE_REVOLVED_VASE = """\
def build(sdf, m3d, params, box):
    outer = [(38.0, 0.0), (68.0, 70.0), (64.0, 145.0), (36.0, 210.0), (44.0, 248.0)]
    vessel = sdf.revolve(outer, smooth_profile=True)
    flute = sdf.cylinder(8.5, 215.0, center=(62.0, 0.0, 116.0)).circular_array(12).twist(0.45)
    ribs = flute.intersect(vessel.dilate(4.5), k=4.0)
    with sdf.Part(k=4.0) as p:
        p.add(vessel.hollow(10.0, open_top=True, bottom_thickness=14.0, k=2.0))
        p.add(ribs, k=4.0)
    return p.result.fit_box(box, anchor_z="min") if box else p.result
"""

_EXAMPLE_STACK_Z = """\
def build(sdf, m3d, params, box):
    foot = sdf.revolve([(56.0, 0.0), (52.0, 12.0), (24.0, 26.0)], smooth_profile=True)
    stem = sdf.cylinder(11.0, 145.0)
    shade = sdf.revolve([(88.0, 0.0), (82.0, 56.0), (54.0, 112.0)], smooth_profile=True).hollow(
        11.0, open_top=True, open_bottom=True, k=1.5
    )
    spoke = sdf.capsule((0.0, 0.0, 18.0), (81.0, 0.0, 18.0), 4.0).circular_array(3)
    hub = sdf.cylinder(15.0, 16.0, center=(0.0, 0.0, 18.0))
    shade_with_spider = shade.union(spoke, k=3.0).union(hub, k=3.0)
    lamp = sdf.stack([foot, stem, shade_with_spider], axis="z", overlap=14.0, k=5.0, start=0.0).flat_bottom(0.0)
    return lamp.fit_box(box) if box else lamp
"""

_EXAMPLE_HYBRID_M3D = """\
def build(sdf, m3d, params, box):
    pts = [(-40.0, -24.0), (40.0, -24.0), (40.0, 10.0), (14.0, 28.0), (-40.0, 28.0)]
    bracket_sdf = sdf.extrude_polygon(pts, height=18.0, bevel=2.5, align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN))
    body = sdf.to_manifold(bracket_sdf, resolution=80)
    bore = sdf.exact_cylinder(radius=5.0, height=30.0, center=(-22.0, 0.0, 9.0))
    return body - bore
"""


def get_sdk_reference() -> dict[str, Any]:
    """Return the structured, single-source AI/LLM SDK reference for ``koicad_sdf``."""
    return {
        "engine": {
            "name": "koicad-sdf",
            "version": __version__,
            "mesher": (
                "float32 two-stage B=4 narrow-band Marching Cubes (up to 8M voxels at res<=256) + "
                "crease-safe tangential relaxation + zero-level-set gradient projection + "
                "analytic trim_by_plane for clip/flat_bottom/flat_top + connected-component diagnostics "
                "-> manifold3d 4.0 watertight Manifold"
            ),
            "max_resolution": 256,
        },
        "coordinates": {
            "units": "mm",
            "up_axis": "+Z",
            "sdf_sign": "negative inside, positive outside (f(p) < 0 inside, f(p) == 0 surface)",
            "box_optional": True,
            "gltf_export": (
                "meters, +Y up (auto-converted on .glb export with crease-aware normal splitting "
                "and gated analytic SDF gradient normals; .stl and .obj stay mm, +Z up)"
            ),
        },
        "script_signature": "def build(sdf, m3d, params, box) -> SDF3 | Part | m3d.Manifold",
        "allowed_imports": sorted(ALLOWED_SDF_IMPORTS),
        "presets": sorted(SUPPORTED_SDF_PRESETS),
        "primitives": [
            "sdf.sphere(radius, center=(0,0,0), *, align=None)",
            "sdf.ellipsoid(radii, center=(0,0,0), *, align=None)",
            "sdf.box(size_or_sx, [sy, sz], *, center=(0,0,0), align=None)  # accepts box((sx,sy,sz)) OR box(sx,sy,sz)",
            "sdf.rounded_box(size, radius, center=(0,0,0), *, align=None)",
            "sdf.cylinder(radius, height, center=(0,0,0), *, align=None)",
            "sdf.capped_cone(radius_bottom, radius_top, height, center=(0,0,0), *, align=None)",
            "sdf.capsule(a, b, radius)",
            "sdf.tapered_capsule(a, b, r1, r2)",
            "sdf.torus(major_radius, minor_radius, center=(0,0,0), *, align=None)",
            "sdf.plane(normal=(0,0,1), point=(0,0,0))",
            "sdf.slab(x0=None, x1=None, y0=None, y1=None, z0=None, z1=None)",
            "sdf.spline_tube(points, radius=10.0, radii=None, closed=False, smooth_k=0.0, samples_per_seg=6)",
            "sdf.exact_box(size_or_sx, [sy, sz], *, center=(0,0,0), align=None) -> Manifold  # crisp B-Rep-like exact cube",
            "sdf.exact_cylinder(radius, height, center=(0,0,0), *, align=None, quality=32) -> Manifold  # same (radius, height) order as sdf.cylinder",
            "sdf.exact_sphere(radius, center=(0,0,0), *, align=None, quality=32) -> Manifold",
        ],
        "build123d_ergonomics": [
            "sdf.Align.MIN / sdf.Align.CENTER / sdf.Align.MAX  # pass to align=(Align.CENTER, Align.CENTER, Align.MIN)",
            "sdf.Pos(x, y, z) * sdf.Rot(rx, ry, rz) * shape  # composable right-to-left transforms on SDF3 and Manifold",
            "sdf.PolarLocations(radius, count, start_angle=0.0, *, rotate=True) / sdf.GridLocations(xs, ys, nx, ny) / sdf.Locations(*pts)",
            "with sdf.Part(k=0.0) as p: with p.on_face(target, 'top'): with p.polar(r, n): p.add(a); p.sub(exact_cyl); return p  # unified organic + exact Manifold builder",
            ".hollow(wall, *, open_top=True, open_bottom=False, bottom_thickness=None, top_thickness=None, k=0.0)  # one-line vessel/shade hollowing",
            ".perforate(pattern, *, x=None, y=None, z=None, k=2.0, overlap=2.0)  # one-line TPMS lattice window keeping solid rims",
            ".clip(x_min=..., x_max=..., y_min=..., y_max=..., z_min=..., z_max=..., k=0.0) / .flat_bottom(z=0.0) / .flat_top(z)",
            ".round_edges(radius)  # size-preserving outer edge rounding",
            ".attach_to(target, side='+x'|'-x'|'+y'|'-y'|'+z'|'-z'|'top'|'bottom'|'left'|'right'|'front'|'back', *, overlap=0.0, align='center')",
            "sdf.stack(shapes, *, axis='x'|'y'|'z', overlap=0.0, k=0.0, start=0.0, align_other='center')",
        ],
        "profiles_2d_to_3d": [
            {
                "signature": "sdf.revolve(profile_rz, *, close_to_axis=True, smooth_profile=False, samples_per_seg=6, center=(0,0,0), align=None)",
                "summary": (
                    "Revolve 2D (r, z) points (r >= 0) around +Z. "
                    "close_to_axis=True closes an open outer contour to r=0; "
                    "close_to_axis=False treats profile_rz as an explicit closed wall/ring loop."
                ),
            },
            {
                "signature": "sdf.extrude_polygon(points_2d, height, *, bevel=0.0, center=(0,0,0), align=None)",
                "summary": "Exact 2D (x, y) polygon extruded along Z with optional outer-preserving rounded bevel.",
            },
            {
                "signature": "sdf.loft_sections(sections, *, interp='catmull_rom', center=(0,0,0), align=None)",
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
            ".move(dx, dy=0.0, dz=0.0) / .at(x, y=0.0, z=0.0) / .rx(deg) / .ry(deg) / .rz(deg)",
            ".sit_on(target_sdf_or_z, *, overlap=0.0)  # place z_min onto target z_max - overlap",
            ".attach_to(target, side='+z', *, overlap=0.0, align='center')  # flush 6-direction attachment",
            ".face_center(side) -> (x, y, z)  # center of 'top'|'bottom'|'+x'|'-x'|'+y'|'-y'",
            ".fit_box(box, *, margin=0.0, keep_aspect=True, anchor_z='min')  # scale & place inside box",
            ".tight_bounds(resolution=24) -> Bounds3  # coarse numerical AABB tightening (clamped <= 32 in sandbox)",
            "sdf.stack(shapes, *, axis='z', overlap=0.0, k=0.0, start=0.0, align_other='center')",
            "sdf.stack_z(shapes, *, overlap=0.0, k=0.0, z0=0.0, center_xy=True)  # bottom-to-top declarative stack",
        ],
        "bounds_properties": {
            "sdf_properties": [
                ".bounds -> Bounds3 | None",
                ".size",
                ".center",
                ".x_min",
                ".x_max",
                ".y_min",
                ".y_max",
                ".z_min",
                ".z_max",
            ],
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
                "sdf.to_manifold(shape, box=None, *, resolution=None, clip_to_box=None, simplify_tol_mm=None, max_tris=None, keep_largest_component=False)",
            ],
            "transforms": [
                ".translate(delta) / .move(dx, dy=0, dz=0) / .at(x, y=0, z=0)",
                ".rotate(angle_deg, axis='z', center=(0,0,0)) / .rx(deg) / .ry(deg) / .rz(deg)",
                "sdf.Pos(x, y, z) * sdf.Rot(rx, ry, rz) * shape",
                ".scale(factor, center=(0,0,0))",
                ".mirror(axis='x', center=0.0)",
                ".reflect(axis='x', center=0.0)",
                ".hollow(wall, *, open_top=True, open_bottom=False, bottom_thickness=None, top_thickness=None, k=0.0)",
                ".clip(x_min=..., x_max=..., y_min=..., y_max=..., z_min=..., z_max=..., k=0.0) / .flat_bottom(z=0.0) / .flat_top(z)",
                ".round_edges(radius)",
                ".shell(thickness)",
                ".dilate(r)",
                ".erode(r)",
                ".twist(deg_per_mm)",
                ".bend(angle_deg, length, axis='x')",
                ".taper_z(scale_bottom, scale_top, z0, z1)",
                ".repeat(spacing, count=None)",
                ".circular_array(count, center=(0,0), *, start_angle=0.0, mode='auto', k=0.0)",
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
            "Define top-level def build(sdf, m3d, params, box): returning an SDF3, Part, or m3d.Manifold.",
            "Only 'math' and 'typing' may be imported; no while loops, class defs, dunder access, or attribute mutation.",
            "Resolution is capped at 256 (narrow-band up to 8M voxels); profile_rz / extrude_polygon <= 256 pts; loft_sections <= 32 sections; SDF DAG cost <= 1024.",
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

    lines.extend(["", "## `build123d`-Style Ergonomics", ""])
    for item in data.get("build123d_ergonomics", []):
        lines.append(f"- `{item}`")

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
