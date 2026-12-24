"""Sculpted Nordic ceramic water mug showcasing koicad-sdf v2.2 surface quality.

Highlights:
- Smooth revolved vessel body with gentle ergonomic belly and rounded drinking lip
- Oval-section sculpted D-handle smoothly filleted into the mug wall (trimmed flush inside)
- Exact analytic flat bottom via ``Part.flat_bottom(0.0)`` (``trim_by_plane``)
- Crisp recessed circular foot ring via ``sdf.exact_cylinder`` with crease-split normals
"""


def build(sdf, m3d, params, box):
    height = float(params.get("height", 100.0))
    wall = float(params.get("wall", 6.2))
    floor = float(params.get("floor", 10.0))
    foot_recess_r = float(params.get("foot_recess_r", 26.5))
    foot_recess_depth = float(params.get("foot_recess_depth", 2.0))

    # 1. Outer vessel profile (r, z) in mm.
    # Extends 5 mm below z=0 so Marching Cubes crosses z=0 cleanly before
    # Part.flat_bottom(0.0) slices a mirror-flat analytic plane at z=0.000.
    lip_z = height - 0.5 * wall
    outer_profile = [
        (34.5, -5.0),
        (35.0, 2.5),
        (36.2, 7.5),
        (40.4, 22.0),
        (42.8, 46.0),
        (42.0, 69.0),
        (40.9, 86.0),
        (41.2, lip_z - 2.5),
        (40.4, lip_z + 0.5),
    ]
    outer_body = sdf.revolve(
        outer_profile,
        close_to_axis=True,
        smooth_profile=True,
        samples_per_seg=8,
    )

    # Rounded ceramic drinking lip torus bridging outer (r=41.4) and inner walls.
    lip_r_mid = 41.4 - 0.5 * wall
    lip_ring = sdf.torus(lip_r_mid, 0.5 * wall, center=(0.0, 0.0, lip_z))

    # 2. Ergonomic oval-section ceramic D-handle.
    # Anchors pass into the wall and are trimmed completely flush by the inner cavity.
    handle_pts = [
        (37.0, 0.0, 79.0),
        (55.5, 0.0, 82.0),
        (70.5, 0.0, 67.5),
        (71.0, 0.0, 45.5),
        (61.5, 0.0, 27.0),
        (36.5, 0.0, 23.0),
    ]
    handle_radii = [6.4, 5.5, 5.0, 4.9, 5.3, 6.4]
    handle = sdf.spline_tube(
        handle_pts,
        radii=handle_radii,
        smooth_k=1.8,
        samples_per_seg=6,
    ).scale((1.0, 0.78, 1.0))

    # 3. Smooth revolved inner water cavity with tangent-continuous bowl floor.
    inner_profile = [
        (19.0, floor),
        (25.0, floor + 0.5),
        (29.8, floor + 2.5),
        (33.0, floor + 6.5),
        (34.4, 22.0),
        (36.6, 46.0),
        (35.8, 69.0),
        (34.7, 86.0),
        (41.4 - wall, lip_z),
        (41.4 - wall, height + 14.0),
    ]
    inner_cavity = sdf.revolve(
        inner_profile,
        close_to_axis=True,
        smooth_profile=True,
        samples_per_seg=8,
    )

    # 4. Hybrid assembly: organic shell + handle -> smooth cavity -> exact analytic flat base & foot ring.
    foot_well = sdf.exact_cylinder(
        foot_recess_r,
        foot_recess_depth * 2.0,
        center=(0.0, 0.0, 0.0),
        quality=96,
    )

    with sdf.Part(k=2.0) as p:
        p.add(outer_body)
        p.add(lip_ring, k=2.5)
        p.add(handle, k=5.5)
        p.sub(inner_cavity, k=0.6)
        p.flat_bottom(0.0)
        p.sub(foot_well)

    return p
