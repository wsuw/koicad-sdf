"""Biomimetic Coral-Medusa Sculptural Lantern — v4 (build123d-style koicad-sdf v2.1).

Showcases the streamlined build123d-style ergonomics:
  - `.hollow()` + `.perforate(gyroid, z=...)` for one-line trabecular coral windows
  - Safe `.circular_array(..., start_angle=...)` + `.twist()`
  - Nested `with p.on_face(...)` and `with p.polar(...)` placement contexts
  - Unified `with sdf.Part(k=4.0) as p:` combining organic SDF3 & exact `Manifold` cuts
"""


def build(sdf, m3d, params, box):
    num_ribs = int(params.get("num_ribs", 6))
    twist_deg_per_mm = float(params.get("twist_deg_per_mm", 0.32))
    gyroid_period = float(params.get("gyroid_period", 34.0))
    gyroid_thickness = float(params.get("gyroid_thickness", 5.8))
    include_precision_cuts = bool(params.get("include_precision_cuts", True))

    # 1. Sculpted lotus pedestal base (z = 0 .. 44 mm)
    pedestal = sdf.revolve(
        [(68.0, 0.0), (71.0, 9.0), (61.0, 21.0), (44.0, 35.0), (47.0, 44.0)],
        smooth_profile=True,
        samples_per_seg=4,
    )
    base_lobes = sdf.ellipsoid((16.0, 8.5, 11.0), center=(63.0, 0.0, 10.0)).circular_array(
        num_ribs * 2
    )
    pedestal = pedestal.union(base_lobes, k=4.5).flat_bottom(0.0)

    # 2. Hollow double-curved vessel with one-line Gyroid coral lattice window
    vessel_outer = sdf.revolve(
        [(45.0, 32.0), (64.0, 62.0), (77.0, 114.0), (70.0, 164.0), (48.0, 198.0), (55.0, 224.0)],
        smooth_profile=True,
        samples_per_seg=5,
    )
    vessel = vessel_outer.hollow(11.5, open_top=True, open_bottom=True, k=2.0).perforate(
        sdf.gyroid(period=gyroid_period, thickness=gyroid_thickness),
        z=(68.0, 174.0),
        k=2.0,
    )
    lip_ring = sdf.torus(52.5, 5.8, center=(0.0, 0.0, 222.0))

    # 3. 6-fold helical biomimetic exoskeleton tendrils
    rib_specs = [
        (65.0, 10.0, 8.2),
        (49.0, 38.0, 6.6),
        (68.0, 72.0, 6.6),
        (82.0, 116.0, 7.2),
        (75.0, 162.0, 6.2),
        (53.0, 198.0, 5.6),
        (56.5, 223.0, 5.4),
    ]
    exoskeleton = (
        sdf.spline_tube(
            [(r, 0.0, z) for r, z, _ in rib_specs],
            radii=[tr for _, _, tr in rib_specs],
            smooth_k=3.5,
            samples_per_seg=5,
        )
        .circular_array(num_ribs)
        .twist(twist_deg_per_mm)
    )

    # 4. Lofted lotus/medusa crown petal (placed declaratively via p.on_face + p.polar)
    petal_core = sdf.loft_sections(
        [
            {"z": 0.0,  "ellipse": (5.4, 12.5), "offset": (0.0, 0.0)},
            {"z": 14.0, "ellipse": (5.0, 17.5), "offset": (10.5, 0.0)},
            {"z": 29.0, "ellipse": (4.0, 13.5), "offset": (23.0, 0.0)},
            {"z": 40.0, "ellipse": (2.6, 5.8),  "offset": (31.5, 0.0)},
            {"z": 43.0, "ellipse": (1.4, 2.6),  "offset": (33.5, 0.0)},
        ],
        interp="catmull_rom",
    ).dilate(1.6)
    petal_phase_deg = ((twist_deg_per_mm * 222.0) % (360.0 / num_ribs)) + (180.0 / num_ribs)

    # 5. Internal organic diffuser spire
    inner_spire = sdf.revolve(
        [(28.0, 32.0), (24.0, 56.0), (17.0, 92.0), (22.0, 128.0), (12.5, 160.0), (0.0, 178.0)],
        smooth_profile=True,
        samples_per_seg=4,
    )

    # 6. Unified declarative Part: organic SDF + nested contexts + exact Manifold cuts
    with sdf.Part(k=4.0) as p:
        p.add(pedestal)
        p.add(vessel, k=4.5)
        p.add(lip_ring, k=3.5)
        p.add(exoskeleton, k=4.5)
        p.add(inner_spire, k=4.0)

        with p.on_face(vessel_outer, "top", offset=-10.0):
            with p.polar(radius=51.5, count=num_ribs, start_angle=petal_phase_deg):
                p.add(petal_core, k=3.8)

        # Ensure smooth unions never bulge below Z=0 seating plane
        p.flat_bottom(0.0)

        if include_precision_cuts:
            with p.on_face(pedestal, "bottom", offset=2.0):
                # Precision stepped LED socket counterbore + wire bore + hidden cord channel
                p.sub(
                    sdf.exact_cylinder(
                        16.0, 24.0,
                        align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN),
                        quality=48,
                    )
                )
                p.sub(
                    sdf.exact_cylinder(
                        9.0, 44.0,
                        align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN),
                        quality=36,
                    )
                )
                p.sub(
                    sdf.exact_box(
                        76.0, 8.0, 9.0,
                        align=(sdf.Align.MIN, sdf.Align.CENTER, sdf.Align.MIN),
                    )
                )

    if box is not None:
        organic = p.result.flat_bottom(0.0).fit_box(box, anchor_z="min")
        return organic
    return p
