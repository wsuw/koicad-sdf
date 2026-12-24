"""Cookbook 01 — Hybrid Organic Bracket + Exact Mounting Bores (koicad-sdf v2.1)."""


def build(sdf, m3d, params, box):
    pts = [(-48.0, -28.0), (48.0, -28.0), (48.0, 12.0), (16.0, 32.0), (-48.0, 32.0)]
    plate = sdf.extrude_polygon(
        pts,
        height=16.0,
        bevel=3.0,
        align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN),
    )
    boss = sdf.cylinder(
        18.0,
        24.0,
        align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN),
    )

    with sdf.Part(k=3.5) as p:
        p.add(plate)
        with p.on_face(plate, "top", offset=-2.0):
            p.add(boss)

        # Precision B-Rep-like cuts via exact_cylinder inside the same Part
        with p.on_face(plate, "bottom", offset=-2.0):
            p.sub(
                sdf.exact_cylinder(
                    8.5, 44.0,
                    align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN),
                    quality=48,
                )
            )
            with p.locations(sdf.Locations((-30.0, -10.0, 0.0), (30.0, -10.0, 0.0), (-30.0, 14.0, 0.0))):
                p.sub(
                    sdf.exact_cylinder(
                        4.2, 24.0,
                        align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN),
                        quality=36,
                    )
                )

    return p
