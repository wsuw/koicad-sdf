"""Cookbook 04 — Helical Fluted Ceramic Vase (koicad-sdf v2.1)."""


def build(sdf, m3d, params, box):
    outer = [(38.0, 0.0), (68.0, 70.0), (64.0, 145.0), (36.0, 210.0), (44.0, 248.0)]
    vessel = sdf.revolve(outer, smooth_profile=True)
    flute = sdf.cylinder(8.5, 215.0, center=(62.0, 0.0, 116.0)).circular_array(12).twist(0.45)
    ribs = flute.intersect(vessel.dilate(4.5), k=4.0)

    with sdf.Part(k=4.0) as p:
        p.add(vessel.hollow(10.0, open_top=True, bottom_thickness=14.0, k=2.0))
        p.add(ribs, k=4.0)

    vase = p.result.flat_bottom(0.0)
    return vase.fit_box(box, anchor_z="min") if box else vase
