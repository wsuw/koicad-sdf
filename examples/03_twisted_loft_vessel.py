"""Cookbook 03 — Catmull-Rom Twisted Lofted Sculpture (koicad-sdf v2.1)."""


def build(sdf, m3d, params, box):
    outer = sdf.loft_sections(
        [
            {"z": 0.0,   "rect": (108.0, 74.0), "radius": 20.0, "angle_deg": 0.0},
            {"z": 62.0,  "ellipse": (72.0, 44.0),               "angle_deg": 28.0, "offset": (8.0, 4.0)},
            {"z": 128.0, "rect": (102.0, 56.0), "radius": 18.0, "angle_deg": 56.0, "offset": (-6.0, 6.0)},
            {"z": 192.0, "ellipse": (62.0, 38.0),               "angle_deg": 84.0, "offset": (0.0, 0.0)},
        ],
        interp="catmull_rom",
    )
    sculpture = outer.hollow(11.0, open_top=True, bottom_thickness=16.0, k=2.0).flat_bottom(0.0)
    return sculpture.fit_box(box, anchor_z="min") if box else sculpture
