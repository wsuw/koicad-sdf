"""Cookbook 02 — Declaratively Stacked Organic Table Lamp (koicad-sdf v2.1)."""


def build(sdf, m3d, params, box):
    foot = sdf.revolve(
        [(56.0, 0.0), (52.0, 12.0), (24.0, 26.0)],
        smooth_profile=True,
    )
    stem = sdf.cylinder(11.0, 145.0)
    shade = sdf.revolve(
        [(88.0, 0.0), (82.0, 56.0), (54.0, 112.0)],
        smooth_profile=True,
    ).hollow(11.0, open_top=True, open_bottom=True, k=1.5)
    # 3-spoke spider frame connecting the hollow shade rim to the central stem
    spoke = sdf.capsule((0.0, 0.0, 18.0), (81.0, 0.0, 18.0), 4.0).circular_array(3)
    hub = sdf.cylinder(15.0, 16.0, center=(0.0, 0.0, 18.0))
    shade_with_spider = shade.union(spoke, k=3.0).union(hub, k=3.0)

    lamp = sdf.stack(
        [foot, stem, shade_with_spider],
        axis="z",
        overlap=14.0,
        k=5.0,
        start=0.0,
    ).flat_bottom(0.0)

    return lamp.fit_box(box, anchor_z="min") if box else lamp
