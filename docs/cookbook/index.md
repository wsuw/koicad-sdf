# 实战案例图鉴（Cookbook）

本页收录 **5 个由浅入深的真实可运行案例**（源码均位于仓库 `examples/` 目录）。每个案例都经过 `koicad-sdf build` 真实编译与 Blender Cycles 渲染质检——点击卡片标签即可在 **Cycles 渲染图** 与 **360° 交互式 3D `.glb` 视口** 之间自由切换。

---

## 1. 入门：混合有机支架 + 精确安装孔

**核心知识点**：`extrude_polygon(bevel=...)`、`with sdf.Part(k=3.5)`、`p.on_face(...)`、`p.locations(...)`、`sdf.exact_cylinder`。

- **实测指标**（`res=88`）：耗时 `0.13 s` ｜ `2,370` 三角面 ｜ 平均残差 `0.0079 mm` ｜ `num_components = 1` ｜ 水密 ✅

=== "Cycles 渲染图"

    ![混合有机支架](../assets/images/01_hybrid_bracket.png)

=== "3D 交互预览（可拖拽旋转）"

    <model-viewer class="koicad-viewer" src="../assets/models/01_hybrid_bracket.glb" poster="../assets/images/01_hybrid_bracket.png" camera-controls auto-rotate shadow-intensity="0.8" exposure="1.0" alt="混合有机支架 3D 模型"></model-viewer>

```python title="examples/01_hybrid_bracket.py"
def build(sdf, m3d, params, box):
    pts = [(-48.0, -28.0), (48.0, -28.0), (48.0, 12.0), (16.0, 32.0), (-48.0, 32.0)]
    plate = sdf.extrude_polygon(
        pts, height=16.0, bevel=3.0,
        align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN),
    )
    boss = sdf.cylinder(18.0, 24.0, align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN))

    with sdf.Part(k=3.5) as p:
        p.add(plate)
        with p.on_face(plate, "top", offset=-2.0):
            p.add(boss)

        with p.on_face(plate, "bottom", offset=-2.0):
            p.sub(sdf.exact_cylinder(8.5, 44.0, align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN), quality=48))
            with p.locations(sdf.Locations((-30.0, -10.0, 0.0), (30.0, -10.0, 0.0), (-30.0, 14.0, 0.0))):
                p.sub(sdf.exact_cylinder(4.2, 24.0, align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN), quality=36))

    return p
```

---

## 2. 进阶：多段声明式堆叠台灯 { #stacked-lamp }

**核心知识点**：`revolve(smooth_profile=True)`、`.hollow(open_top=True, open_bottom=True)`、3 辐灯罩支架（避免浮空连通性陷阱）、`sdf.stack(axis="z")`。

- **实测指标**（`res=96`）：耗时 `0.63 s` ｜ `13,426` 三角面 ｜ 平均残差 `0.0121 mm` ｜ `num_components = 1` ｜ 水密 ✅

=== "Cycles 渲染图"

    ![多段声明式堆叠台灯](../assets/images/02_stacked_lamp.png)

=== "3D 交互预览（可拖拽旋转）"

    <model-viewer class="koicad-viewer" src="../assets/models/02_stacked_lamp.glb" poster="../assets/images/02_stacked_lamp.png" camera-controls auto-rotate shadow-intensity="0.8" exposure="1.0" alt="多段堆叠台灯 3D 模型"></model-viewer>

```python title="examples/02_stacked_lamp.py"
def build(sdf, m3d, params, box):
    foot = sdf.revolve([(56.0, 0.0), (52.0, 12.0), (24.0, 26.0)], smooth_profile=True)
    stem = sdf.cylinder(11.0, 145.0)
    shade = sdf.revolve([(88.0, 0.0), (82.0, 56.0), (54.0, 112.0)], smooth_profile=True).hollow(
        11.0, open_top=True, open_bottom=True, k=1.5
    )
    # 3 辐内支撑把中空灯罩与中央灯杆连成单一刚性整体（保证 num_components == 1）
    spoke = sdf.capsule((0.0, 0.0, 18.0), (81.0, 0.0, 18.0), 4.0).circular_array(3)
    hub = sdf.cylinder(15.0, 16.0, center=(0.0, 0.0, 18.0))
    shade_with_spider = shade.union(spoke, k=3.0).union(hub, k=3.0)

    lamp = sdf.stack([foot, stem, shade_with_spider], axis="z", overlap=14.0, k=5.0, start=0.0).flat_bottom(0.0)
    return lamp.fit_box(box, anchor_z="min") if box else lamp
```

---

## 3. 进阶：Catmull-Rom 扭转放样雕塑器皿

**核心知识点**：`loft_sections(..., interp="catmull_rom")` 跨矩形/椭圆截面渐变扭转（`angle_deg` + `offset`）、`.hollow(bottom_thickness=16.0)`。

- **实测指标**（`res=96`）：耗时 `0.40 s` ｜ `13,576` 三角面 ｜ 平均残差 `0.0131 mm` ｜ `num_components = 1` ｜ 水密 ✅

=== "Cycles 渲染图"

    ![Catmull-Rom 扭转放样雕塑器皿](../assets/images/03_twisted_loft_vessel.png)

=== "3D 交互预览（可拖拽旋转）"

    <model-viewer class="koicad-viewer" src="../assets/models/03_twisted_loft_vessel.glb" poster="../assets/images/03_twisted_loft_vessel.png" camera-controls auto-rotate shadow-intensity="0.8" exposure="1.0" alt="扭转放样雕塑器皿 3D 模型"></model-viewer>

```python title="examples/03_twisted_loft_vessel.py"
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
```

---

## 4. 进阶：螺旋浮雕棱纹陶艺花瓶 { #fluted-vase }

**核心知识点**：`circular_array(12).twist(0.45)` 螺旋浮雕、用 `flute.intersect(vessel.dilate(4.5), k=4.0)` 让棱纹自然贴合瓶腹收尖。

- **实测指标**（`res=96`）：耗时 `0.54 s` ｜ `32,218` 三角面 ｜ 平均残差 `0.0071 mm` ｜ `num_components = 1` ｜ 水密 ✅

=== "Cycles 渲染图"

    ![螺旋浮雕棱纹陶艺花瓶](../assets/images/04_fluted_vase.png)

=== "3D 交互预览（可拖拽旋转）"

    <model-viewer class="koicad-viewer" src="../assets/models/04_fluted_vase.glb" poster="../assets/images/04_fluted_vase.png" camera-controls auto-rotate shadow-intensity="0.8" exposure="1.0" alt="螺旋浮雕棱纹花瓶 3D 模型"></model-viewer>

```python title="examples/04_fluted_vase.py"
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
```

---

## 5. 大师级：仿生珊瑚水母雕塑灯 { #coral-medusa }

**核心知识点全集**：`revolve` + `.hollow()` + `.perforate(gyroid)` + `spline_tube().circular_array(6).twist()` + `loft_sections().dilate(1.6)` + `with p.on_face(...)` + `with p.polar(...)` + 底部 `exact_cylinder` / `exact_box` 阶梯灯座沉孔与隐藏出线槽。

- **实测指标**（`res=128`，受益于 DAG 缓存与窄带网格化）：耗时 `7.17 s` ｜ `106,364` 三角面 ｜ 平均残差 **`0.0055 mm`（5.5 微米）** ｜ 最大残差 `0.328 mm` ｜ `num_components = 1` ｜ 水密 ✅

=== "Cycles 渲染图"

    ![仿生珊瑚水母雕塑灯](../assets/images/05_coral_medusa_hero.png)

=== "四分之一剖切图（内部结构）"

    ![仿生珊瑚水母雕塑灯四分之一剖切图](../assets/images/05_coral_medusa_cutaway.png)

=== "3D 交互预览（可拖拽旋转）"

    <model-viewer class="koicad-viewer" src="../assets/models/05_coral_medusa_lantern.glb" poster="../assets/images/05_coral_medusa_hero.png" camera-controls auto-rotate shadow-intensity="0.8" exposure="1.0" alt="仿生珊瑚水母雕塑灯 3D 模型"></model-viewer>

```python title="examples/coral_medusa_lantern.py"
def build(sdf, m3d, params, box):
    num_ribs = int(params.get("num_ribs", 6))
    twist_deg_per_mm = float(params.get("twist_deg_per_mm", 0.32))

    # 1. 莲座底座
    pedestal = sdf.revolve(
        [(68.0, 0.0), (71.0, 9.0), (61.0, 21.0), (44.0, 35.0), (47.0, 44.0)],
        smooth_profile=True, samples_per_seg=4,
    )
    base_lobes = sdf.ellipsoid((16.0, 8.5, 11.0), center=(63.0, 0.0, 10.0)).circular_array(num_ribs * 2)
    pedestal = pedestal.union(base_lobes, k=4.5).flat_bottom(0.0)

    # 2. 双曲中空器身 + 一行 Gyroid 珊瑚镂空窗
    vessel_outer = sdf.revolve(
        [(45.0, 32.0), (64.0, 62.0), (77.0, 114.0), (70.0, 164.0), (48.0, 198.0), (55.0, 224.0)],
        smooth_profile=True, samples_per_seg=5,
    )
    vessel = vessel_outer.hollow(11.5, open_top=True, open_bottom=True, k=2.0).perforate(
        sdf.gyroid(period=34.0, thickness=5.8), z=(68.0, 174.0), k=2.0,
    )
    lip_ring = sdf.torus(52.5, 5.8, center=(0.0, 0.0, 222.0))

    # 3. 6 股螺旋外骨骼藤蔓（先阵列后扭转，零接缝）
    rib_specs = [
        (65.0, 10.0, 8.2), (49.0, 38.0, 6.6), (68.0, 72.0, 6.6),
        (82.0, 116.0, 7.2), (75.0, 162.0, 6.2), (53.0, 198.0, 5.6), (56.5, 223.0, 5.4),
    ]
    exoskeleton = (
        sdf.spline_tube([(r, 0.0, z) for r, z, _ in rib_specs], radii=[tr for _, _, tr in rib_specs],
                        smooth_k=3.5, samples_per_seg=5)
        .circular_array(num_ribs).twist(twist_deg_per_mm)
    )

    # 4. 放样圆顶花瓣 + 内腔水滴导光芯
    petal_core = sdf.loft_sections([
        {"z": 0.0,  "ellipse": (5.4, 12.5), "offset": (0.0, 0.0)},
        {"z": 14.0, "ellipse": (5.0, 17.5), "offset": (10.5, 0.0)},
        {"z": 29.0, "ellipse": (4.0, 13.5), "offset": (23.0, 0.0)},
        {"z": 40.0, "ellipse": (2.6, 5.8),  "offset": (31.5, 0.0)},
        {"z": 43.0, "ellipse": (1.4, 2.6),  "offset": (33.5, 0.0)},
    ], interp="catmull_rom").dilate(1.6)
    petal_phase_deg = ((twist_deg_per_mm * 222.0) % (360.0 / num_ribs)) + (180.0 / num_ribs)

    inner_spire = sdf.revolve(
        [(28.0, 32.0), (24.0, 56.0), (17.0, 92.0), (22.0, 128.0), (12.5, 160.0), (0.0, 178.0)],
        smooth_profile=True, samples_per_seg=4,
    )

    # 5. 统一声明式 Part：有机组装 + 嵌套花瓣定位 + 底部精确灯座沉孔与走线槽
    with sdf.Part(k=4.0) as p:
        p.add(pedestal)
        p.add(vessel, k=4.5)
        p.add(lip_ring, k=3.5)
        p.add(exoskeleton, k=4.5)
        p.add(inner_spire, k=4.0)

        with p.on_face(vessel_outer, "top", offset=-10.0):
            with p.polar(radius=51.5, count=num_ribs, start_angle=petal_phase_deg):
                p.add(petal_core, k=3.8)

        p.flat_bottom(0.0)

        with p.on_face(pedestal, "bottom", offset=2.0):
            p.sub(sdf.exact_cylinder(16.0, 24.0, align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN), quality=48))
            p.sub(sdf.exact_cylinder(9.0, 44.0, align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN), quality=36))
            p.sub(sdf.exact_box(76.0, 8.0, 9.0, align=(sdf.Align.MIN, sdf.Align.CENTER, sdf.Align.MIN)))

    return p
```
