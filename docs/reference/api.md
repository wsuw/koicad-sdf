# API 完整速查手册（v2.3）

运行时也可以随时通过 `uv run koicad-sdf doc --format markdown` 或 `koicad_sdf.get_sdk_reference()` 拉取机器可读的实时契约。

---

## 1. 声明式对齐、变换与 `Part` 上下文

| 符号 | 签名与说明 |
|---|---|
| `sdf.Align` | `Align.MIN` / `Align.CENTER` / `Align.MAX`，可传入原语 `align=(ax, ay, az)` |
| `sdf.Pos` / `sdf.Rot` | `Pos(x, y, z) * Rot(rx, ry, rz) * shape`（右向左作用，同时支持 `SDF3`、`LocationSet`、`Manifold`） |
| `sdf.Locations` | `Locations(p1, p2, ...) * shape`（2D/3D 点或 `Transform` 列表） |
| `sdf.PolarLocations` | `PolarLocations(radius, count, start_angle=0.0, *, angle=360.0, rotate=True, center=(0,0,0))` |
| `sdf.GridLocations` | `GridLocations(x_spacing, y_spacing, x_count, y_count, *, z=0.0, center=(0,0), align=(CENTER, CENTER))` |
| `sdf.Part` | `with sdf.Part(k=0.0) as p:`，支持 `p.add` / `p.sub` (`.cut`) / `p.intersect` (`.keep`) / `p.clip` / `p.flat_bottom` / `p.flat_top`，自动兼容有机 `SDF3` 与精确 `Manifold` |
| `Part` 局部上下文 | `p.on_face(target, side, offset=0.0)`、`p.polar(...)`、`p.grid(...)`、`p.at(x, y, z)`、`p.locations(loc)` |
| `Part` 输出 | 直接 `return p`（自动网格化 + 精确布尔）、`p.result`（纯 `SDF3`）或 `p.to_manifold(...)` |

---

## 2. 2D → 3D 造型原语

| 函数 | 关键参数 | 说明 |
|---|---|---|
| `sdf.revolve` | `(profile_rz, *, close_to_axis=True, smooth_profile=False, samples_per_seg=6, center=(0,0,0), align=None)` | 2D `(r, z)` 轮廓绕 `+Z` 旋转成体 |
| `sdf.extrude_polygon` | `(points_2d, height, *, bevel=0.0, center=(0,0,0), align=None)` | 2D `(x, y)` 多边形沿 Z 拉伸（支持保外尺寸倒角） |
| `sdf.loft_sections` | `(sections, *, interp="catmull_rom", center=(0,0,0), align=None)` | 多截面放样，每层支持 `circle`/`ellipse`/`rect`+`radius`/`polygon` + `offset` + `angle_deg` |
| `sdf.spline_tube` | `(points, radius=10.0, radii=None, closed=False, smooth_k=0.0, samples_per_seg=6)` | 沿 3D 样条路径生成等径或变径有机管体 |

---

## 3. 基础 3D 原语与 TPMS 晶格

| 函数 | 签名 | 是否有界 |
|---|---|---|
| `sdf.box` | `box(size_or_sx, [sy, sz], *, center=(0,0,0), align=None)` | 有界 |
| `sdf.rounded_box` | `rounded_box(size, radius, center=(0,0,0), *, align=None)` | 有界 |
| `sdf.sphere` | `sphere(radius, center=(0,0,0), *, align=None)` | 有界 |
| `sdf.ellipsoid` | `ellipsoid(radii, center=(0,0,0), *, align=None)` | 有界 |
| `sdf.cylinder` | `cylinder(radius, height, center=(0,0,0), *, align=None)` | 有界 |
| `sdf.capped_cone` | `capped_cone(radius_bottom, radius_top, height, center=(0,0,0), *, align=None)` | 有界 |
| `sdf.capsule` / `tapered_capsule` | `capsule(a, b, radius)` / `tapered_capsule(a, b, r1, r2)` | 有界 |
| `sdf.torus` | `torus(major_radius, minor_radius, center=(0,0,0), *, align=None)` | 有界 |
| `sdf.plane` / `sdf.slab` | `plane(normal, point)` / `slab(x0, x1, y0, y1, z0, z1)` | 无界 / 半有界 |
| `sdf.gyroid` / `schwarz_p` / `diamond_tpms` | `(period=20.0, thickness=3.0)` | 无界（需裁剪或配合 `.perforate()`） |

---

## 4. `SDF3` 方法：布尔、表面、布局与变形

| 分类 | 方法 |
|---|---|
| **布尔运算** | `a \| b`、`a - b`、`a & b`、`.union(b, k)`、`.diff(b, k)`、`.intersect(b, k)`、`sdf.union_all(shapes, k)` |
| **掏空与穿孔** | `.hollow(wall, *, open_top=True, open_bottom=False, bottom_thickness=None, top_thickness=None, k=0.0)`、`.perforate(pattern, *, x=None, y=None, z=None, k=2.0, overlap=2.0)` |
| **表面与裁剪** | `.dilate(r)`、`.erode(r)`、`.shell(t)`、`.round_edges(r)`、`.clip(x_min=..., z_max=..., k=0.0)`、`.flat_bottom(z=0.0)`、`.flat_top(z)` |
| **刚体变换** | `.translate(d)` / `.move(dx, dy, dz)` / `.at(x, y, z)`、`.rotate(deg, axis, center)` / `.rx` / `.ry` / `.rz`、`.scale(f, center)`、`.mirror(axis)`、`.reflect(axis)` |
| **声明式排版** | `.align(x, y, z, to)`、`.center_xy()`、`.sit_on(target, overlap)`、`.attach_to(target, side, overlap, align)`、`.fit_box(box, margin, keep_aspect, anchor_z)`、`sdf.stack(shapes, axis, overlap, k, start)`、`sdf.stack_z(...)` |
| **包围盒查询** | `.bounds`、`.size`、`.center`、`.x_min`/`.x_max`/`.y_min`/`.y_max`/`.z_min`/`.z_max`、`.face_center(side)`、`.tight_bounds(resolution=24)` |
| **阵列与变形** | `.circular_array(count, center=(0,0), *, start_angle=0.0, mode="auto", k=0.0)`、`.repeat(spacing, count)`、`.twist(deg_per_mm)`、`.bend(angle_deg, length, axis)`、`.taper_z(sb, st, z0, z1)`、`.noise(amplitude_mm, freq_mm, seed)` |

---

## 5. 精确 `Manifold` 混合接口

| 函数 / 方法 | 说明 |
|---|---|
| `sdf.exact_cylinder(radius, height, center=(0,0,0), *, align=None, quality=32)` | 与 `sdf.cylinder` 参数顺序一致的精确圆柱流形 |
| `sdf.exact_box(size_or_sx, [sy, sz], *, center=(0,0,0), align=None)` | 精确立方体流形 |
| `sdf.exact_sphere(radius, center=(0,0,0), *, align=None, quality=32)` | 精确球体流形 |
| `sdf.to_manifold(shape, box=None, *, resolution=None, keep_largest_component=False, ...)` | 在脚本内手动将 `SDF3` 网格化为 `m3d.Manifold` |
| `m3d.Manifold` / `m3d.CrossSection` | 支持 `+` / `-` / `^`、`translate`、`rotate`、`scale`、`hull`、`simplify`、`split_by_plane`、`decompose` |
