# 第 6 课：一排与一圈——批量阵列

如果要画 6 个均匀围成一圈的螺丝孔、12 根环绕花瓶的竖向棱纹，或者 3×4 的网格凸点，千万别复制粘贴 12 遍代码——用**定位阵列**一行搞定！

---

## 1. 围成一圈：`PolarLocations`

只需要告诉它**半径 `radius`** 和**数量 `count`**，再乘以任意形状，就能均匀排出一整圈：

```python
# 在半径 36mm 的圆周上均匀放 6 根圆柱，默认每个对象自动朝向圆心外侧旋转
ring = sdf.PolarLocations(radius=36.0, count=6) * sdf.cylinder(4.5, 20.0)

# 想整体错开 30°？加一个 start_angle=30.0
ring_shifted = sdf.PolarLocations(radius=36.0, count=6, start_angle=30.0) * sdf.box(10.0, 6.0, 20.0)
```

---

## 2. 排成一排或方阵：`GridLocations` 与 `Locations`

```python
# 矩形阵列：X 间距 24mm、Y 间距 18mm，共 3 列 × 2 行（默认整体居中）
pegs = sdf.GridLocations(24.0, 18.0, 3, 2) * sdf.cylinder(4.0, 16.0)

# 不规则的几个指定点：直接把坐标列给 Locations
holes = sdf.Locations((-30.0, -10.0, 0.0), (30.0, -10.0, 0.0), (0.0, 22.0, 0.0)) * sdf.cylinder(4.0, 20.0)
```

---

## 3. 实战演练：8 行代码造一个 6 孔法兰盘

把圆形底盘、中心凸台、中心通孔和一圈 6 个螺栓孔组合在一起：

```python title="flange.py"
def build(sdf, m3d, params, box):
    disc = sdf.cylinder(50.0, 12.0, align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN))
    hub  = sdf.cylinder(22.0, 26.0, align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN))

    body = disc.union(hub, k=3.0)
    center_hole = sdf.cylinder(10.0, 40.0, center=(0.0, 0.0, 13.0))
    bolt_holes  = sdf.PolarLocations(radius=36.0, count=6) * sdf.cylinder(4.5, 30.0, center=(0.0, 0.0, 6.0))

    return (body - center_hole - bolt_holes).flat_bottom(0.0)
```

![第 6 课：6 孔圆形法兰盘](../assets/images/learn06_flange.png)

---

## 4. 大数量环绕花纹：`.circular_array()`

当你需要环绕复制**很多份**（例如 12 道花瓶棱纹、24 瓣底盘波浪）时，还可以用 `.circular_array(count)`：

```python
# 把位于 (62, 0, 100) 的一根圆柱，绕原点 Z 轴快速复制成 12 根
ribs = sdf.cylinder(8.0, 180.0, center=(62.0, 0.0, 100.0)).circular_array(12)

# 也支持起始角偏置和相邻光滑融合
ribs_smooth = sdf.sphere(12.0, center=(40.0, 0.0, 0.0)).circular_array(8, start_angle=22.5, k=3.0)
```

!!! tip "`PolarLocations` vs `.circular_array()` 怎么选？"
    - 元件原本画在**原点**，想把它摆到半径 `r` 的圆周上 → 用 **`PolarLocations(r, count) * shape`**（最直观）。
    - 元件已经画在**偏离原点的位置**（或还要接 `.twist()` 做螺旋扭转）→ 用 **`shape.circular_array(count)`**（数量多时速度极快）。

---

**下一课**：当零件越来越多时，用 `with sdf.Part()` 让代码清爽整洁，并学会切出刀锋般锐利的机械孔 → [第 7 课：用 `Part` 组织作品与锐边打孔](07_part_and_exact_holes.md)
