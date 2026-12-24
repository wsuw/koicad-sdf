# 第 2 课：认识 8 种基础积木

所有复杂的 3D 作品，都是从最简单的基础几何体起步的。本课介绍 8 种最常用的基础积木——每一种都只需 1 行代码。

---

## 1. 常见 8 种积木一览

```python
def build(sdf, m3d, params, box):
    # 1. 长方体 / 立方体
    a = sdf.box(80.0, 50.0, 20.0)         # 长 80, 宽 50, 高 20
    cube = sdf.box(40.0)                  # 边长 40 的正方体

    # 2. 圆角长方体（自带平滑棱角，外尺寸依然精确是 80×50×20）
    b = sdf.rounded_box((80.0, 50.0, 20.0), radius=5.0)

    # 3. 球体
    c = sdf.sphere(25.0)                  # 半径 25mm（直径 50mm）

    # 4. 椭球（三个方向半径分别指定）
    d = sdf.ellipsoid((40.0, 24.0, 16.0)) # 类似鹅卵石

    # 5. 圆柱（注意顺序：先半径 radius，后高度 height）
    e = sdf.cylinder(20.0, 60.0)          # 半径 20mm，高 60mm

    # 6. 圆台 / 截顶圆锥（底半径、顶半径、高度）
    f = sdf.capped_cone(30.0, 14.0, 50.0)

    # 7. 圆环 / 甜甜圈（大半径 = 中心到管心，小半径 = 管子粗细）
    g = sdf.torus(major_radius=35.0, minor_radius=8.0)

    # 8. 胶囊 / 变径胶囊（给定起点和终点，自动连成两头圆润的杆子）
    h1 = sdf.capsule((0.0, 0.0, 0.0), (40.0, 0.0, 40.0), radius=6.0)
    h2 = sdf.tapered_capsule((0.0, 0.0, 0.0), (0.0, 0.0, 60.0), r1=14.0, r2=6.0)

    return b
```

---

## 2. 尺寸参数速查表

| 积木 | 写法 | 关键参数提醒 |
|---|---|---|
| 长方体 | `sdf.box(x, y, z)` | 也可以传元组 `sdf.box((x, y, z))` |
| 圆角盒 | `sdf.rounded_box((x, y, z), radius)` | `radius` 必须小于最短边的一半 |
| 球体 | `sdf.sphere(r)` | `r` 是**半径**，直径是 `2 * r` |
| 椭球 | `sdf.ellipsoid((rx, ry, rz))` | 三个轴各自的半轴长度 |
| 圆柱 | `sdf.cylinder(r, h)` | 沿 Z 轴竖直站立；**先半径、后高度** |
| 圆台 | `sdf.capped_cone(r_bot, r_top, h)` | `r_top=0` 就是圆锥 |
| 圆环 | `sdf.torus(r_major, r_minor)` | 水平躺在 XY 平面上 |
| 胶囊 | `sdf.capsule(p1, p2, r)` | 用两点直接拉出一根圆头连杆，非常省事 |

---

## 3. 创建时直接指定位置：`center=`

每种积木默认中心都在原点 `(0, 0, 0)`，你也可以在创建时直接用 `center=(x, y, z)` 把它放到别处：

```python
ball_up = sdf.sphere(20.0, center=(0.0, 0.0, 30.0))
```

!!! tip "动手试一试"
    挑上面任意 2 种积木，用 `return` 分别导出成 `.glb` 看看效果——特别是试试 `sdf.ellipsoid((40, 24, 16))` 和 `sdf.torus(35, 8)`！

---

**下一课**：把多块积木拼起来、挖出洞来，再体验最神奇的“光滑融合” → [第 3 课：拼接、挖洞与“魔法融合” `k`](03_booleans_and_blending.md)
