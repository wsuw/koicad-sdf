# 第 9 课：异形板、扭转放样与 3D 样条管

当你的造型不再是圆形旋转体时，下面这 3 个工具能覆盖绝大多数自由形态：

---

## 1. 异形圆角板：`sdf.extrude_polygon`

先在 XY 平面上按顺序点出多边形的顶点 `(x, y)`，再沿 Z 轴拉高，还能顺手加上平滑倒角 `bevel`：

```python
# 5 个顶点围成一个切角五边形底板
pts = [(-48.0, -28.0), (48.0, -28.0), (48.0, 12.0), (16.0, 32.0), (-48.0, 32.0)]

plate = sdf.extrude_polygon(
    pts,
    height=16.0,
    bevel=3.0,   # 上下边沿与转角自动倒圆 3mm，外轮廓尺寸不变
    align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN),
)
```

适合：定制异形底座、L 形/U 形支架、云朵镜框、家具面板。

---

## 2. 多截面变形放样：`sdf.loft_sections`

想象你在不同高度 `z` 放几片形状各异的纸片（比如底层是圆角矩形，中层变成椭圆并旋转 `28°`，顶层继续旋转 `84°` 并横向偏移），`sdf.loft_sections` 会用平滑曲面把它们无缝蒙皮连成一体：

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
    return outer.hollow(11.0, open_top=True, bottom_thickness=16.0, k=2.0).flat_bottom(0.0)
```

![第 9 课：loft_sections 扭转放样中空雕塑器皿](../assets/images/03_twisted_loft_vessel.png)

每一层字典支持 4 种截面形状：
- `"circle": 30.0`（圆形半径）
- `"ellipse": (40.0, 25.0)`（椭圆 X/Y 半轴）
- `"rect": (80.0, 50.0), "radius": 12.0`（圆角矩形）
- `"polygon": [(x1, y1), ...]`（任意多边形）

外加两个可选控制项：`"offset": (ox, oy)`（中心偏移）与 `"angle_deg": 30.0`（绕 Z 旋转角）。

---

## 3. 3D 变径样条管：`sdf.spline_tube`

给出一串三维空间坐标 `points` 和每个点对应的粗细 `radii`，就能画出沿着任意 3D 曲线蜿蜒生长的藤蔓、把手或动物触角：

```python
pts = [
    (65.0, 0.0, 10.0),
    (49.0, 0.0, 38.0),
    (82.0, 0.0, 116.0),
    (56.0, 0.0, 223.0),
]
radii = [8.2, 6.6, 7.2, 5.4]   # 从根部粗壮到顶端纤细

# samples_per_seg=5 + smooth_k=3.5 让管壁像玻璃一样丝滑
tendril = sdf.spline_tube(pts, radii=radii, smooth_k=3.5, samples_per_seg=5)
```

---

**最后一课**：解锁最具视觉冲击力的两项绝活 —— 仿生多孔晶格与空间扭转变形 → [第 10 课：仿生镂空晶格与空间变形](10_lattices_and_warping.md)
