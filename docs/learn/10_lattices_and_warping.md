# 第 10 课：仿生镂空晶格与空间变形

恭喜来到最后一课！这一课介绍两项传统建模方式极难完成、但在 `koicad-sdf` 里只要 **2 行代码** 就能做出的高阶视觉效果：**仿生多孔晶格**与**空间变形**。

---

## 1. 两行代码做出珊瑚镂空灯罩：`.perforate()` + `gyroid`

先造一个中空圆筒，再用 `.perforate(pattern, z=(z0, z1))` 把中段替换成自然界珊瑚/骨小梁结构的 **Gyroid 多孔晶格**，上下两端自动保留实心加强环：

```python title="gyroid_lamp.py"
def build(sdf, m3d, params, box):
    tube = sdf.cylinder(46.0, 120.0, align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN)).hollow(
        10.0, open_top=True, open_bottom=True
    )
    return tube.perforate(
        sdf.gyroid(period=28.0, thickness=5.2),
        z=(22.0, 98.0),
        k=2.0,
    ).flat_bottom(0.0)
```

![第 10 课：2 行代码生成的 Gyroid 珊瑚镂空灯罩](../assets/images/learn10_gyroid_lamp.png)

内置 3 种仿生多孔晶格，参数都是 `(period=周期间距, thickness=骨壁厚度)`，可以随时互换体验不同纹理：
- `sdf.gyroid(period=28.0, thickness=5.2)` —— 流畅螺旋珊瑚网（最常用、最结实）
- `sdf.schwarz_p(period=28.0, thickness=5.2)` —— 圆孔泡腔网格
- `sdf.diamond_tpms(period=28.0, thickness=5.2)` —— 钻石骨架网格

---

## 2. 空间变形：把直线变成流动雕塑

你可以对任意已建好的物体直接施加连续空间扭曲：

```python
# 1. 绕 Z 轴拧麻花（每升高 1mm 旋转 0.45°）
spiral_ribs = ribs.twist(0.45)

# 2. 把竖直物体弯成拱形（沿 X 方向弯曲 45°，作用长度 120mm）
arched = column.bend(angle_deg=45.0, length=120.0, axis="x")

# 3. 沿高度逐渐变粗或收细（z=0 处 1.0 倍，z=100 处缩到 0.5 倍）
tapered = tower.taper_z(1.0, 0.5, z0=0.0, z1=100.0)

# 4. 加上自然岩石/手捏陶土般的 3D 起伏肌理
organic_rock = sphere.noise(amplitude_mm=2.5, freq_mm=18.0, seed=42)
```

!!! tip "做螺旋棱纹的顺序口诀"
    先用 `.circular_array(n)` 排成一圈竖直肋条，**再**调用 `.twist(deg_per_mm)`，就能得到毫无接缝的完美螺旋外骨骼！

---

## 3. 保持作品完美的 3 条小诀窍

1. **壁厚别太薄**：中空壁厚和晶格 `thickness` 尽量大于 `模型最高尺寸 / res * 2.5`，防止出现小破洞。
2. **返回前看一眼 CLI 输出**：确保 `"watertight": true` 且 `"num_components": 1`。如果镂空边缘偶尔掉出微小碎粒，可用 `sdf.to_manifold(shape, keep_largest_component=True)` 一键清理。
3. **草图低分辨率、成品高分辨率**：调造型时用 `--res 48` 或 `64`（不到 1 秒出图），满意后用 `--res 112` 或 `128` 导出精细成品。

---

## 毕业实战：把全部 10 课融会贯通！

现在你已经掌握了 `koicad-sdf` 的全部核心能力。去 **[实战案例图鉴（Cookbook）](../cookbook/index.md)** 看看这 10 课的招式如何组合成一座 10 万面、含 Gyroid 镂空窗、6 股螺旋藤蔓、6 瓣放样花冠和底部精确灯座沉孔的 **[仿生珊瑚水母雕塑灯](../cookbook/index.md#coral-medusa)** 吧！
