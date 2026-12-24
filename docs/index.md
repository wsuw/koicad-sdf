# `koicad-sdf` 学习手册

欢迎使用 **`koicad-sdf`** —— 一个用极简 Python 代码生成 **100% 水密 3D 模型** 的参数化建模引擎。

不需要任何 3D 建模软件经验，也不需要懂复杂的图形学公式。只需要几行像搭积木一样直观的 Python 代码，就能生成可直接用于 **3D 打印（`.stl`）** 或 **网页/渲染（`.glb`）** 的实体模型：

```python
def build(sdf, m3d, params, box):
    # 2 行代码：一个带圆孔的圆角积木
    block = sdf.rounded_box((80.0, 50.0, 20.0), radius=3.0)
    return block - sdf.cylinder(12.0, 30.0)
```

![2 行代码生成的带孔圆角积木](assets/images/learn03_hole.png)

---

## 渐进式 10 课学习路线

本手册按 **“每课只学 1 个核心概念，从 1 行代码起步”** 的节奏编排，建议按顺序边读边跑：

<div class="grid cards" markdown>

-   :material-numeric-1-circle:{ .lg .middle } **第一阶段：零基础入门（第 1–4 课）**

    ---

    - [第 1 课：1 行代码造出第一个 3D 物体](learn/01_first_shape.md)
    - [第 2 课：认识 8 种基础积木](learn/02_basic_shapes.md)
    - [第 3 课：拼接、挖洞与“魔法融合” `k`](learn/03_booleans_and_blending.md)
    - [第 4 课：移动、旋转与自动对齐](learn/04_move_rotate_align.md)

-   :material-numeric-2-circle:{ .lg .middle } **第二阶段：像搭积木一样组装（第 5–7 课）**

    ---

    - [第 5 课：不用算坐标——自动贴合与堆叠](learn/05_attach_and_stack.md)
    - [第 6 课：一排与一圈——批量阵列](learn/06_patterns_and_arrays.md)
    - [第 7 课：用 `Part` 组织作品与锐边打孔](learn/07_part_and_exact_holes.md)

-   :material-numeric-3-circle:{ .lg .middle } **第三阶段：有机曲面与仿生造型（第 8–10 课）**

    ---

    - [第 8 课：画轮廓转成器皿 + 一行掏空](learn/08_revolve_and_hollow.md)
    - [第 9 课：异形板、扭转放样与 3D 样条管](learn/09_polygon_loft_and_tubes.md)
    - [第 10 课：仿生镂空晶格与空间变形](learn/10_lattices_and_warping.md)

-   :material-palette-swatch:{ .lg .middle } **实战案例图鉴（Cookbook）**

    ---

    学完基础后，进入 5 个完整实战项目（附真实渲染图、可 360° 拖拽旋转的 3D 预览和完整源码）。

    [:octicons-arrow-right-24: 浏览案例图鉴](cookbook/index.md)

</div>

---

## 为什么选择 `koicad-sdf`？

- **起步极简**：纯 Python，仅 3 个运行依赖（`numpy`、`manifold3d`、`PyMCubes`），几秒装完就能出图。
- **天然水密**：无论形状多复杂、融合多少次，导出的 `.glb` / `.stl` / `.obj` 始终是封闭水密网格，直接丢进切片软件就能 3D 打印。
- **有机与锐边兼得**：既能用 `k` 参数像揉黏土一样光滑融合有机曲面、一行生成珊瑚镂空晶格，又能用精确布尔切出刀锋级螺丝孔与安装槽。

---

准备好了吗？让我们用 1 行代码开始 → **[第 1 课：1 行代码造出你的第一个 3D 物体](learn/01_first_shape.md)**
