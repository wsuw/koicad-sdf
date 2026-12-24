# 第 7 课：用 `Part` 组织作品与锐边打孔

当你把 5 个、10 个部件拼在一起时，一层套一层的 `a.union(b).diff(c).union(d)` 会越来越难读。`with sdf.Part()` 就是为了把组装步骤写成**清晰、自上而下的清单**。

---

## 1. 像写清单一样搭积木：`with sdf.Part()`

`Part` 就像一张工作台：用 `p.add(...)` 往上面加料，用 `p.sub(...)` 挖洞，用 `p.intersect(...)` 裁剪，所有加减默认都自动带光滑过渡 `k`：

```python
with sdf.Part(k=3.0) as p:
    p.add(base)             # 1. 放上底板
    p.add(boss)             # 2. 自动以 k=3.0 光滑融上凸台
    p.sub(slot, k=0.0)      # 3. 单独指定 k=0.0 挖出硬边凹槽

return p                    # 直接返回工作台对象 p 即可！
```

---

## 2. 锚定到已有零件的表面：`with p.on_face(...)`

在 `Part` 里面，你可以直接“站到”某个零件的顶面、底面或侧面继续加零件，**连高度和中心都不用算**：

```python
with sdf.Part(k=3.5) as p:
    p.add(plate)

    # 把接下来的操作原点直接放到 plate 顶面中心（offset=-2 表示向下嵌入 2mm）
    with p.on_face(plate, "top", offset=-2.0):
        p.add(sdf.cylinder(18.0, 24.0, align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN)))

    # 还可以继续嵌套极坐标阵列 p.polar(...) 或网格阵列 p.grid(...)
    with p.on_face(plate, "top"):
        with p.polar(radius=12.0, count=6):
            p.add(sdf.sphere(2.5), k=1.0)
```

---

## 3. 工业级锐边打孔：`exact_cylinder` 与 `exact_box`

前面第 3 课用 `block - sdf.cylinder(...)` 挖孔时，因为走的是体素网格，孔壁边缘会略带一点柔和的采样圆滑。

如果你需要**绝对精准、刀锋般锐利的螺丝孔、轴承孔或导线槽**，只需要把 `sdf.cylinder` 换成 **`sdf.exact_cylinder`**（或 **`sdf.exact_box`** / **`sdf.exact_sphere`**）传给 `p.sub(...)`：

```python title="examples/01_hybrid_bracket.py"
def build(sdf, m3d, params, box):
    # 有机圆角底板 + 凸台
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

        # 用 exact_cylinder 在底面外侧 2mm 处向上精准钻穿中心通孔和 3 个安装孔
        # （on_face 的 offset 沿面外法线方向，bottom 面为 -Z，因此 offset=2.0 表示低于底面 2mm）
        with p.on_face(plate, "bottom", offset=2.0):
            p.sub(sdf.exact_cylinder(8.5, 44.0, align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN), quality=48))
            with p.locations(sdf.Locations((-30.0, -10.0, 0.0), (30.0, -10.0, 0.0), (-30.0, 14.0, 0.0))):
                p.sub(sdf.exact_cylinder(4.2, 24.0, align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN), quality=36))

    return p
```

![第 7 课：有机主体搭配 exact_cylinder 锐边钻孔的支架](../assets/images/01_hybrid_bracket.png)

看上图：底板与凸台交界处是丝滑的有机过渡圆角，而 4 个圆柱孔的孔口则如 CNC 铣出来一样笔直锐利！

---

**下一课**：正式进入有机曲面造型——只需 5 个点就能拉坯出优雅的陶瓷花瓶和灯罩 → [第 8 课：画轮廓转成器皿 + 一行掏空](08_revolve_and_hollow.md)
