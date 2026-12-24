# 第 5 课：不用算坐标——自动贴合与堆叠

搭乐高积木时，你不会拿尺子算“第二块积木的中心 Z 应该是 `20 + 35 / 2 = 37.5`”，你只会说：“把这块积木**放在上面**”或者“把把手**贴在右边**”。

`koicad-sdf` 把这种自然语言直接做成了方法：`.sit_on()`、`.attach_to()` 和 `sdf.stack()`。

---

## 1. 贴在侧面：`.attach_to()` —— 4 行代码造一个马克杯

看下面这段只有 **4 行核心代码** 的马克杯——全程零坐标计算：

```python title="mug.py"
def build(sdf, m3d, params, box):
    # 1. 杯身：站在 Z=0 地面上的圆柱，一行掏空成壁厚 7mm 的开口杯
    cup = sdf.cylinder(36.0, 82.0, align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN)).hollow(
        7.0, open_top=True, bottom_thickness=9.0, k=1.5
    )

    # 2. 把手：竖起圆环，直接贴到杯身 "+x" 右侧面，向内嵌入 10mm 吃牢
    handle = sdf.torus(22.0, 5.5).rx(90.0).attach_to(cup, side="+x", overlap=10.0)

    # 3. 光滑融合成一体，并切平底面
    return cup.union(handle, k=4.0).flat_bottom(0.0)
```

![第 5 课：4 行代码用 attach_to 制作的马克杯](../assets/images/learn05_mug.png)

`.attach_to(target, side=..., overlap=...)` 支持全部 6 个方向：
- `"+x"` / `"-x"`（左右两侧）
- `"+y"` / `"-y"`（前后两侧）
- `"+z"` / `"-z"`（正上方 / 正下方）

`overlap` 表示向对方内部嵌入多少毫米（光滑融合或 3D 打印时给 `2~10 mm` 嵌入量，连接最牢固）。

---

## 2. 稳稳坐在上面：`.sit_on()`

如果只是把 B 放到 A 的顶面，用 `.sit_on()` 更短：

```python
# 把球坐到方块顶面，向下嵌入 4mm
ball_on_box = sdf.sphere(20.0).sit_on(base_box, overlap=4.0)

# 也可以直接坐到指定高度（如 Z = 0 地面）
on_floor = sdf.sphere(20.0).sit_on(0.0)
```

---

## 3. 像叠罗汉一样自动堆叠：`sdf.stack()`

当你要把 3 个、5 个零件按顺序串成一列（比如台灯的“底座 → 灯杆 → 灯罩”，或“脚 → 身体 → 头”），只需把它们放进一个列表交给 `sdf.stack()`：

```python
# 沿 Z 轴从 z=0 开始自下而上依次堆叠，每层重叠 5mm，用 k=4mm 光滑融合
totem = sdf.stack(
    [
        sdf.cylinder(40.0, 16.0),
        sdf.capped_cone(22.0, 12.0, 70.0),
        sdf.sphere(26.0),
    ],
    axis="z",
    overlap=5.0,
    k=4.0,
    start=0.0,
).flat_bottom(0.0)
```

把 `axis="z"` 改成 `axis="x"` 或 `axis="y"`，就能沿水平方向一字排开！

!!! tip "动手试一试"
    给上面的 `mug.py` 再加一个贴在 `-x` 左侧面的第二只把手（变成双耳汤碗），或者把 `overlap=10.0` 改成 `overlap=16.0` 看看把手形态的变化！

---

**下一课**：一次复制一排或一圈零件，轻松做出多孔法兰盘和放射状花纹 → [第 6 课：一排与一圈——批量阵列](06_patterns_and_arrays.md)
