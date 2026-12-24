# 第 8 课：画轮廓转成器皿 + 一行掏空

从这一课开始，我们不再局限于方块和球体，而是真正像陶艺拉坯一样雕塑出流线型曲面。

---

## 1. 陶艺拉坯：`sdf.revolve`

想象你在纸上画出花瓶**右半边**的轮廓线：每个点只需写 `(半径 r, 高度 z)`，按高度从低到高排好，交给 `sdf.revolve(...)`，它就会绕中心 Z 轴旋转 360° 变成一个完整器皿！

```python
# 只需 5 个 (半径, 高度) 控制点：底宽 38 -> 瓶腹鼓到 68 -> 收颈 36 -> 瓶口微张 44
outer = [
    (38.0, 0.0),
    (68.0, 70.0),
    (64.0, 145.0),
    (36.0, 210.0),
    (44.0, 248.0),
]

# 打开 smooth_profile=True，5 个点自动插值成丝滑 S 形曲线！
vessel = sdf.revolve(outer, smooth_profile=True)
```

---

## 2. 一行掏空：`.hollow()`

`revolve` 默认生成的是实心器皿。想把它掏空成能插花的花瓶或透光的灯罩？只需链上一行 `.hollow(...)`：

=== "顶部开口器皿（花瓶、杯子、碗）"

    ```python
    # 壁厚 10mm，顶部开口，底部保留 14mm 厚实心底
    vase = vessel.hollow(10.0, open_top=True, bottom_thickness=14.0, k=2.0)
    ```

=== "上下双通灯罩"

    ```python
    # 上下两端都开口，壁厚 11mm
    shade = sdf.revolve(
        [(88.0, 0.0), (82.0, 56.0), (54.0, 112.0)],
        smooth_profile=True,
    ).hollow(11.0, open_top=True, open_bottom=True, k=1.5)
    ```

=== "完全封闭空心体"

    ```python
    # 上下都不开口（常用于减轻内部填充或做中空浮球）
    hollow_egg = vessel.hollow(8.0, open_top=False, open_bottom=False)
    ```

---

## 3. 效果预览：花瓶与台灯

把 `revolve` + `.hollow()` 与前几课学到的 `.circular_array()` / `sdf.stack()` 组合起来，短短十几行就能做出成品级作品：

=== "螺旋棱纹花瓶"

    ![螺旋浮雕棱纹花瓶](../assets/images/04_fluted_vase.png)

    完整源码见 [案例 4：螺旋浮雕棱纹花瓶](../cookbook/index.md#fluted-vase)。

=== "多段堆叠台灯"

    ![多段声明式堆叠台灯](../assets/images/02_stacked_lamp.png)

    完整源码见 [案例 2：多段声明式堆叠台灯](../cookbook/index.md#stacked-lamp)。

!!! tip "防破洞经验"
    壁厚 `wall` 建议至少在 `6~10 mm` 以上（大约是模型最大尺寸除以分辨率 `res` 的 3 倍），这样在任何常见分辨率下都不会出现破壁漏孔。

---

**下一课**：除了旋转对称的器皿，怎么画不规则异形板、会扭转变形的雕塑壳和空间藤蔓？ → [第 9 课：异形板、扭转放样与 3D 样条管](09_polygon_loft_and_tubes.md)
