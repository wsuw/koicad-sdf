# `koicad-sdf` v2.3 AI / LLM 建模编程指南（AI Guide）

> **本文档专为 AI Agent / LLM 设计**。目标是让模型在写有机 3D 造型时，获得与 `build123d` 一致的**空间确定性、声明式语法糖、一次通过率与美学完成度**。  
> 在运行时可通过 `uvx --from koicad-sdf koicad-sdf doc --format json`、`koicad_sdf.get_sdk_reference()` 或 MCP 工具 `koicad_sdf_docs` 拉取机器可读契约。

---

## 0. 快速接入 AI 客户端（MCP Server & Agent Skill）

### 接入 MCP Server（推荐给 Claude Desktop / Cursor / Antigravity 等客户端）

无需手动建虚拟环境，在客户端 MCP 配置中加入：

```json
{
  "mcpServers": {
    "koicad-sdf": {
      "command": "uvx",
      "args": ["--from", "koicad-sdf[mcp]", "koicad-sdf-mcp"]
    }
  }
}
```

提供 4 个开箱即用工具：`koicad_sdf_docs`（拉实时契约）、`koicad_sdf_validate`（毫秒级沙箱预检）、`koicad_sdf_build`（编译导出 `.glb`/`.stl`/`.obj` 并返回水密/连通分量/残差诊断）、`koicad_sdf_benchmark`。

### 接入 Agent Skill（推荐给带终端的编程 Agent）

将仓库里的 `skills/koicad-sdf/SKILL.md` 放入 Agent 的 skills 目录，Agent 即可零克隆通过 `uvx --from koicad-sdf koicad-sdf build ...` 建模并自检。

---

## 1. 铁律（先记牢这 6 条，避开 90% 错误）

1. **脚本入口签名固定**：必须定义顶层 `def build(sdf, m3d, params, box):`，返回 `SDF3`、`Part` 或 `m3d.Manifold`。
2. **单位与朝向**：毫米（`mm`）、右手 **`+Z` 朝上**；在 KOICAD `coordinate_space="local"` 中，传入的 `box` 为 `min=(-sx/2, -sy/2, 0)`、`max=(+sx/2, +sy/2, sz)`，`Z = 0` 即底面接触面。
3. **优先使用 `v2.1` 声明式语法，不要手算坐标与内腔轮廓**：
   - 开口腔体/灯罩/碗杯：直接用 **`.hollow(wall, open_top=True, bottom_thickness=...)`**，不再手写两套内外轮廓；
   - 复杂组装：用 **`with sdf.Part(k=4.0) as p:`**（`p.add` / `p.sub` / `p.intersect` / `p.result`）；
   - 定位与贴合：用 **`sdf.Pos(x,y,z) * sdf.Rot(rx,ry,rz) * shape`**、**`align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN)`**、**`.attach_to(target, side="+x"|"+z")`**、**`sdf.stack(..., axis="x"|"y"|"z")`** 与 **`.clip(...)` / `.flat_bottom()`**。
4. **有机曲面用 SDF，工业锐边/钻孔用 `sdf.exact_cylinder` / `sdf.exact_box`**：用 `body = sdf.to_manifold(organic_sdf, resolution=96)` 转流形后，直接用 **`sdf.exact_cylinder(radius, height, center=...)`**（与 `sdf.cylinder` 参数顺序完全一致，避免 `m3d.Manifold.cylinder(height, r)` 反序陷阱）做刀锋级布尔切割。
5. **返回前做边界兜底**：如果脚本接收 `box`（如 KOICAD `sdf_organic` Socket），返回 `shape.fit_box(box, anchor_z="min")`（保比例贴底）或检查 `shape.bounds` 落在 `box` 内，杜绝空体与意外裁切。
6. **排查薄壁破洞/浮岛**：`sdf_to_manifold_with_stats` 会输出 `num_components` 与 `warnings`；若镂空晶格边缘产生微小悬浮颗粒，可在 `sdf.to_manifold(..., keep_largest_component=True)` 自动保留主体。

---

## 2. 按造型选原语（决策速查表）

| 你要造什么 | 最佳写法（不要走弯路） |
|---|---|
| 花瓶、陶罐、杯碗、吊灯罩、台灯底座、旋木柱 | `sdf.revolve(profile_rz, close_to_axis=True, smooth_profile=True)` |
| 中空薄壁器皿（花瓶/碗/开口灯罩） | **首选** `outer.hollow(10.0, open_top=True, bottom_thickness=14.0)`（双通灯罩加 `open_bottom=True`）；需要异形变壁厚时再用外轮廓 − 内腔 `revolve` |
| 异形茶几面、云朵镜框、有机支架、圆角切板 | `sdf.extrude_polygon(pts_2d, height, bevel=..., align=(sdf.Align.CENTER, sdf.Align.CENTER, sdf.Align.MIN))` |
| 人体工学椅壳、流线型扶手、外八字异形腿、扭转雕塑柱 | `sdf.loft_sections(sections, interp="catmull_rom")`（用每层 `offset` 与 `angle_deg` 控制弯弧与扭转） |
| 多段装配（竖向灯具 / 横向扶手 / 侧贴把手） | `sdf.stack([a, b, c], axis="z"|"x"|"y", overlap=4.0, k=6.0)` 或 `handle.attach_to(mug, side="+x", overlap=6.0)` |
| 切平底面 / 轴向裁切 / 保尺寸圆角 | `.flat_bottom(0.0)` / `.clip(x_min=..., z_max=...)` / `.round_edges(3.0)` |
| 异形把手、藤编管、动物角、连续骨架 | `sdf.spline_tube(points, radii=[...], smooth_k=4.0)` |
| 镂空晶格灯罩、散热格栅、仿生吸音墙板 | `sdf.gyroid(period, thickness)` / `schwarz_p` / `diamond_tpms` 与有界外壳做 `.intersect(...)` |
| 带精确螺纹孔/卡槽/平切口的有机件 | `sdf.to_manifold(shape, resolution=96) - sdf.exact_cylinder(radius=5.0, height=30.0, center=...)` |

---

## 3. 四套高分实战范式（直接复用）

### 范式 A：带螺旋浮雕棱纹的雕塑陶艺花瓶（`revolve` + `dilate` 贴合约束）

> **关键工艺技巧**：
> 1. 内腔轮廓半径在最细颈部也要比外轮廓小至少 **`8–12 mm`**（尤其叠加 `diff(..., k=2.5)` 时），防止颈口穿孔！
> 2. 棱纹用 `flute.intersect(vessel.dilate(4.5), k=4.0)` 约束在器身包络内，让棱纹自然贴合瓶腹收尖，不会像直棍一样扎出瓶肩。

```python
def build(sdf, m3d, params, box):
    outer = [(38.0, 0.0), (68.0, 70.0), (64.0, 145.0), (36.0, 210.0), (44.0, 248.0)]
    vessel = sdf.revolve(outer, smooth_profile=True)
    flute = sdf.cylinder(8.5, 215.0, center=(62.0, 0.0, 116.0)).circular_array(12).twist(0.45)
    ribs = flute.intersect(vessel.dilate(4.5), k=4.0)
    inner = [(0.0, 14.0), (24.0, 24.0), (48.0, 75.0), (44.0, 145.0), (22.0, 210.0), (30.0, 260.0)]
    hollow = sdf.revolve(inner, smooth_profile=True)
    vase = vessel.union(ribs, k=4.0).diff(hollow, k=2.5)
    return vase.fit_box(box, anchor_z="min") if box else vase
```

### 范式 B：流线型人体工学单人椅壳 / 雕塑坐具（`loft_sections`）

```python
def build(sdf, m3d, params, box):
    shell = sdf.loft_sections([
        {"z": 0.0,   "rect": (140.0, 90.0), "radius": 24.0, "offset": (0.0, 0.0)},
        {"z": 60.0,  "ellipse": (78.0, 48.0),               "offset": (0.0, 10.0), "angle_deg": 4.0},
        {"z": 125.0, "rect": (124.0, 56.0), "radius": 22.0, "offset": (0.0, 28.0), "angle_deg": 8.0},
        {"z": 185.0, "ellipse": (58.0, 24.0),               "offset": (0.0, 46.0), "angle_deg": 10.0},
    ], interp="catmull_rom")
    return shell.fit_box(box, anchor_z="min") if box else shell
```

### 范式 C：多段声明式堆叠台灯 / 落地灯（`stack` + 3 辐灯罩内撑）

```python
def build(sdf, m3d, params, box):
    foot = sdf.revolve([(56.0, 0.0), (52.0, 12.0), (24.0, 26.0)], smooth_profile=True)
    stem = sdf.cylinder(11.0, 145.0)
    shade = sdf.revolve([(88.0, 0.0), (82.0, 56.0), (54.0, 112.0)], smooth_profile=True).hollow(
        11.0, open_top=True, open_bottom=True, k=1.5
    )
    spoke = sdf.capsule((0.0, 0.0, 18.0), (81.0, 0.0, 18.0), 4.0).circular_array(3)
    hub = sdf.cylinder(15.0, 16.0, center=(0.0, 0.0, 18.0))
    shade_with_spider = shade.union(spoke, k=3.0).union(hub, k=3.0)
    lamp = sdf.stack([foot, stem, shade_with_spider], axis="z", overlap=14.0, k=5.0, start=0.0).flat_bottom(0.0)
    return lamp.fit_box(box, anchor_z="min") if box else lamp
```

### 范式 D：有机圆角主体 + 工业锐边穿孔（SDF + `m3d.Manifold` 混合）

```python
def build(sdf, m3d, params, box):
    pts = [(-48.0, -28.0), (48.0, -28.0), (48.0, 12.0), (16.0, 32.0), (-48.0, 32.0)]
    bracket = sdf.extrude_polygon(pts, height=18.0, bevel=3.0).align(z="min")
    body = sdf.to_manifold(bracket, resolution=88)
    hole_l = m3d.Manifold.cylinder(30.0, 5.0, 5.0, quality=32, center=True).translate((-26.0, 0.0, 9.0))
    hole_r = m3d.Manifold.cylinder(30.0, 5.0, 5.0, quality=32, center=True).translate((26.0, 0.0, 9.0))
    return body - hole_l - hole_r
```

---

## 4. 沙箱红线与配额（触碰即报 `SdfSandboxViolationError`）

- **允许导入**：仅 `math`（不含 `factorial/comb/perm/prod/lcm/sumprod`）与 `typing`；禁止 `numpy`、`os`、`sys`、`bpy`、`build123d`、`while`、`class`、双下划线/单下划线私有属性。
- **数量与算力上限**：
  - `resolution`：`12..256`（窄带模式体素上限 800 万；日常 `64–96` 性价比最高，超精细特写 `112–144`，大件高精 `160–256`）
  - 轮廓/多边形点数：`<= 256`；`loft_sections` 截面数：`<= 32`；`stack_z`/`union_all` 子项：`<= 256`
  - SDF DAG 总成本：`_MAX_SDF_NODES = 1024`（多边形/旋转体按实际展开边数计费）
  - `sdf.to_manifold()` 最多调用 `16` 次；`.tight_bounds()` 最多调用 `16` 次（分辨率上限 `32`）
  - 墙钟超时默认 `15.0 s`
- **只读代理**：`shape.bounds` 返回只读 `Bounds3`（可读 `.bmin/.bmax/.size/.center/.z_min/.z_max/.is_valid`），禁止修改属性。

---

## 5. 常见报错与单步修复表

| 报错关键词 | 原因 | 修复动作 |
|---|---|---|
| `empty volume inside bounds ... shape_bounds=... eval_bounds=...` | 模型落在采样盒之外 | 返回前调用 `.fit_box(box, anchor_z="min")` 或 `.align(z="min")` |
| `Cannot align/fit_box/auto-bound unbounded SDF3` | 对 `gyroid`/`plane`/单边 `slab` 等无限体调用了排版或自动定界 | 先与有限体（如 `sdf.box(...)` 或 `sdf.revolve(...)`）做 `.intersect(...)` |
| `box is None` / `pass --box` | 脚本索引了 `box["size"]` 但独立 CLI 未传 `--box` | 写成 `shape.fit_box(box) if box else shape`，或在 CLI 显式传 `--box` |
| `exceeds sandbox limit (1024)` | `revolve` 点数过多或循环累加节点过多 | 减少控制点（`5–10` 个控制点配 `smooth_profile=True` 足够顺滑）或降 `samples_per_seg` |
| 器皿壁出现小孔/破洞 | 内外轮廓间距 `< 2 * voxel_step` 或 `diff` 的 `k` 太大 | 保证壁厚 `>= max(6.0, 2.5 * voxel_step)` 且 `k <= wall_thickness * 0.4` |
| 在 KOICAD 中提示 `floating_socket` | Socket 的 `box_min[2]` 没紧贴支撑面 | 确保 `box_min[2]` 与桌/架/地板顶面精确重合（偏差 `< 1 mm`），且 `anchor_z="min"` |
