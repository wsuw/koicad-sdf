# `koicad-sdf` v2.3 用户使用手册（User Guide）

> 面向开发者、设计师与硬件/家居创作者的独立参数化有机 3D 建模引擎使用手册。  
> 如果你是 AI Agent / LLM，或正在编写 System Prompt / Skill，请直接阅读专用的 **[AI 编程指南（AI_GUIDE.md）](AI_GUIDE.md)** 与仓库根目录的 `skills/koicad-sdf/SKILL.md`，或运行 `uv run koicad-sdf doc --format markdown`。

---

## 1. 什么是 `koicad-sdf`？

`koicad-sdf` 是一个**极轻量、纯 CPU、零编译依赖**的 Python 符号距离场（Signed Distance Field, SDF）参数化建模库与流形网格引擎：

- **三项核心依赖**：仅依赖 `numpy>=2.0`、`manifold3d>=4.0.0,<5`、`PyMCubes>=0.1.6`（装包约 2–5 秒，**不依赖 Blender、OCCT、Trimesh 或 GPU**）。
- **100% 保证水密流形**：内置 `float32` 粗精两阶段窄带求值 + 表面梯度零等值面投影 + `manifold3d 4.0` 自动缝合与兜底，输出可直接用于 3D 打印、Web Three.js / R3F 渲染、Blender Cycles 棚拍及跨引擎布尔裁切。
- **声明式语义化建模**：引入保守包围盒追踪（`Bounds3`）、声明式排版（`stack` / `stack_z` / `sit_on` / `attach_to` / `align` / `fit_box`）、`with sdf.Part()` 装配工作台与 2D→3D 高频原语（`revolve` / `extrude_polygon` / `loft_sections`），彻底告别手算中心坐标和球柱硬拼。
- **内置安全沙箱**：支持在受限 AST + `sys.settrace` 沙箱中安全执行 AI 生成的 3D 脚本。

---

## 2. 安装与环境要求

- Python `3.11` – `3.12`
- 推荐使用 [`uv`](https://docs.astral.sh/uv/)

```bash
git clone https://github.com/wsuw/koicad-sdf.git
cd koicad-sdf
uv sync --extra dev
uv run pytest -q
```

### 作为本地依赖接入其他项目（如 KOICAD）

在目标项目的 `pyproject.toml` 中添加：

```toml
dependencies = [
    "koicad-sdf>=2.0.0",
]

[tool.uv.sources]
koicad-sdf = { path = "../koicad-sdf", editable = true }
```

---

## 3. 坐标系、单位与符号约定

| 项目 | 约定 |
|---|---|
| 内部建模单位与朝向 | 毫米（`mm`），右手坐标系，**`+Z` 朝上** |
| SDF 符号约定 | **内部 `< 0`、表面 `== 0`、外部 `> 0`** |
| `.glb` 导出坐标系 | 自动转换为标准 glTF 2.0：**米（`m`）、`+Y` 朝上**（`(x/1000, z/1000, -y/1000)`），自带折痕感知法线拆分与解析 SDF 梯度平滑法线 |
| `.stl` / `.obj` 导出坐标系 | 保持原始 CAD 坐标：**毫米（`mm`）、`+Z` 朝上**（直接进切片软件） |

---

## 4. 快速上手

### 4.1 方式一：命令行直接构建（无需写样板代码）

准备一个脚本 `vase.py`：

```python
def build(sdf, m3d, params, box):
    profile = [(38.0, 0.0), (68.0, 70.0), (64.0, 145.0), (36.0, 210.0), (44.0, 248.0)]
    vessel = sdf.revolve(profile, smooth_profile=True)
    flute = sdf.cylinder(8.5, 215.0, center=(62.0, 0.0, 116.0)).circular_array(12).twist(0.45)
    ribs = flute.intersect(vessel.dilate(4.5), k=4.0)
    hollow_pts = [(0.0, 14.0), (24.0, 24.0), (48.0, 75.0), (44.0, 145.0), (22.0, 210.0), (30.0, 260.0)]
    hollow = sdf.revolve(hollow_pts, smooth_profile=True)
    vase = vessel.union(ribs, k=4.0).diff(hollow, k=2.5)
    return vase.fit_box(box, anchor_z="min") if box else vase
```

执行构建与导出：

```bash
# 不传 --box 时自动按 SDF3.bounds (+2 mm 余量) 定界并导出 GLB
uv run koicad-sdf build vase.py --out out/vase.glb --res 96

# 显式指定目标包围盒并导出 STL（毫米 +Z 朝上，可直接 3D 打印）
uv run koicad-sdf build vase.py --out out/vase.stl --res 96 --box -95,-95,0,95,95,300

# 传入自定义 JSON 参数
uv run koicad-sdf build vase.py --out out/vase.glb --params '{"height": 280}'
```

### 4.2 方式二：作为 Python 库直接调用

```python
from koicad_sdf import revolve, loft_sections, stack_z, sdf_to_manifold, export_glb

foot = revolve([(48, 0), (42, 14), (20, 22)], smooth_profile=True)
stem = loft_sections([
    {"z": 0.0, "circle": 14.0},
    {"z": 120.0, "ellipse": (12.0, 10.0), "offset": (12.0, 0.0)},
])
shade = revolve([(55, 0), (68, 45), (38, 110)], smooth_profile=True).shell(4.0)

lamp = stack_z([foot, stem, shade], overlap=4.0, k=6.0, z0=0.0)
manifold = sdf_to_manifold(lamp, resolution=96)  # bounds 自动推导
export_glb(manifold, "out/lamp.glb")
```

---

## 5. 核心 API 速查

### 5.1 2D → 3D 轮廓造型原语（推荐优先使用）

- **`revolve(profile_rz, *, close_to_axis=True, smooth_profile=False, samples_per_seg=6, center=(0,0,0))`**
  - `close_to_axis=True`（默认）：只需给外轮廓 `(r, z)` 点列（`r >= 0`，至少 2 点），自动封闭到轴心 `r = 0` 成实体。
  - `close_to_axis=False`：将点列视为显式封闭 2D 截面环（至少 3 点），可直接一步生成中空容器壁或异形环。
  - `smooth_profile=True`：自动 Catmull-Rom 样条插值平滑轮廓。
- **`extrude_polygon(points_2d, height, *, bevel=0.0, center=(0,0,0))`**
  - 支持任意顺/逆时针及凹多边形；`bevel > 0` 在**不膨胀外轮廓与总高度**的前提下做精确圆角倒棱。
- **`loft_sections(sections, *, interp="catmull_rom", center=(0,0,0))`**
  - 传入 2 个及以上 `z` 严格递增的截面字典：每个截面包含 `"z"` + 四选一形状（`"circle": r`、`"ellipse": (rx, ry)`、`"rect": (wx, wy)` 可选 `"radius"`、`"polygon": [(x,y),...]`）+ 可选 `"offset": (ox, oy)` 与 `"angle_deg"`。
  - **局部坐标系先行插值**：先插值中心线 `(offset, angle_deg)` 再在局部系混合截面，并带斜率 Lipschitz 校正，外八字椅腿或大弯弧椅背绝不捏断。

### 5.2 保守包围盒（`Bounds3`）与声明式排版

每个有界 `SDF3` 自动追踪保守 `Bounds3`（无限原语如 `plane`/`gyroid` 返回 `None`）：

| 属性 / 方法 | 说明 |
|---|---|
| `.bounds` / `.size` / `.center` / `.z_min` / `.z_max` | 只读查询当前保守包盒与极值 |
| `.align(x=None, y=None, z=None, to=(0,0,0))` | 按轴将 `"min"` / `"center"` / `"max"` 对齐到目标坐标 |
| `.center_xy(x=0.0, y=0.0)` | 水平居中，保持 Z 不变 |
| `.sit_on(target_or_z, *, overlap=0.0)` | 将底面 `z_min` 稳稳贴在另一个 `SDF3` 的 `z_max`（或指定 Z 平面）上，可设 `overlap` 用于平滑并集倒圆 |
| `.fit_box(box, *, margin=0.0, keep_aspect=True, anchor_z="min")` | 自动缩放并居中放进目标盒，避免被裁切或悬空 |
| `stack_z(shapes, *, overlap=0.0, k=0.0, z0=0.0, center_xy=True)` | 从底到顶声明式堆叠并融合多个零件，自动保持 `z_min == z0` 不漂移 |
| `.tight_bounds(resolution=24)` | 对复杂旋转/挖槽后的形状做按需数值收紧（保守 `+1.0 * step`） |

### 5.3 基础 3D 原语、TPMS 晶格与算子

- **基础原语**：`sphere`、`ellipsoid`、`box`、`rounded_box`、`cylinder`、`capped_cone`、`capsule`、`tapered_capsule`、`torus`、`plane`、`slab`、`spline_tube`
- **TPMS 极小曲面晶格**：`gyroid(period, thickness)`、`schwarz_p(period, thickness)`、`diamond_tpms(period, thickness)`（均已做梯度 Lipschitz 归一化，壁厚单位即真实毫米）
- **CSG 与表面变形**：`|`/`&`/`-`、`.union(b, k)`、`.diff(b, k)`、`.intersect(b, k)`、`union_all`、`.translate`、`.rotate`、`.scale`、`.mirror`、`.reflect`、`.shell(t)`、`.dilate(r)`、`.erode(r)`、`.twist(deg_per_mm)`、`.bend(angle_deg, length, axis)`、`.taper_z(sb, st, z0, z1)`、`.repeat(spacing, count)`、`.circular_array(n, center)`、`.noise(amplitude_mm, freq_mm, seed)`

---

## 6. 网格引擎性能与画质调优

`sdf_to_manifold(sdf, bounds_min=None, bounds_max=None, ...)` 关键参数：

| 参数 | 默认值 | 建议用法 |
|---|---|---|
| `resolution` | `72`（最高 `256`） | 草图预览 `48–64`；高质量展示/打印 `96–128`；微细晶格/大件高精 `144–256`（窄带上限 800 万体素） |
| `narrow_band` | `True` | `float32` 粗精两阶段窄带采样 + 前沿符号一致性扩展，跳过 40%–65% 空白体素且零接缝 |
| `project_steps` | `2` | 锐边保护切向拉普拉斯松弛 + 表面阻尼牛顿梯度投影，平均表面残差降低 **~260×**；追求极致速度时可设为 `0` |
| `simplify_tol_mm` | `0.05` | 保持水密下的网格简化容差；想要最高保真度可设为 `0.0` |
| `max_tris` | `40_000` | 三角面数上限保护（游戏/Web 可压至 `15_000`） |
| `clip_to_box` | `False` | 设为 `True` 时用 `manifold3d` 精确裁齐包围盒 6 个平面（TPMS 晶格必备） |

### 实测 Benchmark（`koicad-sdf bench --compare --res 96`）

| 模型 | v1 密集求值 | v2 窄带求值 | 求值加速 | 表面残差降低 | 水密 |
|---|---:|---:|---:|---:|:---:|
| `v20_fluted_vase_revolve` | 365.7 ms | 259.5 ms | 1.41× | **423.9×** | OK |
| `gyroid_lamp_shade` | 226.2 ms | 146.8 ms | 1.54× | **52.4×** | OK |
| `ergonomic_lofted_shell` | 80.5 ms | 75.6 ms | 1.07× | **91.0×** | OK |
| `extruded_bracket_with_holes` | 15.9 ms | 17.5 ms | 0.91× | **402.8×** | OK |
| `spline_crystal_horn` | 293.6 ms | 76.9 ms | **3.82×** | **265.0×** | OK |

---

## 7. CLI 命令一览

```bash
# 1. 输出最新 AI/LLM 契约文档（Markdown 或 JSON）
uv run koicad-sdf doc --format markdown
uv run koicad-sdf doc --format json

# 2. 构建并导出（支持 stdin `-`、GLB/STL/OBJ）
uv run koicad-sdf build model.py --out out/model.glb --res 96
cat model.py | uv run koicad-sdf build - --out out/model.stl --box -50,-50,0,50,50,100

# 3. 跑 6 模型性能与精度基准测试
uv run koicad-sdf bench --compare --res 96
uv run koicad-sdf bench --compare --res 96 --json
```

---

## 8. 常见问题排查

- **报错 `SDF produced an empty volume inside bounds`**：报错信息会直接打印 `shape_bounds` 与 `eval_bounds`。常见原因是忘了把模型对齐到盒内——直接在返回前加 `.fit_box(box, anchor_z="min")` 或 `.align(z="min")` 即可。
- **报错 `unbounded`（自动定界失败）**：`gyroid`/`plane`/`slab`（单侧开口）等无限原语没有有限 `bounds`，请先与有限体做 `.intersect(...)` 或显式传入 `--box`。
- **想做锐利安装孔/平直切口**：不要靠堆高 SDF 分辨率硬抗，直接把有机主体转 `body = sdf.to_manifold(shape, resolution=96)`，再用 `body - m3d.Manifold.cylinder(...)` 做精确流形布尔切割，或直接调用 `shape.flat_bottom(0.0)` / `shape.flat_top(...)`（底层使用解析 `manifold3d.Manifold.trim_by_plane` 精确平面裁切）。
- **薄壁壳体配高细长杆时避免边缘锯齿**：不要把 9mm 薄灯罩和 800mm 细长吊杆塞进同一个大包围盒里做低分辨率 SDF（体素步长会被拉大到 `~9mm`）；应将薄壁有机壳体保留在紧凑包围盒内，或用主平台 `koicad-cad` 建细长吊杆、`koicad-sdf` 专注建紧凑薄壳！

---

## 9. MCP Server 与上线极限压测数据（v2.3.1）

### AI Agent MCP Server（`koicad-sdf-mcp`）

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

暴露 4 个确定性工具：`koicad_sdf_docs`、`koicad_sdf_validate`、`koicad_sdf_build`、`koicad_sdf_benchmark`。

### 上线极限压测实测数据（复核旋转体 + 空腔 + Gyroid TPMS 晶格 + 双平面 `trim_by_plane`）

| 压测项 | 实测结果 |
|---|---|
| `res=192`（3.29M 体素，窄带仅求值 1.27M 点） | **`6.82 s`**，**86,792 面**，水密 `No error`，平均表面残差 **`0.0262 mm`** |
| `res=256`（7.84M 体素，窄带仅求值 2.60M 点） | **`11.87 s`**，**90,430 面**，水密 `No error`，平均表面残差 **`0.0260 mm`** |
| `res=512` 恶意高分辨率防爆测试 | 自动限流至 `7.53M <= 8M` 体素，零 OOM |
| AST 沙盒恶意逃逸攻防测试（3 类载荷） | **3/3 全部拦截** |
| 全量测试套件（`uv sync --extra dev && uv run pytest`） | **211/211 通过**，跨仓导入 **0 违规** |
