# 质检诊断、性能与避坑指南

---

## 1. 读懂 CLI 输出的质检指标

每次运行 `uv run koicad-sdf build ...` 都会打印如下诊断 JSON：

| 字段 | 健康标准 | 异常时意味着什么 |
|---|---|---|
| `watertight` | 必须为 `true` | 网格存在非流形或退化错误 |
| `num_components` | 单个零件通常应为 **`1`** | `> 1` 说明存在**悬浮碎岛**或未连接部件（如灯罩未与灯杆相连、晶格边缘断裂） |
| `warnings` | 必须为 `[]` | 包含连通分量分离或自动清理提示 |
| `mean_abs_residual_mm` | 通常 `< 0.05 mm` | 偏大说明分辨率过低或存在强非 Lipschitz 变形（极大 `twist`/`scale`） |
| `max_abs_residual_mm` | 通常 `< 1.0 mm` | 若突增至 `> 5 mm`，检查是否存在不连续接缝或 `circular_array(..., mode="fold")` 越界 |
| `narrow_band_used` | 大网格应为 `true` | 两阶段 `B=4` 窄带采样生效，跳过约 50%–75% 空白体素 |

---

## 2. 常见报错与单步修复表

| 报错或现象 | 根因 | 单步修复 |
|---|---|---|
| `empty volume inside bounds ...` | 模型位于采样盒外部，或壁厚远小于体素步长 | 返回前加 `.fit_box(box, anchor_z="min")`，或检查坐标与分辨率 |
| `Cannot align/fit_box/auto-bound unbounded SDF3` | 对 `gyroid`/`plane`/开区间 `slab` 调用了自动定界或排版 | 先与有限原语做 `.intersect(...)`，或改用 `.perforate(...)` |
| `Mesh has N disconnected components` | 部件间无重叠、薄壁被穿孔或晶格边缘有浮岛 | 给连接处加 `overlap`（或支撑辐条），或传 `keep_largest_component=True` |
| 薄壁器皿出现破洞或蕾丝状边缘 | 壳壁 `< 2.5 * voxel_step` 或 `diff` 的 `k` 过大 | 增厚壁厚至 `>= max(6.0, 3 * voxel_step)` 且 `k <= 0.4 * wall` |
| `exceeds sandbox limit (1024)` | `revolve`/`spline_tube` 采样段过多或 `PolarLocations` 乘以高成本节点 | 减少控制点（`5–8` 点配 `smooth_profile=True` 足够顺滑）或使用 `circular_array` |
| `box is None` / `pass --box` | 脚本读取了 `box["size"]` 但 CLI 未传 `--box` | 写成 `shape.fit_box(box) if box else shape`，或在 CLI 传 `--box x0,y0,z0,x1,y1,z1` |

---

## 3. 沙箱安全配额速查

在沙箱内执行 `build(sdf, m3d, params, box)` 时生效的硬限制（超限抛出 `SdfSandboxViolationError`）：

- **允许导入**：仅 `math`（禁用大数爆炸函数）与 `typing`；禁止 `numpy`、`os`、`sys`、`while`、`class`、私有属性与代理属性篡改。
- **网格分辨率**：`12 .. 256`（窄带模式体素上限 `8,000,000`，推荐草图 `48–64`、日常 `72–96`、精雕展示 `112–144`、大件高精 `160–256`）。
- **几何复杂度上限**：
  - `SDF` DAG 总节点成本：`<= 1024`
  - 轮廓/多边形点数：`<= 256`；`loft_sections` 截面数：`<= 32`
  - `Locations` / `PolarLocations` / `GridLocations` 组合数量：`<= 256`
  - 单次脚本 `sdf.to_manifold()` 调用：`<= 16` 次；`.tight_bounds()`：`<= 16` 次（分辨率上限 `32`）
  - 默认墙钟超时：`15.0 s`（CLI 可通过 `--timeout` 调大）

---

## 4. 引擎加速机制（自动生效，零额外代码）

1. **`float32` 两阶段 `B=4` 窄带采样**：先以 `4×` 粗步长探测表面所在区块并做前沿符号一致性扩展，仅在表面附近精细求值，跳过 50%–75% 空间体素。
2. **DAG 子表达式单批缓存（`eval_memo_context`）**：在每个体素批次内自动复用 `.hollow()`、`.perforate()` 和共享基准体节点的求值结果（单调 `node_id` 零碰撞）。
3. **零等值面梯度投影**：沿数值梯度把 Marching Cubes 顶点精确投影回 `f(p) == 0`，在较低分辨率下也能获得 5–70 微米级表面精度。
