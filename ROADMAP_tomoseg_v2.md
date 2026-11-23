---
title: tomoseg v2 — 依托 my_segmentation_tool2 的实施路线（IMOD 在环版）
type: 技术方案 / 实施计划
created: 2026-11-03
status: v2.0 — 取代《方案_cryo-ET分割工具_调研总结与自研路线.md》的 §4 路线部分；§2 的 Amira 拆解仍然有效，作为背景资料保留
supersedes: 方案_cryo-ET分割工具_调研总结与自研路线.md 的 M0–M8 里程碑与 §3.3–§3.9 数据/UI 设计
---

# tomoseg v2 实施路线（IMOD 在环）

## 0. 这一版改了什么，为什么

前提变化：**人工标注在 IMOD 里做，重建 / 降噪 / 缺楔修复在外部做好，工具只吃"标好的训练数据 + 高质量 tomogram"**。
这一条把旧方案里工程量最大、风险最高的两段直接砍掉了，也让"从零重写"变成"在 tool2 上增量"。

| 旧方案 | 新方案 | 省下 / 换来 |
|---|---|---|
| M2 交互标注 UI（Brush/Lasso/Wand/材质/Undo，2 周） | **删除**。标注 = IMOD 的 `.mod` 轮廓 | 省 2 周 + 整个 Zarr 增量写/undo 复杂度 |
| M3 SAM 快标（1 周） | **删除**（保留"导出坐标"能力，未来可选插件） | 省 1 周 + 1.5 s 延迟指标的优化压力 |
| M6 去噪（N2V2 / Noise2Clean / cryoCARE） | **删除**。输入已由 isoNet2 等做过 | 省 0.5 周；但引入新的约束：前处理版本必须锁定 |
| D1 数据层 = OME-Zarr 金字塔（M1，1 周） | **降级为可选**。891 Mvox（3.6 GB）用 MRC memmap + RAM 缓存即可，实测 25 ms/样本 | 省 1 周；4k 级数据再启用 convert |
| D2 UI = PySide6 壳 + napari 嵌入 | **降级为纯 napari QA 视图（只读）** | 省 ~1 周 + Qt 版本冲突风险（旧 R6） |
| D3 2.5D 一等公民 / 3D 非必需 | **保留，但从"算力妥协"改成"实验对照"**：3D 现在是基线（0.683），2.5D 是要被验证的挑战者 | 直接量出哪个更好，不再靠猜 |
| M4 从零训 U-Net（2.5 周） | **已有**：`vesicle_shell/` 训练/推理/评估/损失全部可跑，v2 配方已实测 | 省 2 周以上 |
| M0 用 membrain-seg 跑基线 | **已完成且更好**：自家权重 v2 在 holdout 上 0.683 Dice / 0.547 Surface | 省 3–5 天 |

合计：旧计划 M0–M5 ≈ 8.5 周 → 新版 **P0–P4 ≈ 5.5–6 周**，且第一周就能产出可比数字。

---

## 1. 目标与边界（重写）

### 1.1 一句话

一个**命令行驱动、napari 只读 QA、直接吃 IMOD 标注**的 cryo-ET 分割训练/推理/定量引擎：
把"IMOD 标好的膜 → 训练 → 全卷推理 → 实例分离 → 指标与定量表 → 回到 IMOD 里看"这条链跑通、跑快、可复现。

### 1.2 边界

| 在环内（本工具） | 在环外（不碰） |
|---|---|
| IMOD `.mod` / label MRC 读取与栅格化 | 手动标注、轮廓编辑（IMOD） |
| 训练（3D 与 2.5D）、增强、验证协议 | 重建、CTF、去噪、缺楔修复（isoNet2 / cryoCARE / 外部） |
| 全卷推理、概率图、后处理、实例分离 | SAM / 交互式 AI 标注 |
| 评估报告、per-object 指标、FP/µm³ | 粒子拾取（TomoTwin 等），只导出坐标 |
| 导出 MRC / STL / GLB / CSV / `.mod` | 3D 网格网格化、有限元、DVC |

### 1.3 验收线（可判定，替代旧 §1.2 的 10 条）

评测口径统一为 `eval --protocol blocks`：**整卷留出 + 确定性块 + 内缩 8 体素 + pooled 计数**（细则见 §5）。

| # | 标准 | 阈值 | 现状 |
|---|---|---|---|
| 1 | 人类标注一致性（同一体两人各标一次，Dice） | 先测，用它当模型上限的参考 | **未测，P1 必做** |
| 2 | 留出 tomogram 上膜 Dice（blocks 协议） | ≥ 0.72 | 0.683（v2） |
| 3 | 留出 Surface Dice（1.5 体素容差） | ≥ 0.60 | 0.547 |
| 4 | 训练体上 Dice（in-sample 参照，不作为成绩） | ≥ 0.85 | 0.853 |
| 5 | 实例级：per-object recall @ IoU 0.5 | ≥ 0.60 | 未测，P3 |
| 6 | 假阳性密度 | ≤ 0.5 个 / µm³ | 未测，P3 |
| 7 | 全卷推理（891 Mvox） | ≤ 3 min（现在 ~12 min） | 0.8 s/Mvox |
| 8 | 全卷推理（4k×4k×600，9.8 Gvox） | ≤ 60 min | 估算 ~2.2 h |
| 9 | 训练时长（6 体、800 patch/epoch、60 epoch） | ≤ 100 min（4060 Ti） | ~100 min 实测 |
| 10 | 端到端闭环（一个体：label→训练→推理→导出→IMOD 打开） | ≤ 30 min（人工操作） | P4 gate |

> 第 2 条是分界线。当前 0.683 已经接近但没到；P2 的两个实验（2.5D vs 3D、MW aug + FAM）应该能推过去。若推不过去，先看第 1 条——人类一致性 0.7 的标注集，模型 0.68 就已经是天花板。

---

## 2. 数据契约（IMOD 版，改前必须同步本文档）

### 2.1 输入

```
<project>/
  manifest.yaml                 # 唯一入口：所有体的清单、体素尺寸、split、前处理版本
  images/                       # 只读，永不修改
    tomo11-seg32bit_tomo.tiff   # 实验室实际交付：多页 TIFF，float32，axes=QYX
  labels/
    tomo11-seg32bit_label.tiff  # uint8 {0,1} 膜壳（由 .mod 转换得到）
  raw/                          # 可选：原始 .mod / .mrc 溯源
    tomo11.mod
  runs/                         # 训练产物
  models/                       # 模型库（weights + model_card.json）
  exports/
```

> 已核实（2026-11-03）：交付的就是 TIFF，标签 uint8 {0,1}，7 对 shape 一致；
> TIFF 是 MRC 的左上角裁切（offset 0,0），且**不含体素尺寸**，所以
> `voxel_size_angstrom` 必须由 manifest 声明。`.mod` 通道保留但当前不需要。

`manifest.yaml`：

```yaml
schema: tomoseg/manifest/1
preprocess_id: isonet2-v1        # 前处理版本；训练与推理必须一致，混用直接报错
materials: {1: membrane, 2: capsid, 3: tail_fiber}
label_thickness_voxels: [9, 22]  # 实测：现有 GT 中位 9–21 体素（75–175 Å）
tomograms:
  - id: tomo11
    image: images/tomo11-seg32bit_tomo.tiff
    seg: labels/tomo11-seg32bit_label.tiff
    # 也可 seg: raw/tomo11.mod + object_materials: {membrane: 1}（走 mod2label）
    voxel_size_angstrom: [8.28, 8.28, 8.28]
    missing_wedge_deg: 35        # 从重建参数/tilt 文件读，别拍脑袋
    split: val                   # train | val | test
  - id: tomo15
    ...
```

### 2.2 三条硬规则

1. **`.mod` 只在 P1 栅格化一次**，之后一切以 MRC（或 Zarr）label 为准；`.mod` 保留作溯源。
2. **前处理版本（`preprocess_id`）进 label 和 model_card**。训练用 isoNet2 处理过的数据、推理喂原始重建 → 域偏移，Dice 会掉 0.1 以上，且极难排查。
3. **体素尺寸从 MRC header 读**，不写死在 config；缺楔角从重建参数读。两者都进 model_card。

### 2.3 现有 GT 的一个事实（会影响标注规范）

当前 7 个训练体的膜标签实测：壳内最大距离变换 ≈ 6.7–10.7 体素 → **壳厚约 13–21 体素 ≈ 110–175 Å**，是"厚包膜"而不是单层脂双分子层。若 IMOD 里按 1–2 体素细线画膜，新标签与旧模型完全不可比，也训不出同一类目标。
→ P1 必须把 `label_thickness_voxels` 定下来（`mod_reader` 支持按笔宽描边），并在 QA 里强制检查中位厚度。

---

## 3. 架构：在 tool2 上增量，不重写

### 3.1 包结构（沿用 `vesicle_shell/`，P5 再考虑改名 `tomoseg`）

```
vesicle_shell/
  config.py           改：解析 manifest（保留旧 discover_pairs 兼容路径）
  cli.py              改：加 mod2label / labelqa / manifest 子命令（已完成）
  manifest.py         新：manifest 解析、split 校验、preprocess_id 一致性（已完成）
  label_qa.py         新：壳厚（EDT）、厚度/直径比、连通域、空片率（已完成）
  io.py               保留
  imod/
    mod_reader.py     新：IMOD .mod 解析（IMOD stamp、OBJECT/CONT 块、contour 点、object 名）✅
    rasterize.py      新：闭合轮廓按层填充、开放轮廓按笔宽描边、散点小球 ✅
    mesh.py           新（v2）：mesh 对象体素化
  data/
    dataset.py        改：由 data.py 迁出，加 2.5D 模式（thickness 3/5）、负采样比例（P2）
  ai/
    model.py          保留 UNet3D；新增 UNet2D(in_ch=thickness)
    losses.py         保留 ShellLoss（按目标调 pos_weight）
    augment.py        改：现增强迁入，加 missing_wedge、fourier_amplitude_matching
    train.py          改：leave-2-out、seed 列表、model_card 落盘
    infer.py          改：由 inference.py 迁入；合并逻辑重写（float32、批量、可配 overlap）
    evaluate.py       改：由 validation.py + metrics.py 合并；加 per-object、FP/µm³、blocks 协议
    modelcard.py      新：schema + ModelStore（导入/导出/列表/比较）
  core/
    postprocess.py    扩展：阈值 → watershed 分离粘连 → remove islands → smooth
    instances.py      新：连通域/分水岭实例、每实例属性
  export/
    mrc.py mesh.py csv.py mod_writer.py   新：STL/GLB、CSV、回写 .mod（给 IMOD 看预测）
  ui/qa_viewer.py     新：napari 只读（图像 + GT + 预测 + prob overlay，三视正交）
tools/
  bench.py            新：把这次用的 7+6 块基准固化进仓库（可对任意 checkpoint 跑）
tests/                每个 T 任务至少 1 个单测（现有 tests/test_pipeline.py 保留）
```

### 3.2 复用度

| 现状 | 复用 | 需要动的地方 |
|---|---|---|
| `ShellLoss`（BCE+ Dice + Tversky） | 直接用 | 多类时改 softmax + 每类权重 |
| `UNet3D`（12 M，InstanceNorm+SiLU） | 直接用 | 加 depth/width 配置暴露 |
| `inference.predict_probabilities` | 算法保留 | 合并 0.80 s/Mvox → 目标 0.25；float16 → float32；流式写 probmap |
| `validation.evaluate_volumes` | 框架保留 | 加 per-object、FP/µm³、可配置块数与 margin |
| `postprocess.clean_shell` | 保留 | 加 watershed 分离、实例标号 |
| 缓存 / epoch 重采样 / warmup / 体积级验证 | 已完成 | — |
| `discover_pairs`（文件夹约定） | 保留兼容 | 主力改成 manifest |

---

## 4. 训练配方（P2 的实验矩阵）

### 4.1 起点：已实测的基线

| 配置 | in-sample（tomo15） | holdout（tomo11） |
|---|---|---|
| v1（无增强、patch 级验证、无 warmup） | 0.896 / 0.866 | 0.507 / 0.364 |
| **v2（翻转+旋转+强度、体积级验证、warmup）** | 0.853 / 0.786 | **0.683 / 0.547** |

（Dice / Surface Dice；7+6 块、pooled、内缩 8 体素）

结论已经很清楚：**增强买的是召回（0.349→0.588）和泛化，代价是 in-sample 锐度**。这套增强应当作为默认。

### 4.2 P2 要跑的对照（每次只动一个维度）

| 编号 | 变量 | 取值 | 判定 |
|---|---|---|---|
| E1 | 维度 | 3D patch 64×128×128（现）vs 2.5D thickness=3 vs thickness=5 | 同协议取 Dice/Surface 双高者 |
| E2 | 缺楔增强 | off vs ±(missing_wedge_deg) 傅里叶衰减 | 若训练与推理同源（都 isoNet2）预期收益小，用数据说话 |
| E3 | Fourier amplitude matching | off vs on（对齐训练集径向功率谱） | 跨体泛化看 holdout |
| E4 | 负样本比例 | 目标:背景 = 1:1 / 1:1.5 / 1:2 | 看 FP/µm³ 与 Dice 的折中 |
| E5 | 划分 | 单留出（现）vs leave-2-out | 后者用于早停与方差估计 |
| E6 | 种子 | 3 个种子 | 只有方差 < 0.02 才承认小改动有效 |

**每条都用同一个 `tools/bench.py`，报告贴进 `reports/`。**

### 4.3 训练默认参数（不改就别写新配置）

```yaml
patch_size_zyx: [64, 128, 128]      # 3D；2.5D 用 [1, 512, 512]
batch_size: 2
samples_per_epoch: 800              # 6 体、每体约 130 块
foreground_probability: 0.75
epochs: 60                          # 早停常在 10–30；60 够看趋势
lr: 1e-3  warmup_epochs: 5  min_lr: 1e-6
aug: flip(0.5) rot90(0.5) gain(0.15) offset(0.10) noise(0.03) + [E2/E3]
cache_in_memory: true               # 机械盘必须，否则 1.6 s/样本
validation: volume, interval 5, slabs 6 × [64,320,320]
```

---

## 5. 评估协议（写死，避免各说各话）

```
eval --protocol blocks --blocks 7 --block 64x320x320 --margin 8 --per-object --fp-density
```

1. **留出单位是体（tomogram）**，同体内随机切分一律拒绝（相邻片相关，Dice 虚高 0.1–0.2）。
2. 块选取：按 GT 密度确定性选取（同 seed 每次一样），**所有模型跑同一批块**。
3. 指标在块**内部**算（内缩 8 体素，避开滑窗边界填充）。
4. 报告 pooled 计数（不是块均值）；Surface Dice 用 matched/total 计数聚合。
5. 必报 8 项：Dice / IoU / Precision / Recall / Surface Dice / per-object recall@IoU0.5 / FP per µm³ / 最差 3 例切片图。
6. 报告第一行写清楚**这个体在训练集里还是留出集**。

---

## 6. 里程碑

| 阶段 | 周期 | 主题 | 关键产出 | Gate |
|---|---|---|---|---|
| **P0** | 2–3 天 | 冻结基线 | `reports/baseline_v2.md`、`tools/bench.py` 入库 | 任何人能重跑出 0.683 / 0.547 |
| **P1** | 1 周 | IMOD 接入 + 标注 QA | `.mod→label`、manifest、QA 报告、双标一致性 | 生成 label 与 IMOD 显示重合 > 0.98；厚度中位数在规范内；**人类一致性数字** |
| **P2** | 1.5 周 | 配方升级（E1–E3） | 2.5D 分支、MW aug、FAM、leave-2-out | holdout Dice ≥ 0.72 且 Surface ≥ 0.60 |
| **P3** | 1 周 | 推理与后处理 | probmap 落盘、watershed、per-object、提速 | 891 Mvox ≤ 3 min；报告 8 项齐全 |
| **P4** | 1 周 | 导出与闭环 | MRC/STL/GLB/CSV/.mod、batch+resume、napari QA | 一个人 30 min 跑完闭环 |
| **P5** | 2 周（持续） | 数据扩充与论文级产出 | 学习曲线（Dice vs 训练体数）、3 种子、图表 | 明确"还需要标多少个体" |

**P0–P4 ≈ 5.5 周**（单人 + agent 协作，按每天 4–5 小时有效投入估）。P3 结束即可日常使用。

依赖：P1 依赖人类在 IMOD 里导出一个体的 `.mod`（半天）；P2 可与 P1 后半段并行（用现有 MRC 标签先跑 E1）。

---

## 7. 任务清单（文件级，可勾选）

### P0（2–3 天）
- [ ] P0.1 `tools/bench.py`：把 7+6 块基准固化（参数化 checkpoint、阈值），输出 markdown 表
- [ ] P0.2 `reports/baseline_v2.md`：写入 v1/v2/tool1 三方数字与评测口径
- [ ] P0.3 `WORKLOG.md`：环境（4060 Ti 16 GB / 64 GB RAM / E 盘为 HDD）、已知瓶颈（数据 1.6 s/样本 → 缓存 25 ms）

### P1（1 周）
- [ ] P1.1 `imod/mod_reader.py`：解析 `.mod`（IMOD stamp、OBJECT、CONT、点坐标 z/y/x、CLOSED 标志、object 名）
- [ ] P1.2 `imod/rasterize.py`：闭合轮廓 `skimage.draw.polygon` 逐层填充；开放轮廓按 `label_thickness_voxels` 描边；z 越界裁掉并计数
- [ ] P1.3 `data/manifest.py`：manifest 解析 + `preprocess_id` 一致性 + split 校验（同一体不得跨 split）
- [ ] P1.4 `data/qa.py`：厚度分布（EDT×2）、空片率、前景占比、连通域计数，输出 `reports/label_qa_<tomogram>.md`
- [ ] P1.5 双标实验：挑一个体让人类标两遍（或第二个标），算 Dice——写入 `reports/label_qa_agreement.md`
- [ ] P1.6 单测：`.mod` 往返（读→栅格化→与手工 MRC 对照）、manifest 非法组合必须报错

### P2（1.5 周）
- [ ] P2.1 `ai/model.py` 加 `UNet2D(in_ch=thickness)`；`ai/dataset.py` 支持 2.5D 取样（z±1 堆叠，只监督中间层）
- [ ] P2.2 `ai/augment.py`：`missing_wedge`（傅里叶扇区衰减，角度来自 manifest）、`fourier_amplitude_matching`（径向功率谱对齐，目标谱从训练集预计算并存入 run）
- [ ] P2.3 `ai/train.py`：seed 参数、leave-2-out、每 run 写 `model_card.json`（含 preprocess 参数、体素尺寸、split、指标、commit）
- [ ] P2.4 跑 E1/E2/E3，产出 `reports/ablation_p2.md`（每格一个数字）
- [ ] P2.5 选型结论写回 §4.3 默认参数

### P3（1 周）
- [ ] P3.1 `ai/infer.py`：合并逻辑重写（float32 累加、批量 patch、可配 overlap、Hann 而非三角可选），目标 0.25 s/Mvox
- [ ] P3.2 probmap 落盘（float16，按类一层），label 由阈值+后处理生成（换阈值不动权重）
- [ ] P3.3 `core/instances.py` + watershed：分离粘连囊泡，输出实例标号与每实例体素/表面积/等效力半径
- [ ] P3.4 `ai/evaluate.py`：per-object recall@IoU0.5、FP/µm³、最差 3 例切片出图
- [ ] P3.5 全卷提速验收：891 Mvox ≤ 3 min、4k 级 ≤ 60 min（不达标就降 overlap 或改半分辨率推理）

### P4（1 周）
- [ ] P4.1 `export/`：MRC（已有）、STL/GLB（marching cubes + 简化）、CSV（每实例一行）、`mod_writer`（预测轮廓回写 `.mod` 供 IMOD 打开）
- [ ] P4.2 `batch`：`jobs.yaml` + `--resume`（18 个 `isonet2` 体一次排队）
- [ ] P4.3 `ui/qa_viewer.py`：napari 只读叠加（图像/GT/预测/prob），三视正交 + 十字准星
- [ ] P4.4 文档：`README` 重写为"从 IMOD 到结果"的 5 步，附一条真实命令序列

### P5（持续）
- [ ] P5.1 学习曲线：训练体数 2/4/6/8 → holdout Dice（决定还要标多少）
- [ ] P5.2 3 种子方差、leave-2-out 均值
- [ ] P5.3 论文级图表（膜形态、实例尺寸分布、FP 密度对比）

---

## 8. 吞吐与资源预算（实测，不是估的）

| 项目 | 实测 | 结论 |
|---|---|---|
| 3D UNet 前向（64×128×128） | 25 ms/patch，**40 Mvox/s** 计算吞吐 | 模型不是瓶颈 |
| 端到端滑窗推理（overlap 0.5） | **0.80 s 每百万体素**（8 倍冗余 + 合并开销） | 合并逻辑是瓶颈 |
| 合并（numpy 累加） | 0.12 s/Mvox | 可优化到 <0.03 |
| 2D UNet（512²，batch 8） | 13 Mvox/s（比 3D 还慢，因 512² 大图） | 2.5D 不自动更快，要配小 backbone |
| 训练 step（batch 2） | 195 ms + 数据 | 缓存后 ~220 ms/step |
| 数据读取（HDD，无缓存） | **1.65 s/样本** | 必须 RAM 缓存 |
| 数据读取（RAM 缓存） | 25 ms/样本 | — |
| 显存占用 | 训练 ~3–4 GB（16 GB 可用） | 可上 batch 4 / patch 96³ |

预算表：

| 数据规模 | 现在 | P3 目标 |
|---|---|---|
| 891 Mvox（现数据） | ~12 min | ≤ 3 min |
| 9.8 Gvox（4k×4k×600） | ~2.2 h | ≤ 60 min（必要时半分辨率推理） |

---

## 9. 风险登记册（v2）

| # | 风险 | 影响 | 缓解 | 触发信号 |
|---|---|---|---|---|
| R1 | **标注一致性差**（不同人/批次厚度不同） | 模型上限被锁死，误判为"模型不行" | P1.5 双标 Dice；`label_thickness_voxels` 写进 manifest 并 QA 强校验 | 双标 Dice < 0.85 |
| R2 | 前处理版本混用（isoNet2 vs 原始重建） | 域偏移，Dice 掉 0.1+ | `preprocess_id` 一致性检查，混用直接退出码 2 | 推理结果整体偏灰/漏检 |
| R3 | 训练体太少（现 7 个） | 过拟合，换样品崩 | P5.1 学习曲线定量；至少 12–15 个再谈"工具" | epoch 10 后 holdout 不再上升 |
| R4 | `.mod` 解析歧义（开放轮廓、跨层轮廓、mesh 对象） | 标签错位 | 先只支持闭合 contour + 单层；其余显式报错并计数 | 栅格化后与 IMOD 叠图不重合 |
| R5 | 4k 级数据内存/吞吐 | 打不开、跑不完 | 分块流式 + 半分辨率推理；Zarr 只在必要时启用 | RSS 突增 / 单卷 > 1 h |
| R6 | 小目标（尾丝）体素 Dice 不稳 | 指标虚高/虚低 | per-object + FP/µm³；小目标另设 tile 128–256 与加权采样 | 体素 Dice 高但肉眼漏丝 |
| R7 | 缺楔角随数据集变化 | MW aug 反而引入偏差 | 角度从重建参数读，不写死；E2 用数据判定开关 | 启用后 holdout 掉 > 0.02 |
| R8 | 单卡 4060 Ti 16 GB | 3D patch 上限 | AMP + grad accumulation；patch 96³ 备选 | OOM |

---

## 10. 待拍板（默认答案已给，不拍板按默认走）

| # | 问题 | 默认 |
|---|---|---|
| Q1 | v1 目标结构 | **膜/囊泡**（现有 7 体全是膜，模型已有 0.68） |
| Q2 | IMOD 里膜画多厚 | 按现有 GT 中位厚度（约 13 体素 / 110 Å）先对齐，再讨论是否改细 |
| Q3 | 训练与推理是否统一用 isoNet2 处理后的数据 | **是**，`preprocess_id: isonet2-v1` |
| Q4 | 是否要 copick / OME-Zarr 互操作 | 否，P4 之后再评估 |
| Q5 | 是否要给别人用的图形界面 | 否，napari 只读 QA + CLI；打包留到有人真的要用 |

---

## 11. 前三天就能做完的事

1. `tools/bench.py` + `reports/baseline_v2.md`：冻结 0.683 / 0.547 这个基线（已有脚本，迁进仓库加参数即可）。
2. 让人类在 IMOD 里给**一个**体现有数据导出 `.mod`（不用重标，导出已有轮廓即可），半天内可拿到。
3. 写 `imod/mod_reader.py` + `rasterize.py`，用那一个体验证"栅格化结果与 IMOD 显示重合"。
4. 用现有 MRC 标签**并行**开跑 E1（3D vs 2.5D），不要等 P1 全做完——2.5D 只依赖灰阶 + label。
