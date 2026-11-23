# 基线：my_segmentation_tool2 v1 vs v2（P0 冻结）

冻结日期：2026-11-03　环境：RTX 4060 Ti 16 GB / torch 2.5.1 / CUDA

这份文件是后续所有改动的对照基准。任何新配方都必须用同一条命令、同一批块重跑，并把结果贴进 `reports/`。

## 复现命令

```bash
python tools/bench.py \
  --volume tomo11:7 --volume tomo15:6 \
  --model v2=checkpoints/vesicle_shell_v2/best.pt \
  --model v1=checkpoints/vesicle_shell/best.pt \
  --model "tool1_3d=E:/my_segmentation_tool/checkpoints/my_model_3d.h5#kind=tool1#thr=0.25#patch=32x320x320" \
  --out reports/bench_baseline.md --json reports/bench_baseline.json
```

口径：每体按 GT 密度选取 N 个 64×320×320 块（确定性，所有模型同一批），预测走各自部署配置（归一化、阈值、patch），指标在块内缩 8 体素后计算，**pooled 计数**（不是逐块比值平均）。

## 结果

### tomo11 — tool2 从未训练（tool1 训练过，属上界）

| 模型 | Dice | Recall | Precision | Surface Dice |
|---|---|---|---|---|
| v1（`checkpoints/vesicle_shell/best.pt`, epoch 29） | 0.507 | 0.349 | 0.930 | 0.364 |
| **v2（`checkpoints/vesicle_shell_v2/best.pt`, epoch 10）** | **0.683** | 0.588 | 0.814 | **0.547** |
| tool1 3D（阈值 0.25） | 0.579 | 0.426 | 0.902 | 0.440 |

### tomo15 — 两者都训练过（in-sample，参照而非成绩）

| 模型 | Dice | Recall | Precision | Surface Dice |
|---|---|---|---|---|
| v1 | **0.896** | 0.913 | **0.879** | **0.866** |
| v2 | 0.853 | **0.932** | 0.787 | 0.786 |
| tool1 3D | 0.869 | 0.898 | 0.842 | 0.820 |

## 读法

1. **增强买的是召回与泛化**：留出 Dice +0.176、Surface +0.183，recall 0.349 → 0.588；代价是 precision（0.930 → 0.814）与 in-sample 锐度。
2. **tool1 在 tomo11 上的 0.579 是训练集上界**（它训练时用过 tomo11），不能当作泛化能力。
3. **错误仍以漏检为主**：tomo11 上阈值从 0.5 降到 0.35，dice 单调上升（0.629 → 0.655，4 块子集），所以部署阈值取 0.45–0.5，不要往上调。
4. **0.683 不是产品级**。距离"可直接用于定量"还差数据（现在 7 个训练体），不是差网络。

## 后续 Gate

| 阶段 | 目标 | 当前 |
|---|---|---|
| P2 | 留出 Dice ≥ 0.72、Surface ≥ 0.60 | 0.683 / 0.547 |
| P3 | 推理 ≤ 3 min / 891 Mvox | 0.80 s/Mvox ≈ 12 min |
| P3 | per-object recall@IoU0.5 ≥ 0.60、FP ≤ 0.5/µm³ | 未测 |
