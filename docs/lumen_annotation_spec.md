# Lumen 标注规范（实例级评测集）

> 目的：现有膜标注（9–21 体素厚、不闭合）无法定义囊泡实例——tomo11 的 239 个连通域里只有 7 个围出封闭腔。
> 要测量"数对几个囊泡、尺寸分布准不准"，必须先有一小块**实例真值**。这份规范说明怎么标、标多少、怎么验收。

## 1. 标什么

**给囊泡内部的空腔（lumen）单独一个材质**，不要改掉已有的膜标注。

- 标签值：`lumen = 2`（膜保持 `1`）
- 在 `manifest.yaml` 的 `materials` 里加一条：`2: lumen`
- 只标**腔体**（膜内边界以里的部分），不要包含膜本身；膜与 lumen 之间允许有 1–2 体素的空隙

> 为什么单独一个材质而不是把膜填实：膜是训练目标，lumen 是评测与实例化的真值。两者分开，膜模型不用重训。

## 2. 标多少、标在哪

| 项 | 要求 |
|---|---|
| 数量 | **20–30 个囊泡**（同一体的不同 z 层分散开） |
| 选择标准 | 边界清楚、无严重缺楔伪影、直径覆盖大中小（例如半径 15 / 25 / 40 体素各若干） |
| 位置 | 优先选**离体边界远**的（贴边的囊泡会被体积裁切，内部不闭合） |
| 不要标 | 相互粘连到分不清单体的、只剩半个的、纯伪影 |

## 3. 怎么标（IMOD）

1. 打开该体的重建（`*.mrc` / TIFF），加载已有膜 model。
2. 新建一个 object，改名 `lumen`，颜色建议绿色。
3. 逐层沿**腔体内边界**画**闭合轮廓**（closed contour）；囊泡跨多少层就画多少层。
4. 相邻层轮廓应基本同心、平滑过渡；不要跨层跳变。
5. 保存为 `*.mod`，再按仓里的流程栅格化：`python -m vesicle_shell mod2label --mod ... --ref <tomo> --materials lumen:2 --out labels/<tomo>_lumen.mrc`
   - 若你用 TIFF 交付，直接导出 `uint8` 的 lumen 掩膜 TIFF 也可以，命名 `<tomoid>-lumen_label.tiff`。

## 4. 验收（跑这两条，数字写进 WORKLOG）

```bash
# 1) 形态检查：每个 lumen 应闭合、尺寸合理、与膜不重叠
python tools/check_lumen.py --lumen labels/tomo11_lumen.mrc --membrane labels/tomo11-seg32bit_label.tiff --voxel-size 8.28

# 2) 实例评测（模型预测的实例 vs 你的 lumen 真值）
python -m vesicle_shell eval --instances --pred-instances predictions/qa_tomo11/tomo11_instances.mrc \
  --gt-instances labels/tomo11_lumen.mrc --iou 0.5 --out reports/eval_instances_tomo11.md
```

`check_lumen.py` 会报：

- 每个 lumen 的体积、等效半径、是否**完全闭合**（不与体边界连通）
- 与膜的重叠率（> 30% 说明画到膜上了，需要收一点）
- 尺寸分布（给评测集一个可引用的基线）
- 明显问题：体积 < 500 体素、长宽比 > 4、与另一个 lumen 相交

## 5. 这份真值能回答什么

- **实例 recall / precision**：模型找到的囊泡占真值的比例（不再受"膜碎片"干扰）
- **尺寸精度**：预测体积 vs 真值体积的偏差（定量生物学真正关心的）
- **计数误差**：每 µm³ 的个数误差

## 6. 注意

- 不要为了"让模型好看"去挑容易的例子；**包含 2–3 个难例**（贴膜、部分遮挡）才有判别力。
- 标注完成后**先冻结**（记 sha256 到 WORKLOG），之后调模型不许再改这批真值。
