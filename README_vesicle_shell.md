# Vesicle Membrane Shell Segmentation

This package trains and runs a 3D U-Net for cryo-ET vesicle membrane
segmentation. The target is the membrane shell. It does not fill vesicle
interiors and does not output vesicle instance masks.

## Data contract

The configured image and label directories must contain matching MRC files:

```text
tomo11.mrc
tomo11-seg32bit.mrc
```

Labels are expected to be binary `0/1` membrane-shell masks.

Both directories belong to the same training dataset: `images` contains the
model inputs and `labels` contains their corresponding membrane-shell ground
truth. The configured validation tomograms are not external test data; they are
held out from this same training set to monitor overfitting during development.

## Commands

The CUDA-ready environment on this machine is `pytorch-learning`:

```bash
conda activate pytorch-learning
```

Run from the project root:

```bash
python -m vesicle_shell audit --config configs/vesicle_shell.yaml
python -m vesicle_shell train --config configs/vesicle_shell.yaml
python -m vesicle_shell predict --config configs/vesicle_shell.yaml
```

## Running from VS Code

Open `E:\my_segmentation_tool2` as the VS Code workspace. The project is
configured to use the CUDA-ready `pytorch-learning` interpreter.

Use the Run and Debug panel and select one of these launch configurations:

- `Vesicle: Audit dataset`
- `Vesicle: Train`
- `Vesicle: Predict`

The same actions can be started by opening one of these files and clicking the
Run button in the upper-right corner:

- `run_vesicle_audit.py`
- `run_vesicle_train.py`
- `run_vesicle_predict.py`

The default configuration uses `tomo11` as the validation tomogram. Change
`data.val_tomograms` to run leave-one-tomogram-out experiments.

## Outputs

Training writes `best.pt`, `last.pt`, and `history.json` under the configured
checkpoint directory.

Prediction writes one file per input volume:

```text
predictions/vesicle_shell/<input-name>_shell.mrc
```

The prediction pipeline performs thresholding, optional small closing, and
small-component removal. It intentionally never performs hole filling.

Place prediction inputs in:

```text
E:\my_segmentation_tool2\data\vesicle_shell_to_predict
```

Prediction currently accepts `.mrc` files.

## Important settings

- `training.patch_size_zyx` controls the 3D patch size.
- `training.foreground_probability` biases random patch sampling toward
  patches containing membrane voxels.
- `loss.positive_weight` controls the weight of membrane voxels in BCE.
- `postprocess.threshold` controls the binary shell threshold.
- `postprocess.closing_radius` repairs small shell gaps without filling
  vesicles.

## Training recipe options (used by `configs/vesicle_shell_v2.yaml`)

`configs/vesicle_shell.yaml` keeps the original recipe (no augmentation,
patch-level validation, no warmup). The `_v2` config adds three things and
leaves the original checkpoint untouched (`checkpoints/vesicle_shell_v2`):

- **Augmentation** (`augmentation.*`, training only): independent axis flips,
  90-degree in-plane rotations (tomograms are isotropic at 8.28 A, so these do
  not distort vesicle geometry), plus gain/offset/Gaussian-noise jitter on the
  image. Geometric transforms are applied identically to image and label.
- **Volume-level validation** (`validation.mode: volume`): the held-out
  tomogram is sampled with large 3D blocks spread over the whole volume,
  predictions come from the deployment sliding-window path, and all blocks of
  all volumes are pooled into one confusion matrix. The reported Dice is
  therefore a volume-level number, not a mean over small random patches
  (`validation.mode: patches` restores the old behaviour and is the default
  when the `validation` block is absent). `validation.interval` sets how often
  validation runs.
- **Warmup** (`training.warmup_epochs`): linear warmup followed by cosine
  decay, replacing the bare cosine schedule.

Other additions:

- `training.resample_each_epoch` (default `true`): previously the sampler was
  seeded from the sample index alone, so every epoch re-drew exactly the same
  crops. The epoch offset fixes that.
- `data.cache_in_memory` (default `false`): the tomograms live on a spinning
  disk, where one 64x128x128 crop costs ~1.6 s of scattered reads against
  ~0.2 s per GPU step. Caching the training volumes (~1.2 GB each) drops the
  per-sample cost to ~25 ms. Only enable it when the volumes fit in RAM.

Self-checks for these paths (augmentation alignment, epoch determinism, surface
aggregation, volume-validator math, warmup schedule):

```bash
python tests/test_pipeline.py
```

## Inputs: TIFF or MRC (P1)

The lab delivers multi-page TIFF stacks (`<name>-seg32bit_tomo.tiff` +
`<name>-seg32bit_label.tiff`, uint8 0/1 shells). MRC/ST is also supported; the
format is chosen by file suffix, so nothing has to be converted first.

TIFF carries no voxel size, so it must come from the manifest — that is why
`voxel_size_angstrom` is a required manifest field. With a manifest, training,
inference, benchmarking and label QA all read TIFF directly:

```bash
python -m vesicle_shell manifest --manifest manifest.example.yaml
python -m vesicle_shell train    --config configs/train_manifest.yaml
python tools/label_qa_all.py     --manifest manifest.example.yaml
python tools/bench.py            --manifest manifest.example.yaml \
                                 --volume tomo11:7 \
                                 --model v2=checkpoints/vesicle_shell_v2/best.pt
```

`configs/*.yaml` accepts either `data.manifest` (preferred, multi-tomogram with
real splits) or the legacy `data.image_dir` / `data.label_dir` folder pair.

Manual annotation stays in IMOD; `mod2label` is available when labels come
straight out of `.mod`, but it is not needed for the current TIFF delivery.

### If labels come from `.mod`

```bash
# 1. .mod -> uint8 label MRC on the tomogram's grid
python -m vesicle_shell mod2label \
  --mod raw/tomo11.mod --ref raw/tomo11.mrc \
  --materials membrane:1,capsid:2 --stroke-radius 1 \
  --out labels/tomo11_membrane.mrc

# 2. label QA (thickness, components, empty slices) against the expected shell width
python -m vesicle_shell labelqa --label labels/tomo11_membrane.mrc --thickness 10,22

# 3. validate the manifest (splits, files, preprocess_id)
python -m vesicle_shell manifest --manifest manifest.yaml
```

- `mod2label` fills closed contours as polygons and strokes open contours with
  `--stroke-radius` voxels. Keys in `--materials` may be object names or object
  numbers (1-based numbering is auto-detected and reported).
- `labelqa` reports median shell thickness from the distance transform plus a
  `thickness / diameter` ratio: near 1 means the labels are solid bodies, well
  below 1 means a shell. Compare the median against
  `label_thickness_voxels` before training — a 2-voxel line annotation and a
  20-voxel envelope annotation are not the same target.
- `reports/label_qa_existing.md` holds the QA run over the seven current labels.

Benchmark any checkpoints on identical blocks (this is the number to quote):

```bash
python tools/bench.py --volume tomo11:7 --volume tomo15:6 \
  --model v2=checkpoints/vesicle_shell_v2/best.pt \
  --model v1=checkpoints/vesicle_shell/best.pt \
  --out reports/bench_baseline.md
```

See `ROADMAP_tomoseg_v2.md` for the milestone plan and `WORKLOG.md` for the
measured environment, bottlenecks and gate status.



## Default model: 3-seed ensemble

Whole-volume tomo11 (held out): Dice 0.639 / precision 0.654 / recall 0.625,
357 instances, FP 646 per um^3. Beats every single seed by more than the seed
noise floor (+-0.02). Costs 3 forward passes (about 9 min per 891 Mvox).

```bash
python tools/predict_one.py --manifest manifest.yaml --tomo <id> --out-dir predictions/<id>   --checkpoints s7=checkpoints/seed_2p5d_s7/best.pt,s13=checkpoints/seed_2p5d_s13/best.pt,e1=checkpoints/e1_2p5d_t3/best.pt   --threshold 0.45 --min-component-voxels 1500 --save-prob --save-instances
```

## Analysis, export, batch (P3/P4)

```bash
# 1. predict one tomogram, keep the probability map and instance ids
python tools/predict_one.py --checkpoint checkpoints/seed_2p5d_s7/best.pt   --manifest manifest.yaml --tomo tomo11 --out-dir predictions/qa_tomo11   --save-prob --save-instances

# 2. score it (voxel + object + coverage + FP per um^3)
python -m vesicle_shell eval --pred predictions/qa_tomo11/tomo11_shell.mrc   --manifest manifest.yaml --tomo tomo11 --min-voxels 1500   --out reports/eval_tomo11.md

# 3. export numbers and geometry
python -m vesicle_shell export --label predictions/qa_tomo11/tomo11_shell.mrc   --out exports/tomo11 --formats csv,stl --min-voxels 1500 --max-stl 5

# 4. eyeball the worst slices without napari
python tools/preview.py --prob predictions/qa_tomo11/tomo11_prob.npy   --gt <label.tiff> --pred predictions/qa_tomo11/tomo11_shell.mrc   --out previews/tomo11 --n 6 --scale 2

# 5. model card (weights hash + geometry + preprocessing)
python -m vesicle_shell modelcard --checkpoint checkpoints/seed_2p5d_s7/best.pt

# 6. batch with resume
python tools/batch.py jobs.yaml --resume
```

Notes that cost us measurements to learn:

- `--min-voxels` must be scaled to the object size. Real membrane patches are ~1e4
  voxels; filtering at 16 or 64 kept ~1200 speckles and inflated false positives by
  ~4x. 1500 is the current default in all configs.
- Object metrics only mean something when the evaluation filter matches the
  deployment filter.
- `summary`: the current target is a membrane *detector* (whole-volume Dice 0.60,
  dense-block 0.69). Instance-level claims need instance ground truth — the
  annotations are open membrane traces, so vesicle bodies cannot be derived from
  them (only 7 of 239 GT components enclose a lumen).

## Interactive QA viewer (separate environment)

napari pulls ~55 packages (pandas, dask, PyQt5, vispy) that have no business in the
training environment, so the viewer lives in its own conda env:

```bash
conda create -n tomoseg-viewer python=3.10 -y
C:/Users/oy763/.conda/envs/tomoseg-viewer/python.exe -m pip install "napari[pyqt5]" mrcfile tifffile

C:/Users/oy763/.conda/envs/tomoseg-viewer/python.exe tools/qa_viewer.py --show   --image <tomo.tiff> --gt <label.tiff>   --pred predictions/qa_tomo11/tomo11_shell.mrc --prob predictions/qa_tomo11/tomo11_prob.npy
```

Layers: image (grey) / probability (magma) / GT (green) / prediction (red), physical
scale in angstroms, read-only. Verified on tomo11 (224x1947x2044, 4 layers) and
tomo15 (158x1048x1328).

## Instance evaluation (needs a lumen annotation)

```bash
python tools/check_lumen.py --lumen labels/tomo11_lumen.mrc --membrane <label.tiff> --voxel-size 8.28
python -m vesicle_shell eval --instances --pred-instances <pred_instances.mrc>   --gt-instances labels/tomo11_lumen.mrc --iou 0.5 --out reports/eval_instances_tomo11.md
```

Spec for the annotation: `docs/lumen_annotation_spec.md` (material 2 = lumen, 20-30
vesicles, no leaking objects, freeze the sha256 before tuning anything).

## Regression yardstick

Every experiment used to be judged against a number recalled by hand, and changes
inside the seed spread (+-0.02 Dice) were repeatedly read as improvements. One
command now produces every metric and compares it to a frozen baseline:

```bash
python tools/regress.py --manifest manifest.yaml --tomo tomo11   --pred predictions/<id>/<id>_shell.mrc   --baseline reports/regression_baseline.json   --out reports/regression_<id>.md
```

Runtime on a 891 Mvox volume: **130 s** (voxel+patch 38 s, two instance passes 11 s
each, GT bodies served from `cache/bodies/`). `--surface` adds about 4 minutes and is
off by default; surface Dice tracks Dice closely enough that it is not worth paying
for on every run.

Add `--update-baseline` only when a change is deliberately accepted; the tolerance
per metric (Dice 0.02, recall/precision 0.03, instance F1 0.06, volume bias 0.05)
is the measured seed-to-seed spread, not a wish.

Frozen baseline (tomo11, 3-seed ensemble):

| stage | metric | value |
|---|---|---|
| voxel | Dice / recall / precision | 0.639 / 0.625 / 0.654 (worst LOO fold; LOO mean 0.788) |
| voxel | surface Dice | 0.416 |
| bodies | GT / predicted, interior volume ratio | 60 / 63, 0.99 |
| instance @0.5 | TP/FP/FN, precision/recall/F1 | 26/37/34, 0.413/0.433/0.423 |
| instance @0.5 | median volume error | 5.9% |
| instance @0.3 | F1, volume error | 0.520, 8.7% |
| false positives | per um^3 (patches / bodies) | 646 / 73 |

## Which membrane never becomes a vesicle

```bash
python tools/body_qc.py --label <label.tiff> --out reports/body_gaps_<id>.csv
```

Reports membrane voxels farther than `--band-reach` (default 10, half the band
thickness) from any derived body, clustered with centres so the missing strokes can
be added where they are actually missing. On tomo11: 35% of the annotated membrane
is within reach of a body, 65% is not -- the annotation contains sheets and arcs,
not only vesicles.

## One command per tomogram

`tools/batch.py` now drives the whole chain, with resume:

```bash
python tools/batch.py jobs/pipeline_tomo11.yaml --resume
```

Job types: `predict` (single checkpoint or `--checkpoints` seed ensemble), `regress`
(all metrics vs the frozen baseline), `bodies` (shell -> vesicle instances),
`export` (CSV/STL), `preview` (worst-slice PNGs). The state file
`<jobs>.yaml.state.json` records what finished, so a failure at stage 4 does not
redo stage 1.

Typical wall time for one 891 Mvox volume: predict 9 min (3 models), regress 12 min,
bodies 4 min, export 1 min, preview 3 min.

## Scope the tool is honest about

- Membrane detection: whole-volume Dice **0.788 +- 0.080** from seven leave-one-out
  folds (median 0.804, range 0.627-0.868). The 0.639 quoted in older notes is the
  worst fold (tomo11) and is kept only as the documented worst case.
- Vesicle quantification: measurable on the 60 vesicles whose contours close in the
  annotation; instance F1 0.42 at IoU 0.5, median volume error 5.9%.
- The remaining 65% of annotated membrane lies farther than 10 voxels from any
  derived body: it is sheets and open arcs, and no post-processing invents the
  missing part of a contour. Counting vesicles over the whole volume is therefore
  not a claim this tool makes.

## Running on a new tomogram that has no annotation

A manifest that only lists inference volumes is valid (`split: test`, `seg` omitted):

```yaml
tomograms:
  - id: my_volume
    image: E:/data/my_volume.mrc
    split: test
    voxel_size_angstrom: [8.28, 8.28, 8.28]
```

```bash
cp jobs/pipeline_newvolume_template.yaml jobs/pipeline_my_volume.yaml   # edit TOMOID
python tools/batch.py jobs/pipeline_my_volume.yaml --resume
```

Predict (~9 min) -> preview PNGs (worst slices, or the busiest slices when there is no
GT) -> bodies -> CSV/STL. Add a `regress` job only once the volume is annotated.

## 图形界面（日常使用入口）

双击桌面（或仓库根目录）的 **`囊泡分割工具`** 快捷方式：无任何黑色命令行窗口，
浏览器自动打开 `http://127.0.0.1:8765`。

- 快捷方式 = `pythonw.exe app\workbench.py 8765 --open-browser`，工作目录为仓库根；
- 启动痕迹与错误写入 `app/server.log`（pythonw 没有控制台，崩溃时靠它排查）；
- 菜单 **退出** 即可结束进程，不需要去任务管理器；
- 需要看日志时用 `run_gui.bat`（带控制台）或直接 `python app\workbench.py 8765`。

- 左侧选重建体（自动从 manifest 读取，标出 val/train 与是否有标注）、调阈值；
- **一键全流程** = 预测膜 → 派生囊泡体 → 导出 CSV/STL → 出预览图（有标注时）；
- 也可以只跑其中一步；
- **在 napari 中查看**：用独立环境 `tomoseg-viewer` 打开新窗口，图层为图像/GT/预测，
  按 8.28 Å 设物理尺度；任务运行中也能开（只是读磁盘文件）；
- 跑完显示：囊泡数、中位直径、p10–p90、总体积，预览图（红=多检、绿=漏检、黄=命中），
  以及掩膜/囊泡体/CSV/报告的下载链接；
- 运行日志实时显示，同一时间只跑一个任务（GPU 独占）。

界面只是把 `tools/predict_one.py`、`vesicle_shell bodies/export`、`tools/preview.py`、
`tools/regress.py` 按顺序调起来，**用的还是命令行那套代码**，所以界面上看到的结果与
`reports/regression_tomo11.md` 的数字同源。

服务端只监听 127.0.0.1，只允许访问 `predictions/ exports/ previews/ reports/` 四个目录下的文件。
关闭黑色命令行窗口即停止服务。

## 工作台（Amira 风格界面）

`app/workbench.py` + `app/index.html`，用 `python app/workbench.py 8765 --open-browser` 启动
（桌面快捷方式已指向它）。

| 面板 | 内容 |
|---|---|
| 菜单 | 导入数据 / 新建训练 / 运行预测 / 评分 / napari / 退出 |
| 左侧项目树 | 数据（含 val/train 标签）、模型库（Dice 徽章 + 验证曲线）、预测结果 |
| 中间视图 | 切片查看器（z 滑块、播放、↑↓、预测=红、标注=绿、概率=热图）或 **3D 表面视图** |
| 右侧属性 | 选中对象的属性；训练时变成实时曲线（loss + 验证 Dice，每 2.5 s 刷新） |
| 底部控制台 | 子进程日志流 + 进度条 |

3D 视图是服务端渲染的着色表面（正交投影 + Lambert 光照 + z 缓冲），不依赖 WebGL：
首次渲染约 5 s（建表面几何），之后转台约 0.1 s/帧。

接口：`/api/volumes` `/api/models` `/api/predictions` `/api/shape` `/api/slice`
`/api/render3d` `/api/job/<id>` `/api/upload/<name>`(PUT) `/api/dataset` `/api/train`
`/api/predict` `/api/score` `/api/napari` `/api/shutdown`。

## 3D 视图的导出

3D 模式下工具栏右侧有两个按钮：

| 按钮 | 产物 | 实测 |
|---|---|---|
| **存 PNG** | 当前视角的着色渲染 | tomo11 0.14 MB / tomo15 0.13 MB |
| **存 STL** | 表面网格（Å 单位，二进制 STL） | tomo11 24.2 MB / 483,376 三角面（step 4）；tomo15 8.9 MB / 178,444 面 |

文件落在 `exports/render3d/<体>_<layer>_<时间戳>.{png,stl}`，界面同时给出下载链接。
STL 由 `skimage.measure.marching_cubes` 在降采样掩膜上生成（目标 ≤ 8 M 体素），
顶点乘以体素尺寸换算成 Å，可直接拖进 ChimeraX / PyMOL；坐标已验证与体尺寸一致
（tomo15 跨度 129 × 864 × 1096 nm）。

接口：`POST /api/export3d {volume, layer, format, az, el}` → `{path, size_mb, url[, triangles]}`。

## 换目标物时要调的三个参数（界面里可改）

| 参数 | 位置 | 作用 | 实测差异 |
|---|---|---|---|
| 阈值 | 体属性面板 | 概率二值化 | — |
| **最小对象体素** | 体属性面板 | 什么算一个实例 | tomo15 上 1500 → 26 个；300 → **210 个** |
| **拆分粘连** | 体属性面板 | 分水岭按距离变换拆开粘连对象 | 命令确认带 `--split-touching` |
| 预期厚度 | 导入对话框 | 标注 QA 的厚度范围（全局） | 写入 manifest `label_thickness_voxels` |
| **目标类型** | 训练对话框 | 薄壳 / 实心；记录在 `runs/ui/<名字>/meta.json`，模型库显示 | — |

选择会被记在浏览器 localStorage，下次打开沿用。

配套接口：`POST /api/bodies`（从任意预测派生体，min_voxels 可传）、
`POST /api/export_labels`（直接从掩膜导出 CSV/STL，实心目标不必先派生体）。

**为什么需要这些**：工具本身是通用二值分割器，但默认值是按膜壳调的（1e4 体素的对象、
阈值 0.45）。换成小颗粒或纤维时，如果最小对象仍是 1500，结果会被全部当碎屑删掉。

## 参数旁边的问号（界面内帮助）

每个可调参数旁都有 `?`：阈值、最小对象体素、拆分粘连、预期厚度、体素尺寸、数据划分、
训练轮次、随机种子、目标类型。点开是一张卡片，固定四段：

1. **是什么** —— 用领域语言解释，不讲代码；
2. **推荐值** —— 给出数值和支撑它的实测（例如阈值 0.45 vs 0.50 的 Dice 都是 0.639）；
3. **举例** —— 本项目的真实数字（tomo15 上最小对象 1500→26 个实例、300→210 个）；
4. **常见错误** —— 最容易踩的那个坑（例如换小目标却忘了改最小对象，结果全被当碎屑删掉）。

内容集中在一处（`HELP` 对象 + `showHelp()`），改一处全界面生效；弹层独立于主对话框，
可以在填表过程中随时点开、关掉后继续填。

## 能力边界说明（对外交付用）

`docs/capability_and_limits.md` / `.html` / `.pdf`——给合作者看的一页式说明：能做什么、实测到什么程度、
明确不能做什么、新数据的标准流程、什么情况下可以放心用。引用数字时请连同口径
（全卷 / 块级、留出 / 训练体、单模型 / 3 种子集成）一起给出。

## 在公开数据上测试

```bash
python tools/fetch_public.py <url> -o data/public/x.mrc -n 8
python tools/import_public.py --image data/public/x.mrc --mask data/public/x_mask.mrc     --id empiar13270-L12 --voxel 10 --resample-to 8.28 --split test
python tools/domain_gap.py --manifest manifest.yaml --tomo empiar13270-L12     --checkpoints s7=checkpoints/seed_2p5d_s7/best.pt,s13=...,e1=... --thresholds 0.35,0.45,0.55
```

**先查极性**：膜在重建里是暗的就勾「对比度 · 反向」（清单 `invert: true`）。
EMPIAR-13270 上不勾 Dice 0.000，勾上 0.173——同一份权重，只差一个符号。
零样本分数低是域差异，正常用法是在目标数据上重训（见 `reports/domain_gap_public.md`）。

### 在新数据集上重训（实测）

```bash
python -m vesicle_shell.cli train --config configs/public_eres_2p5d.yaml   # 2 训 1 验
python tools/domain_gap.py --manifest manifest.public_eres.yaml --tomo <留出体>     --checkpoint checkpoints/public_eres/best.pt --thresholds 0.35,0.55,0.75,0.85 --invert
```

EMPIAR-13270 上：留出 Dice **0.638 @0.85**（零样本只有 0.17）。**阈值必须重扫**——
自有数据 0.45 最好，这份数据要到 0.85–0.90。见 `reports/retrain_public_eres.md`。

### 经验法则（两次跨数据集实验之后）

1. **先查极性**，再查**像素尺寸**：两者任一不匹配，零样本 Dice 会掉到 0.1 以下，且失败方式不同
   （极性错 → 什么都不找到；尺度错 → 画得太胖，厚度比 >1.3）。
2. **零样本不要用于交付**。重训是必需的，不是优化。
3. **至少 3 个训练体**。1 个训练体时验证分可比留出分高 0.30（S. pombe：0.643 vs 0.344）。
4. 重训后**必须重扫阈值**（ERES 0.85–0.90、S. pombe 0.65+，自有数据 0.45）。

### 导入时自动体检（极性 + 体素尺寸）

`vesicle_shell/screen.py` 在登记数据时跑两项检查，结果直接写进界面控制台：

- **极性**：比较标注内外的强度中位数。膜比背景亮 → 自动勾「反向」并在清单写 `invert: true`；
  膜比背景暗 → 不动。两次踩坑（EMPIAR-13270 膜亮、EMPIAR-10988 膜暗）都靠这一步一次性判对。
  实测：ERES 对比 +0.68（判「需反向」）、S. pombe −0.14（判「不需」）、自有 tomo15 −3.57。
- **体素尺寸**：与模型训练的 8.28 Å 比，超出 1.15–0.87 区间就警告，说明会差多少倍、该怎么办。

### 扫阈值（界面上叫「扫阈值」）

```bash
python tools/thr_scan.py --prob predictions/<run>/<tomo>_prob.npy     --manifest manifest.yaml --tomo <tomo> --thresholds 0.35,0.45,...,0.85
```

在已保存的概率图上扫一遍（纯 numpy，不占 GPU），给出每个阈值的 Dice/recall/precision/厚度，
把最佳阈值写进 `<tomo>_prob_thrscan.json`，界面读回后自动填进阈值框。

实测最优点差别很大：自有 tomo4-0720-bin2 → **0.85**（Dice 0.862）、ERES L27 → 0.85–0.90、
S. pombe TS_041 → 0.65+、而默认 0.45 只在部分体上最优。**不要继承别的体上的阈值。**

### 一键跑通（菜单：流程 · 一键跑通，或 `POST /api/pipeline`）

把"导入 → 训练 → 预测 → 扫阈值 → 评分"压成一个任务，四步串行、失败即停并保留日志：

```json
POST /api/pipeline {"name":"项目名","test_tomo":"评测体","epochs":60,"seed":42,
                    "target_type":"shell","min_voxels":1500,
                    "thresholds":"0.35,0.45,0.55,0.65,0.75,0.85"}
```

- 训练体取自清单里 `split: train` 的全部体；`test_tomo` 可指定任何带标注的体（不指定则优先 test、其次 val）；
- 训练完用新模型在评测体上推理（阈值先取 0.45），再用保存的概率图扫阈值；
- 扫完把最佳阈值回填到界面阈值框，报告落在 `reports/ui_<名字>.md`。

实测（1 轮 smoke 跑通全链路）：四步状态依次 `1/4 训练 → 2/4 预测评测体 → 3/4 扫阈值 → 4/4 评分`，
Dice 0.353（1 轮模型，仅验证管道）。

### 跨数据集/跨成像的经验（三次对照实验之后）

| 情形 | 结果 |
|---|---|
| 零样本换数据集 | 0.08–0.23（极性错 → 0；尺度错 → 画太胖） |
| 重训 1 个体 | 留出 0.34（ERES 上 0.64） |
| 重训 2 个体 | 留出 0.44（+0.05，远小于扫阈值的 +0.10–0.15） |
| 换更好的成像（VPP） | 验证 +0.09，留出 −0.01 |

**真正的瓶颈是体间标注异质性，不是模型，也不是对比度。** 同一数据集内不同体的可学习性
可以差 0.3–0.4 Dice。详见 `reports/cross_dataset_spe.md`、`reports/vpp_check.md`。
