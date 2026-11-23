---
title: 方案_cryo-ET tomogram 分割工具 — Amira 拆解、调研总结与自研路线（交接文档）
type: 技术方案 / 交接文档
tags: [cryo-ET, cryo-EM, segmentation, Amira, Avizo, deep-learning, SAM, 2.5D, tooling, 自研软件, roadmap]
created: 2026-11-03
author: Hermes (Mac mini, 欧阳 Ruochen)
status: v1.0 — 可交接执行，尚未写任何代码
source: Thermo Fisher Amira/Avizo datasheet + 2023.1/2023.2/2024.1/2024.2 release notes + 2025.1 公告 + Xtra Library；现场 PPT（7 页）
supersedes: 调研_Amira软件功能拆解与自研tomogram分割工具方案.md（同目录，已合并进本文件）
---

# cryo-ET tomogram 分割工具：Amira 拆解 + 自研路线

> **一句话**：Amira 值得抄的不是算法（全是公开的 U-Net / SAM / N2V），而是三样工程化的产品形状——① 标注→训练→推理→评估在一个 workroom 里闭环；② 2.5D 作为默认档位（2D 标注成本拿 3D 上下文）；③ 模型即资产（参数、ROI、指标随模型存，可导入导出、可复现）。
> **难的那层是交互与大数据的工程，而这层恰好是 Amira 最贵、最 Windows-locked 的地方** —— 这就是我们要做的。

---

## 0. 给接手的 Agent（必读）

### 0.1 这份文档是什么

这是一份**交接文档**，不是评测。你（实验室电脑上的 Hermes）接到的任务：**从零实现一个 cryo-ET tomogram 分割工具**，对标 Thermo Fisher Amira 的 Segmentation+ workroom，但跨平台、开放格式、可脚本化。

作者已完成：Amira 功能面拆解、开源生态对标、技术选型、里程碑拆分、验收数字。
作者**未完成**：一行代码都没写。

人类用户是 cryo-ET 结构生物学家（研究噬菌体，如 φKp24，PDB 8AU1/8BFP；也做 cryo-ET / in-cell IPET / segmentation）。**他不是程序员，不要让他写代码**；他要的是能双击打开、能把膜/衣壳/尾丝标出来、能导出定量结果的工具。

### 0.2 三条不能推翻的决策

如果不先跟人类确认就改这三条，等于重做：

| # | 决策 | 理由 |
|---|---|---|
| **D1** | 数据层 = **OME-Zarr 多分辨率金字塔**，源文件（MRC/ST）只读保留，绝不自造私有格式 | 私有格式正是被拆解对象的原罪；Zarr 是 copick / CZ cryoET Data Portal / OME-NGFF 的底座；顺带解决 out-of-core |
| **D2** | UI = **PySide6 桌面壳 + napari Viewer 作为 QWidget 嵌入** | napari 白送多分辨率大体积渲染、三视图、3D、图层；自研渲染要 6 人月起 |
| **D3** | 训练 = **PyTorch，`device=auto`（mps/cuda/cpu），2.5D 为一等公民，3D 不是 v1 必选** | 人类主力机是 Mac mini（M5 Pro/48 GB/Metal），MPS 对 2D conv 支持好、对 3D conv 有算子回退；2.5D 是性价比最高的档位 |

其余决策见 §3.2、§6、§9。

### 0.3 你接手后最先做的四件事（按顺序，别跳）

1. 通读本文件 §1–§6，**不要**急着装包。
2. 跑 §0.4 的环境探测，把结果写进 `WORKLOG.md`。**如果实验室机器没有 NVIDIA GPU，立刻告诉人类**——这会影响 M4 阶段（但 M0–M3 不受影响，可先做）。
3. 按 §4.2 的 M0 任务执行：装依赖 + 拉公开数据 + **用现成开源模型跑出基线数字**（不写自己的代码）。把数字报给人类。
4. 基线数字出来之后，才动 §5 的仓库骨架。

### 0.4 环境探测清单（复制粘贴就跑）

```bash
uname -a; sw_vers 2>/dev/null; nvidia-smi 2>/dev/null | head -12
python3 -V; which python3; uv --version 2>/dev/null
sysctl -n hw.memsize 2>/dev/null || free -g
df -h . | tail -1
python3 -c "import torch,sys;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),'mps',getattr(torch.backends,'mps',None) and torch.backends.mps.is_available())" 2>&1 | tail -2
```

把输出贴进 `WORKLOG.md` 的「环境」一节。**OS / GPU / 显存 / 内存 / 磁盘余量**这五项决定了后续所有参数（tile 大小、batch、能不能上 3D）。

### 0.5 与人类协作的约定

- **每个里程碑结束必须跑 gate 验收（§4.12）并把数字写进 WORKLOG**，没数字不算完成。
- **不要为了"功能全"推迟能跑的最小闭环**。顺序是 §4 给的，别重排。
- 遇到 §9「待拍板」里的问题且默认答案不适用 → 停下来问人类，不要自己拍。
- 改动了任何 §6 的接口契约（数据布局、config 字段、CLI 参数）→ 必须在文档里同步更新，否则人类在 Mac 和实验室之间来回切会踩坑。
- 别在对话里贴大段代码给人类看；写进文件，只报路径 + 验收数字。

### 0.6 一句话开场提示（人类可直接复制给我用）

> 读 `/path/to/这份文档.md`，从 §0.3 开始执行。先做环境探测和 M0 基线，把数字报我，别写自己的代码。

---

## 1. 目标与边界

### 1.1 目标

一个**桌面应用**，输入重建好的 tomogram（MRC/ST/TIFF），输出可发表的定量结果，核心链路：

```
打开 tomogram → 三视图浏览 → 交互标注几片（含 SAM 加速）
      → 训练 2D/2.5D 分割模型 → 全卷分块推理 → 评估 → 后处理修整
      → 导出 label / 表面 / 骨架 / 定量表 → 存成 recipe 批量跑下一批
```

### 1.2 v1.0 成功标准（可判定的）

| # | 标准 | 阈值 |
|---|---|---|
| 1 | 4k×4k×600 tomogram 打开到可交互 | < 5 s，切层 ≥ 20 fps |
| 2 | 单次笔刷提交到画面更新 | < 30 ms 感知延迟，无掉帧 |
| 3 | SAM 正负点单次分割响应（同切片，embedding 已缓存） | < 1.5 s |
| 4 | 从零标出 5 片可用膜标注 | ≤ 45 min（人机合计） |
| 5 | 2.5D U-Net 训练（5–10 片 ROI，100 epoch，Mac MPS） | ≤ 40 min |
| 6 | **独立 tomogram** 上的膜分割 Dice | **≥ 0.70** |
| 7 | 全卷推理（4k×4k×600，tile 512²、overlap 25%） | ≤ 10 min |
| 8 | 评估报告 | per-class Dice/IoU/P/R + 假阳性密度 FP/µm³ |
| 9 | 模型可复现 | `model_card.json` 含归一化参数/ROI 集/数据 hash/指标 |
| 10 | 批处理 | 一条命令跑 N 个 tomogram，失败可续跑 |

第 6 条是**真假分界线**。达不到就该回头看标注质量与增强策略，而不是换网络。

### 1.3 不做清单（写死，别扩大）

| 不做 | 理由 |
|---|---|
| 通用 2D–5D 多模态平台（CT/MRI/荧光/材料/岩石） | Amira 30 年 + Open Inventor 内核的积累；碰不过也不需要 |
| 网格划分 / 求解器导出 / DVC / 孔隙网络 | 与课题无关 |
| 自己训基础模型 / 自己造 SAM | 用 membrain-seg 与 micro-sam 的现成权重，只训任务头/微调 |
| 第一版就做 DAG 可视化编程（Amira 的 Project View） | 线性 recipe + 参数表覆盖 90% 真实用法 |
| 粒子拾取（subtomogram averaging 那一套） | TomoTwin / crYOLO 已成熟，不重复造；但**要能导出坐标给它们** |
| 完整 3D U-Net 训练为 v1 必选 | 算力不确定；2.5D 已达验收线则 3D 延后 |

---

## 2. 调研总结：Amira 到底做了什么

### 2.1 材料覆盖度：那 7 页 PPT 只讲了 20%

现场 PPT（7 页，逐页笔记见 [[会议笔记_AI辅助CryoET处理流水线_Thermo_2026-10-30]]）全部聚焦"AI 分割"这一段：去噪、三步流程、SAM 标注、2.5D、TensorBoard、模型管理。

Amira 真正的代码量大头——**经典交互分割、可视化、几何、定量、批处理**——PPT 一个字没提。而这部分才是"能不能替代它"的答案。下文 §2.5 把这 80% 补全。

| PPT 页 | 原文要点 | 对应产品能力 | 引入版本 |
|---|---|---|---|
| Deep Learning Denoising | Noise2Void，无需 GT/配对图 | `DL Training - Noise to Void 2D`（2023.2 起 N2V2）→ `Deep Learning Prediction` | 2023.1 / 2023.2 |
| Fundamental steps | 标 5–10 片（1–2 h）→ 训练（几小时）→ 推理（<1 h） | Seg+ 的 标注→训练→推理 闭环 | 2021.2 起 |
| Improving the AI workflow | AI assisted selection 加速 GT；2.5D 提质量省时；训练提速 99% | SAM 标注 + 2.5D + 动态增强 | 2024.2 / 2025.1 |
| Seg+ Workroom improvements | 基于 SAM；Add/Remove/Move markers | AI-Assisted Selection | 2024.2+ |
| AI Assisted Segmentation | 训练中可视化；Avizo 定 ROI，TensorBoard 看中间预测 | TensorBoard 集成 + ROI Set | 2024.2 |
| AI model manager | explore/introspect/delete/duplicate/import/export | **AI Model Manager**（2025.1 加 Model Comparison） | 2024.2 / 2025.1 |
| DL segmentation 2.5D | 2.5D = 3D 上下文不增标注成本；Input Dimension 2.5D + Thickness=3；Shallow/VGG16/VGG19/ResNet/Generic | `DL Training - Segmentation 2.5D` | 2025.1 |

### 2.2 产品结构与授权（决定"哪些功能要额外买"）

Amira 与 Avizo 是**同一套代码的两个品牌**（Amira=生命科学/电镜，Avizo=材料/工业/岩石），内核基于 **Open Inventor**（Thermo 自家商业 3D SDK），图像处理同门库是 **ImageDev**。

| 层级 | 名称 | 与本项目相关的内容 |
|---|---|---|
| 标准包 | Amira 3D | 基础 I/O、可视化、经典分割（Seg+ 大部分）、动画 |
| 高级包 | **Amira 3D Pro** | 高级分割/定量、EM Toolbox、ToGo Publisher、**全部深度学习** |
| 高级包 | 3D Cell Biology | 3D Pro + XPlore5D + XBioFormats + XFiber |
| 高级包 | EM Systems | 3D Pro + FIBStack Wizard、EMWorkflows、Thermo EM Readers、Cylinder、Trace Correlation Lines |
| 扩展 | XBioFormats | 140+ 格式（BioFormats 7.2） |
| 扩展 | Xplore5D | 超内存多通道/时间序列、`.sms` 格式 |
| 扩展 | **XFiber** | filament 追踪与统计（actin/microtubule 定量核心） |
| 扩展 | XWind / XDVC / XPNM / XNeuro | 网格、材料、岩石、DTI（无关） |
| 授权 | 年度订阅，席位制 | 学术/政府；价格未公开，需询价 |

**关键限制（= 我们的机会，见 §7）**：
- **深度学习全部功能需 3D Pro 及以上**
- **DL 训练 Windows only**，需 NVIDIA CUDA Compute Capability ≥ 5.2、CPU 支持 AVX2
- 经典分割与推理全平台（Win10/11、Ubuntu 20.04）

### 2.3 版本演进线（判断"哪些是新东西"）

| 版本 | 引入 |
|---|---|
| 2021.2 | **Segmentation+（Seg+）workroom** 首版，取代 Classic Segmentation（2023.2 正式弃用） |
| 2023.1 | 2D/3D Lasso、Material Selection、Top Hat、Texture Classification、**Hierarchical Watershed Segmentation**、Remove Islands、Colocalization、**Image Recipe Designer**、**Noise2Void 训练模块**、Python Command Module（Xtra） |
| 2023.2 | **N2V2**、StarDist 2D/3D、Xtra Installer、crosshair 导航、鼠标处缩放 |
| 2024.1 | **Magic wand**、Pick tool、Merge materials、**Smooth label**、**probability map 输出**、AI-Assisted 支持多类、Patch Extractor 多类稀疏标注 |
| 2024.2 | **ROI Sets 取代 Patch Sets**、AI-Assisted 换深模型（VGG16/VGG19/ResNet18）、Brush 局部填洞+方形笔刷、Slice Correction、Stack Normalization、Shear、3D 正交/透视切换、Python 3.11 内置 |
| 2025.1 | **2.5D 训练**（Thickness 参数）、动态数据增强（训练最快提 85%）、**Model Comparison**、预训练库（CellPose/CellPose-SAM）、3D 光照改进 |

> 判断：**2.5D 是 2025.1 才有的**，不是十年老功能；而 U-Net 分割本身 2019 年就在（Xtra "Getting Started with Deep Learning Training"）。这说明厂商的增量主要在"标注效率"与"模型治理"，不在网络结构——**印证我们的方向：抄壳，不抄算法**。

### 2.4 架构心智模型 + 自研映射

```
Project View（对象树）
  ├── Data objects：HxUniformScalarField3 / HxLabelField（label + materials bundle）
  │                  HxSpatialGraph / HxSurface / HxPointCloud / HxSpreadsheet / HxTetraGrid
  └── Modules（input ports → 参数 → output ports）连成 DAG（惰性重算）
        ↓
     Viewer（OrthoSlice / OrthoSliceLDM / Volren / SurfaceView / SpatialGraphView）
```

要点与映射：

| Amira 概念 | 它怎么做的 | 我们映射成 |
|---|---|---|
| 类型化数据对象 | 标量场 / label+材质表 / 骨架图 / 网格 / 点云 / 表；类型决定能接什么模块 | `xarray`/`dask` + typed wrapper（`Volume` / `LabelVolume` / `SpatialGraph`） |
| 模块 | 纯函数 + 参数端口；改上游自动重算 | 注册表 `@register(name)` → `(func, param_schema)` |
| Workroom | 换面板不换引擎；Thermo 付费服务里就有 "Workroom development" | Qt dock 布局预设 |
| **LDA（Large Data Access）** | out-of-core 磁盘分块读（Open Inventor VolumeViz LDM），`OrthoSliceLDM` 边读边显示 | **OME-Zarr chunk + LRU cache** |
| `.sms`（Xplore5D） | 超内存多通道/时间序列流式 | Zarr 多分辨率 + dask |
| 脚本三层 | Tcl（内建）→ Python Command Module（Xtra）→ XPand C++ SDK | **Python 一等公民 + 插件注册**（这正是能反超的点） |

### 2.5 功能全清单（四列：功能 / 原模块名 / 授权·OS / 版本）

> ★ = cryo-ET 分割必须；○ = 强烈建议；· = 后期/可选。原模块名照抄原文，便于日后对照官方文档与竞品。

#### A. 数据 I/O 与对象 ★
| 功能 | 原模块名 / 说法 | 授权·OS | 版本 |
|---|---|---|---|
| 2D–5D 标量/矢量/张量场 | scalar/vector/tensor field | 标准包·全平台 | 早期 |
| 140+ 格式 | XBioFormats（BioFormats 7.2） | 扩展·全平台 | 2024.2 更新 |
| 自有 AmiraMesh `.am` | AmiraMesh reader/writer | 标准包·全平台 | 早期 |
| out-of-core 大数据 | **LDA**（Very Large Data Option） | 标准包·全平台 | 早期（5.x） |
| 超内存多通道/时序 | Xplore5D / `.sms` | 扩展·全平台 | 2020s |
| FIB-SEM 堆栈组装 | FIBStack Wizard | EM Systems·全平台 | — |
| CLEM 配准 | Multi-Planar Workroom（自动配准、多 metric） | 标准包·全平台 | — |
| 单位系统 | working/display unit + 精度警告 | 高级包·全平台 | 2023.1 简化 |

#### B. 可视化 ★
| 功能 | 原模块名 | 授权·OS | 版本 |
|---|---|---|---|
| 正交切片（大数据） | `OrthoSlice` / **`OrthoSliceLDM`** | 标准包·全平台 | 早期 |
| 体渲染 | Volume Rendering（Volren，含 2D transfer function） | 标准包·全平台 | 早期 |
| 等值面 / 网格视图 | Isosurface、Surface View、Tetra Grid View | 标准包·全平台 | 2024.1 性能优化 |
| 空间图视图 | Spatial Graph View | 标准包·全平台 | — |
| 多视窗 + 十字准星同步 | 1/2/4 viewer、crosshair navigation | 标准包·全平台 | 2023.2 |
| 鼠标处缩放 | zoom under cursor | 标准包·全平台 | 2023.2 / 2024.1 修 4K |
| 正交 / 透视切换 | 3D viewer mode | 标准包·全平台 | 2024.2 |
| 悬停取值 | **Quick Probe**（灰阶/label/material 名） | 标准包·全平台 | 2024.1 |
| 动画/影片 | Animation Director（H.264/AV1/VP9） | 标准包·全平台 | 2023.2 |
| 免授权分享播放器 | **ToGo Publisher** / ToGo Viewer | 高级包·全平台 | — |

#### C. 预处理 ★
| 功能 | 原模块名 | 授权·OS | 版本 |
|---|---|---|---|
| 常规滤波 | Gaussian / median / **non-local means** / anisotropic diffusion / FFT filter | 标准包·全平台 | 早期 |
| 形态学 | Top Hat、Opening/Closing by reconstruction | 高级包·全平台 | 2023.1 |
| **膜/结构增强滤波** | dedicated membrane & structure enhancement filters | 标准包·全平台 | 早期 |
| 去卷积 | Deconvolution | 标准包·全平台 | 早期 |
| 无监督去噪 | **`DL Training - Noise to Void 2D`**（N2V2）→ `Deep Learning Prediction` | 3D Pro·**Windows** | 2023.1 / 2023.2 |
| 有监督去噪 | Noise2Clean（少量配对） | 3D Pro·**Windows** | — |
| 预训练去噪 | pretrained denoise models（BSE-SEM 等） | 3D Pro·Windows | 2025.1 |
| 逐片强度归一 | **Stack Normalization**（range / mean-std） | 高级包·Windows | 2024.2 |
| 坏片检测与替换 | **Slice Correction**（intensity mean / NCC / SSIM） | EM Systems·全平台（检测参数 Win） | 2024.2 |
| 剪切校正 | **Shear**（FIB 几何） | 标准包·Windows | 2024.2 |
| 重采样/裁剪/插值 | Resample、Crop Editor、Interpolate | 标准包·全平台 | 早期 |

#### D. 经典交互分割 ★（Amira 真正的护城河）
| 功能 | 原模块名 | 授权·OS | 版本 |
|---|---|---|---|
| 阈值 | **Threshold**（可"仅作用于当前 material"） | 标准包·全平台 | 早期/2023.2 |
| 形态学选点 | **Top Hat**（亮/暗峰 + 阈值；可仅当前材质） | 高级包·全平台 | 2023.1/2023.2 |
| 区域生长 | **Magic wand**（seed + 灰阶范围，2D/3D；masking 直方图标 seed） | 标准包·全平台 | 2024.1/2023.2 |
| 套索 | **Lasso**：2D 多边形 / 2D **BSpline** / 3D freehand；**masking 灰阶限制** | 标准包·全平台 | 2023.1/2024.1/2024.2 |
| 笔刷/橡皮 | **Brush / Eraser**：圆或方、**右键局部填洞**、任意大笔刷不掉帧 | 标准包·全平台 | 2024.2 |
| 填充 | Fill hole from brush circle | 标准包·全平台 | 2024.2 |
| 边界平滑 | **Smooth label**（改进高斯平滑材质边界） | 标准包·全平台 | 2024.1 |
| 小连通域清理 | **Remove Island**（并入邻接主材质，按界面面积） | 无限制·全平台 | 2023.1 |
| 材质/连通块选择 | Material Selection / **Pick tool** | 标准包·全平台 | 2023.1/2024.1 |
| 材质管理 | Merge materials、材质锁、名字/颜色 | 标准包·全平台 | 2024.1 |
| 撤销/掩膜 | Undo/Redo、masking | 标准包·全平台 | — |

#### E. 经典自动分割与后处理 ○
| 功能 | 原模块名 | 授权·OS | 版本 |
|---|---|---|---|
| 层级分水岭 | **Hierarchical Watershed Segmentation**（先算汇水盆地树，再交互调融合阈值） | 高级包·全平台 | 2023.1 |
| 纹理监督分类 | **Texture Classification**（从当前 label 训，含 uncertainty threshold） | 高级包·全平台 | 2023.1 |
| 共定位 | Colocalization | 无限制·全平台 | 2023.1 |
| 隔片插值 | Interpolate（每 N 片标一片→插值成体） | 标准包·全平台 | 早期 |
| 自动膜/颗粒/细胞检测 | membrane detection、cell detection、particle analysis（recipe） | 高级包·全平台 | — |

#### F. 深度学习分割 ★（PPT 讲的就是这块）
| 功能 | 原模块名 | 授权·OS | 版本 |
|---|---|---|---|
| 训练 2D | **`DL Training - Segmentation 2D`** | 3D Pro·**Windows** | 2019(Xtra)/2022.1 |
| 训练 2.5D | **`DL Training - Segmentation 2.5D`**（Input Dimension=2.5D，**Thickness=3**） | 3D Pro·Windows | **2025.1** |
| 训练 3D | `DL Training - Segmentation 3D` | 3D Pro·Windows | — |
| 推理 | **`Deep Learning Prediction`**（输出 label image 或 **per-class probability map**） | 3D Pro·Windows | 2019/2024.1 |
| 训练数据抽取 | `Patch Extractor` / `AI Patch Extractor` / `ROI Extractor` | 3D Pro·Windows | 2024.1/2024.2 |
| backbone | **Shallow**（轻量多分辨率）/ **VGG16** / **VGG19** / **ResNet18** / Generic(U-Net) | 3D Pro·Windows | 2024.2 |
| 多类 | Nb Of Classes ≥ 2，一次推理全部材料 | 3D Pro·Windows | 2024.1 |
| 训练监控 | **TensorBoard**（ROI 上的中间预测，Epoch 2 vs 15） | 3D Pro·Windows | 2024.2 |
| 评估 | Dice / Jaccard / precision / recall + 并排对比 + **Model Comparison** | 3D Pro·Windows | 2024.2 / 2025.1 |
| 模型库 | **AI Model Manager**：explore/introspect/duplicate/import/export/delete；参数随模型存；`VGG16Model_20250602_145416` 命名 | 3D Pro·Windows | 2024.2 |
| 交互式快标 | **AI-Assisted Segmentation**（少量标注即训即用，可导出为正式模型） | 3D Pro·Windows | 2024.2 换深模型 |
| **SAM 快标** | **AI-Assisted Selection**（Add/Remove/**Move Markers**，正负 seed） | 3D Pro·Windows | 2024.2+ |
| instance 分割 | `DL Training Stardist 2D/3D` | 3D Pro·Windows | 2023.2 |
| 预训练模型 | CellPose、**CellPose-SAM（2D/3D）**、EM/LM/CT 分割模型 | 3D Pro·Windows | 2025.1 |
| 物体分类 | AI object classification（形态/强度/纹理） | 3D Pro·Windows | — |

#### G. 几何与骨架 ○
| 功能 | 原模块名 | 授权·OS | 版本 |
|---|---|---|---|
| 等值面生成 | Generate Surface | 标准包·全平台 | 早期 |
| 四面体网格 | **Generate Tetra Mesh**（Direct / Polygonal 两策略、特征保护、edge size） | XWind·全平台 | 2023.1 重构 |
| **丝状结构追踪** | **FilamentTracer / XFiber / `Trace Filament`**（归一化交叉相关模板匹配，**不依赖分割**；Filament Editor 增删改） | XFiber·全平台 | 2023.2（支持 2D） |
| 骨架统计 | **Spatial Graph Statistics**（长度/半径/取向/弯曲度/分支） | 标准包·全平台 | — |
| 三相界面 | Triple Phase Boundaries | 高级包·全平台 | 2023.2 |
| 分子摆位 | **Molecule Cloud View**（PDB + 坐标 + 取向 → vdW 表面） | EM Systems·全平台 | 2023.2 |

#### H. 定量 ○
| 功能 | 原说法 | 授权·OS | 版本 |
|---|---|---|---|
| 200+ 内置测量 | count/volume/area/perimeter/aspect ratio/orientation/intensity stats | 高级包·全平台 | — |
| 自定义测量 | user-defined measures | 高级包·全平台 | — |
| 筛选与统计 | feature filtering、分布图、Spreadsheet 导出 | 高级包·全平台 | — |
| 空间关系 | 距离、聚类密度、膜厚度/形貌 | 高级包·全平台 | — |

#### I. 自动化与可复现 ★（被严重低估）
| 功能 | 原模块名 | 授权·OS | 版本 |
|---|---|---|---|
| Recipe 设计器 | **Image Recipe Designer** workroom（暴露参数、写文档、设输出后缀、Module Browser 一键调用） | 高级包·全平台 | 2023.1 |
| 参数扫描 | `Iterate Recipe`（Xtra） | — | 2023.1 |
| 脚本：Tcl | 内建 Tcl 解释器（可录制；`createDocFile` 等） | 标准包·全平台 | 早期 |
| 脚本：Python | **Python Command Module**（Xtra，软件内执行 Python） | — | 2023.1 |
| C++ 扩展 | **XPand SDK**（VS2019 v142 / gcc 9） | 高级包·全平台 | — |
| 自定义 workroom | Workroom development（厂商付费服务项） | 服务 | — |

### 2.6 cryo-ET 官方工作流（六步 → 拆成可执行）

```
[1] Visualize   OrthoSliceLDM 三视图 + Volren + crosshair + Quick Probe
      ↓
[2] Enhance     Gaussian / non-local means → 膜增强滤波
                或 N2V(2D) / Noise2Clean 去噪（切片训 → 全卷推）
                （FIB 数据另加 Stack Normalization / Slice Correction / Shear）
      ↓
[3] Segment     A) 经典：Threshold → Top Hat → Magic wand / Lasso / Brush 精修
                          → Remove Island → Smooth label
                B) AI：SAM 正负点快标 3–5 片 ROI → 2.5D U-Net → 全卷推理 → prob map 阈值
                C) 混合（推荐）：AI 粗分割 → prob map → 阈值 + watershed 分离粘连 → 人工补
      ↓
[4] Characterize 膜：Generate Surface → 厚度/曲率/间距
                 丝：Trace Filament（模板匹配）→ Filament Editor → Spatial Graph
      ↓
[5] Quantify    Spatial Graph Statistics / 200+ measure / Spreadsheet → CSV/图
      ↓
[6] Standardize Image Recipe（固定参数）→ 批量跑同批 tomogram → 结果可比
```

**从它的行为反推出的三条工程要点**：
1. **去噪与分割是两个独立模型**，先增强再分割，比"直接分割原始 tomogram"稳。
2. 推理输出**概率图**再阈值，而非直接出 label —— 这样能换阈值、能接 watershed 分离粘连、能出不确定性。
3. 标注**按 ROI（小块体）** 而非整片 —— cryo-ET 整片几乎全是冰与空白，ROI 才划算。这就是 `ROI Sets` 取代 `Patch Sets` 的动机。

### 2.7 竞品与开源生态对照（2026 现状）

| 需求 | 商业实现 | 开源对应物 | 成熟度 | 我们怎么办 |
|---|---|---|---|---|
| 交互标注+训练闭环 | Seg+ AI-Assisted | **Ais**（napari，GPLv3；模型交互/竞争抑制假阳性） | 高 | 借 UX，不重写 |
| 膜分割预训练 | DL seg 自训 | **membrain-seg**（nnU-Net 风格 U-Net + 预训练权重；像素尺寸匹配、Fourier amplitude matching、Warp 去卷积、缺楔增强实验模型） | 高（事实标准） | **v0.1 直接调它的权重做基线** |
| SAM 交互标注 | AI-Assisted Selection | **micro-sam**（EM/LM 微调权重，napari 插件） | 高 | 直接复用其权重 |
| 粒子拾取 | DL pred | TomoTwin、DeepETPicker、crYOLO、MiLoPYP | 高 | 不在 v1；只导出坐标 |
| 数据格式/协作 | `.am` 私有 | **copick**（MIT，OME-Zarr + GLB，CZ cryoET Data Portal 原生） | 中（快速升温） | **v1 用自有 Zarr，M8 加 copick 适配** |
| 渲染宿主 | 自研 Open Inventor | **napari**（可作 QWidget）、ChimeraX、Dragonfly、MIB | 高 | napari 起步 |
| 骨架/丝分析 | XFiber/Spatial Graph | skan、SNT、surface-morphometrics | 中 | M7 再接 |
| 批处理 | Image Recipe + Tcl | Snakemake/Nextflow | 高 | 自建轻量 job 队列 |

> **判断**：算法与格式都已开源，缺的是那一层**把标注、训练、评估、批处理缝进一个界面、且对非程序员负责的壳**。我们做壳。

### 2.8 Amira 的短板 = 我们的差异化

| Amira 的问题 | 我们的做法 |
|---|---|
| **DL 训练 Windows only**（CUDA CC≥5.2、AVX2） | Mac(MPS)/Linux(CUDA) 一等公民 |
| 授权贵、席位制、学生机装不上 | 开源/组内免费；无授权服务器 |
| 闭源，加模块要写 XPand C++ | Python 插件注册表，五行加一个算子 |
| 无缺楔/低 SNR 专用增强 | **内置 MW augmentation + Fourier amplitude matching + 去卷积预处理** |
| SAM 未针对 cryo-ET 微调 | 用 micro-sam 的 EM 权重 + 2.5D 三通道 prompt |
| 单数据集工程，无"多 tomogram 项目" | 项目 = tomogram 集合 + 统一 label schema + 统一模型库 |
| recipe 批处理要手搓，不能真并行 | job 队列 + CLI + ssh 远端，天生批处理 |
| 无协作标注 | Zarr 增量写 + 锁；可选只读 Web 分享 |
| 下游对接手工 | 原生导出 MRC/STL/GLB/CSV；M8 接 copick（ChimeraX/napari 直读） |

---

## 3. 技术方案

### 3.1 总体架构

```mermaid
flowchart TB
  subgraph UI["桌面壳 PySide6"]
    A1[项目 / 数据集树]
    A2[2D 切片视图<br/>三正交 + 十字准星]
    A3[3D 视图<br/>等值面 / 体渲染]
    A4[工具条<br/>Brush/Lasso/Wand/Threshold]
    A5[SAM 面板<br/>正负 marker]
    A6[训练面板<br/>2D/2.5D, backbone, epochs]
    A7[模型库<br/>model_card + 指标]
    A8[评估 / 对比视图]
  end
  subgraph CORE["算法层 Python"]
    B1[预处理<br/>normalize/filter/deconv]
    B2[经典分割<br/>region grow/watershed/morph]
    B3[DL 训练<br/>torch, MPS/CUDA]
    B4[分块推理<br/>tile + weighted merge]
    B5[后处理<br/>remove islands/smooth]
    B6[几何/骨架<br/>skimage/skan/trimesh]
    B7[定量<br/>regionprops/spatial stats]
  end
  subgraph DATA["数据层"]
    C1[(OME-Zarr<br/>多分辨率金字塔)]
    C2[(标注 Zarr<br/>uint8 + 稀疏块)]
    C3[(模型库<br/>weights + card.json)]
    C4[MRC/TIFF/STL/GLB/CSV]
    C5[copick 适配器 M8]
  end
  UI --> CORE --> DATA
  B3 -. 权重 .-> C3
  B4 -. 读 .-> C1
```

### 3.2 技术选型（含备选对比）

| 层 | 选定 | 理由 | 备选与不选的理由 |
|---|---|---|---|
| 语言 | Python 3.11+ | 生态全（torch/skimage/napari/zarr），人类环境已有 | C++/Rust：性能不必，开发成本致命 |
| 包管理 | **uv** | 人类机器已有 `~/.local/bin/uv`；快、可锁 | conda：慢、跨平台坑多（但 Ais 用 conda，若需 GPU 环境可退） |
| 数据 | **OME-Zarr**（`zarr` v3 / `tensorstore` 读） | 分块+金字塔+增量写；生态标准 | HDF5：并发写差；MRC：不能多分辨率 |
| 数组计算 | `numpy` + `dask`（可选）+ `xarray` | 懒加载 | 直接 `numpy.memmap`：无金字塔 |
| 图像算子 | `scikit-image` + `scipy.ndimage` | 覆盖形态学/分水岭/区域生长 | OpenCV：3D 弱 |
| 渲染 | **napari**（嵌入 Qt） | 大体积多分辨率渲染、3D、图层、插件生态 | VTK 直写：6 人月；pyqtgraph：3D 弱；Web/vtk.js：大体积难 |
| 壳 | **PySide6**（Qt6） | napari 原生 Qt；可打包 `.app`/`.exe` | Tkinter：无；Electron：双栈 |
| DL | **PyTorch** + `monai`（可选，取其 loss/指标） | MPS/CUDA 双后端；monai 的 Dice loss 与 sliding window 省事 | TensorFlow（Ais 用）：MPS 支持差，弃 |
| 训练监控 | 自绘曲线 + 定期存"预测 vs GT"拼图 | 不引入 TensorBoard 依赖；这恰好是 Amira 的做法（ROI 中间预测） | TensorBoard：多一个 web 服务，可选加 |
| 打包 | `pyinstaller` / `briefcase` | 单文件分发 | Docker：给非程序员不友好（但可做服务器版） |

**路线取舍表**（若人类以后想换产品化路径）：

| 路线 | 优势 | 代价 | 适用 |
|---|---|---|---|
| A. napari 纯插件 | 1–2 周出原型，白嫖生态 | 受 napari 生命周期/GIL 约束，性能天花板低 | 自用/验证 |
| **B. Qt 壳 + napari 渲染**（选定） | 产品感强、可控、可打包 | 中等工程量 | 组内 + 合作者 |
| C. 全自研 C++/Qt/VTK | 性能最好 | 6–12 人月起，要养人 | 有商用计划 |
| D. Web（TS + vtk.js + GPU 后端） | 协作/部署方便 | 大体积渲染难、离线差、GPU 成本 | 多人共享标注 |

### 3.3 数据层设计（**契约，改前必须通知人类**）

#### 3.3.1 目录布局

```
<project>/
  raw/                              # 原始文件，只读，永不修改
    tomo_001.mrc
  data/
    tomo_001.zarr/
      volumes/tomo/                 # 多分辨率金字塔，键 = "0","1","2","3"
        .zattrs                     # OME-NGFF multiscales: axes=["z","y","x"], voxel_size=[Å...]
      labels/membrane/              # uint8, 与 level 0 同 shape
      labels/capsid/
      meta.json                     # 见下
  models/
    <model_id>/                     # 目录即库
      weights.ckpt
      model_card.json
  runs/
    <run_id>/                       # 训练产物
      config.yaml
      log.csv                       # epoch, train_loss, val_loss, val_dice ...
      previews/epoch_0010.png       # 预测 vs GT 拼图
      best.ckpt
  worklog.md                        # 交接必填（见 §0.5）
```

#### 3.3.2 `meta.json`（每个数据集一份）

```json
{
  "schema": "tomoseg/dataset/1",
  "source_file": "raw/tomo_001.mrc",
  "source_sha256": "…",
  "dtype_source": "float32",
  "shape_zyx": [600, 4096, 4096],
  "voxel_size_angstrom": [13.6, 3.4, 3.4],
  "is_isotropic": false,
  "resample": {"applied": true, "target_zyx_angstrom": [6.8, 6.8, 6.8]},
  "materials": {"0": "unlabeled", "1": "membrane", "2": "capsid", "3": "tail_fiber"},
  "provenance": {"tool": "tomoseg", "version": "0.1.0", "created": "2026-11-03T12:00:00+08:00"}
}
```

**规则**：
- `labels/*` 只用 **uint8**（0 = 未标注/背景，1–255 = 材质）。材质名/颜色在 `meta.json` 的 `materials`，**不要塞进体数据**。
- **只在等向重采样后**（或明确记录各向异性）做 2.5D；`is_isotropic=false` 且 `resample.applied=false` 时训练器必须报警并拒绝按 Thickness 解释物理厚度。
- Zarr 天然只写被改的 chunk；**undo 用 chunk 快照**（bbox + 原始数据），栈深 50。

#### 3.3.3 label 读写最小 API

```python
class LabelStore:
    def read_slice(self, name: str, axis: int, index: int) -> np.ndarray[uint8]
    def write_box(self, name: str, zyx0, zyx1, values: np.ndarray) -> None  # 只落改动的 chunk
    def undo(self) -> None
    def redo(self) -> None
    def material_stats(self, name: str) -> dict[int, int]   # 体素数/材质
```

### 3.4 算法层设计（参数级，照这些数走，别自己发明）

#### 3.4.1 2.5D 训练（核心 trick，实现极简）

```python
# 输入：相邻 3 层当 3 通道；只监督中间层
x = vol[z-1 : z+2]              # (3, H, W), thickness=3
y = label[z]                    # (H, W)
logits = UNet2D(in_channels=3, classes=K)(x)
loss = CE(logits, y) + DiceLoss(logits, y)      # 类别不平衡时 Dice 权重 0.5→1.0
```

- **Thickness=3 默认**；5–7 上下文更多但显存/过拟合上升；=1 退化为纯 2D。
- **cryo-ET 特有**：z 常比 xy 粗（如 13.6 Å vs 3.4 Å），喂之前**必须沿 z 重采样到等向**，否则"3 层"覆盖的物理厚度各处不同。
- **两个必加增强（Amira 没做，是差异化）**：
  - `missing_wedge_aug`：傅里叶空间按缺楔扇区衰减（角度 ±30–40°，依采集）
  - `fourier_amplitude_matching`：把新 tomogram 的径向功率谱对齐训练集（membrain-seg 验证有效）
- 其余增强：flip（z/y/x）、rot90、强度缩放、gamma(0.8–1.25)、高斯噪声、弹性变形（2D，p=0.1）。

#### 3.4.2 分块推理

```python
tile_2d, overlap = 512, 0.25
for each tile: prob = softmax(model(patch))        # (K, 512, 512)
merge: sum(prob * hann2d) / sum(hann2d)            # 无缝拼接
写盘：prob maps → zarr（每类一层，uint8 0–255 或 float16）
最终：label = argmax(prob) ；再阈值 + watershed + remove_islands
```

- **概率图必须落盘**——否则不能换阈值、不能接 watershed、不能给不确定性。
- 3D tile 用 128³（若启用 3D 模型）。
- **不要整卷一次前向**：4k×4k×600 float32 ≈ 38 GB。

#### 3.4.3 标注预算（决定成功的其实是这一步）

- 目标：**5–10 片 / 45–90 min**。
- ROI 必须同时覆盖：**高信心区 + 边界难区 + 空背景（负样本）**。cryo-ET 背景占绝大多数，不采负样本 → 满屏假阳性。
- patch 采样比例：**含目标 : 纯背景 ≈ 1 : 1~2**。
- 类别不平衡：小目标（尾丝）用小 tile（128–256）或加权采样。

#### 3.4.4 评估防作弊

- **验证集按 tomogram（或样品批次）划分**，绝不同 tomogram 内随机切——相邻切片高度相关，随机划分会让 Dice 虚高 0.1–0.2。
- 小目标用 **per-object Dice / AP**，别只看体素 Dice；同时报**假阳性密度 FP/µm³**。
- 报告必须含：per-class Dice / IoU / precision / recall + 混淆矩阵 + 最差 3 个案例切片图。

### 3.5 训练 / 推理 config schema（契约）

```yaml
# configs/membrane_2_5d.yaml
name: membrane_2_5d
seed: 0

data:
  dataset_root: /data/proj_kp24
  tomograms:
    train: [tomo_001, tomo_002]
    val:   [tomo_003]          # 必须来自不同 tomogram！
  label: membrane
  roi_set: roi/membrane.roiset.json
  thickness: 3                 # 2.5D 通道数
  patch: 256
  neg_pos_ratio: 1.5

model:
  arch: unet2d                 # unet2d | unet3d
  backbone: resnet18           # shallow | plain | vgg16 | vgg19 | resnet18
  in_channels: 3
  classes: 2
  base_features: 32

train:
  epochs: 100
  batch: 8
  lr: 1.0e-3
  optimizer: adamw
  scheduler: cosine
  loss: {ce: 1.0, dice: 0.5}
  aug:
    flip: true
    rot90: true
    gamma: [0.8, 1.25]
    noise_sigma: [0.0, 0.05]
    missing_wedge: true
    fourier_amp_match: true
  device: auto                 # auto | mps | cuda | cpu
  amp: true

infer:
  tile: 512
  overlap: 0.25
  out: probmap                 # probmap | label
  threshold: 0.5
  post: [remove_islands, smooth_label]
```

### 3.6 CLI（契约）

```bash
tomoseg convert raw/tomo_001.mrc data/tomo_001.zarr --voxel-size 13.6,3.4,3.4 --levels 4 [--resample-z 6.8]
tomoseg ui                                            # 打开桌面应用（默认加载最近项目）
tomoseg train configs/membrane_2_5d.yaml              # 出 runs/<id>/
tomoseg infer --run runs/<id> --tomogram tomo_003     # 写 labels/<name>_pred 与 probmaps/
tomoseg eval  --pred <label> --gt <label> --per-object --report out.md
tomoseg batch jobs.yaml [--remote ssh://gpu-lab]      # 批量；失败可 --resume
tomoseg export --label membrane --format mrc,tiff,stl,csv --out exports/
```

统一退出码：0 成功，1 参数错，2 数据错，3 算力不足（如 OOM，给出可操作建议：降 tile / 降 batch / 换设备）。

### 3.7 模型卡（可复现的核心）

```json
{
  "schema": "tomoseg/modelcard/1",
  "model_id": "VGG16Model_20261103_145416",
  "arch": {"name": "unet2d", "backbone": "resnet18", "in_channels": 3, "classes": 2, "base_features": 32},
  "task": {"label": "membrane", "thickness": 3, "target": "2.5D"},
  "preprocess": {"normalize": "percentile", "p_low": 0.5, "p_high": 99.5, "resample_zyx_angstrom": [6.8, 6.8, 6.8], "version": "pre-1"},
  "train_data": {"tomograms": ["tomo_001","tomo_002"], "roi_set_sha256": "…", "n_voxels_labeled": 1234567},
  "metrics": {"val": {"dice": 0.74, "iou": 0.59, "precision": 0.78, "recall": 0.71}, "val_tomograms": ["tomo_003"]},
  "env": {"torch": "2.x", "device": "mps", "git_commit": "…"},
  "created": "2026-11-03T14:54:16+08:00"
}
```

**规则**：`preprocess` 与 `model_card` 必须一起走。缺归一化参数 = 模型半年后在新数据上必然漂移且无法解释（这是 Amira 模型管理真正的价值，不是"整理文件"）。

### 3.8 UI 层要点（照 Amira 的交互细节抄）

| 面板 | 必须有的东西 | 抄自 Amira |
|---|---|---|
| 三视图 | 正交 Z/Y/X 同步十字准星；滚轮切层；鼠标处缩放；窗宽窗位 | crosshair navigation、zoom under cursor |
| 工具条 | Brush（圆/方、可调大小、**右键填洞**）、Eraser、Lasso（多边形/BSpline）、Magic wand、Threshold、Fill | Brush/Eraser/Lasso/Magic wand |
| 掩膜 | 直方图限制可选灰阶范围（lasso/brush 都受约束） | masking |
| 材质 | 列表：名字/颜色/锁/可见；Merge materials；统计体素数 | Material list / Pick tool |
| 快捷动作 | Remove Island（滑动看效果）、Smooth label、Interpolate | 同名模块 |
| 悬停信息 | 坐标、灰阶、label、材质名 | Quick Probe |
| SAM | 正/负/移动 marker；"应用到整层/整卷"；embedding 缓存指示 | AI-Assisted Selection |
| 训练 | ROI 列表（可移动/缩放）、backbone 下拉、epochs、实时曲线 + 每 N epoch 的"预测 vs GT"拼图 | DL Training + TensorBoard |
| 模型库 | 列表按时间、指标排序；导入/导出 zip；卡片详情 | AI Model Manager |
| 评估 | 并排预测 vs GT、滑杆切换、指标表 | Model Comparison |

**快捷键**（避免和 napari 默认冲突，M2 定稿）：`B` 笔刷、`E` 橡皮、`L` lasso、`W` wand、`T` 阈值、`F` 填充、`Ctrl+Z/Y` 撤销重做、`Space+拖` 平移、`[` `]` 笔刷大小、`1/2/3` 切视图。

### 3.9 批处理与远端 GPU（GUI 与训练解耦）

```
GUI 里填参数 → 写 jobs.yaml → 
  本地：subprocess 跑 tomoseg infer（MPS）
  远端：ssh gpu-lab 'cd /proj && tomoseg infer ...'（CUDA），结果 rsync 回 Zarr
→ GUI 轮询 run 目录刷新评估
```

`jobs.yaml`：
```yaml
jobs:
  - {op: convert, input: raw/tomo_004.mrc, out: data/tomo_004.zarr, voxel_size: [13.6,3.4,3.4]}
  - {op: infer, run: runs/abc123, tomogram: tomo_004, threshold: 0.55}
  - {op: export, label: membrane_pred, format: [mrc, stl, csv]}
resume: true
```

---

## 4. 详细路线图

### 4.1 阶段总览

| 里程碑 | 周期 | 主题 | 产出 | Gate |
|---|---|---|---|---|
| **M0** | 3–5 天 | 环境 + **基线数字** | `check_env.py`、基线报告、WORKLOG | 用 membrain-seg 在公开数据上跑出 Dice |
| **M1** | 1 周 | 数据与查看器 | MRC→Zarr、多分辨率、三视图 | 38 GB tomogram < 5 s 可交互 |
| **M2** | 2 周 | 交互标注 | Brush/Lasso/Wand/Threshold/材质/Undo | 30–45 min 标出 5 片可用膜 |
| **M3** | 1 周 | SAM 快标 | 正负 marker + embedding 缓存 | 单点 < 1.5 s |
| **M4** | 2.5 周 | 训练 | 2D/2.5D U-Net + ROI 采样 + 增强 + 曲线 + 模型卡 | 独立 tomogram Dice ≥ 0.70 |
| **M5** | 1.5 周 | 推理与评估 | tile 推理 + prob map + 后处理 + 评估报告 | 全卷 < 10 min；报告齐全 |
| **M6** | 2 周 | 经典工具补全 | watershed/remove islands/smooth/interpolate/colocalization | 与 M4 输出混合修整可用 |
| **M7** | 2 周 | 结构与定量 | 表面、骨架、丝追踪、测量、CSV | 出 3 张可进论文的定量图 |
| **M8** | 1.5 周 | 批处理与交付 | job 队列、远端、copick、打包 | 组内非本人独立跑通 |

**v1.0 = M0–M5，约 3 人月**（其中 M0–M5 ≈ 8.5 周 ≈ 2 人月）。M6–M8 是"追平 Amira 的 cryo-ET 相关面"。

### 4.2 M0：环境与基线（3–5 天）

> 目标：**先用别人的模型得到一个真实数字**，再决定要不要自己写。这一步省不掉。

| ID | 任务 | 产出 | 验收 |
|---|---|---|---|
| T0.1 | 环境探测（§0.4）写进 WORKLOG | `WORKLOG.md` | OS/GPU/内存/磁盘五项齐全 |
| T0.2 | 建 uv 环境，装 `torch` `zarr` `napari` `scikit-image` `membrain-seg` `micro-sam` | `pyproject.toml` + lock | `import` 全通过；`torch.cuda.is_available()` 或 mps 可用 |
| T0.3 | 拉公开数据（**EMPIAR-11370 / 11830 / 10989**，Amira 官方 datasheet 用过的同一批，便于对照） | `raw/*.mrc` | 至少 2 张 tomogram 落盘 |
| T0.4 | **不写自己代码**：跑 membrain-seg 预训练权重直接推理 | `reports/baseline_membrain.md` | 有 Dice 数字 + 2 张对比图 + 耗时 |
| T0.5 | 记录"基线差在哪"（漏膜、粘连、背景假阳性），作为 M4 的设计输入 | 同上 | 至少 3 条具体观察 |

**M0 gate**：`reports/baseline_membrain.md` 里有一个 Dice 数字和一句判断——"直接从预训练起步够用 / 必须自己训"。

### 4.3 M1：数据与查看器（1 周）

| ID | 任务 | 产出 | 验收 |
|---|---|---|---|
| T1.1 | MRC/ST/TIFF 读取（含 header：dims、voxel size、mode、tilt 信息） | `tomoseg/io/mrc.py` | 单测：3 种 dtype × 3 个真实文件 round-trip |
| T1.2 | → OME-Zarr 多分辨率（`--levels 4`，box 降采样）；写 `meta.json` | `tomoseg/io/convert.py` | 4k×4k×600 < 5 min；体积 ≤ 原文件 1.2× |
| T1.3 | 可选 z 重采样到等向（spline/box），记录到 `meta.json.resample` | 同上 | 重采样后 `is_isotropic=true` 且体素尺寸一致 |
| T1.4 | napari 三视图 + 十字准星同步 + 滚轮切层 + 窗宽窗位 | `tomoseg/ui/viewer.py` | 切层 ≥ 20 fps（用 §1.2 大文件实测） |
| T1.5 | 3D 视图：等值面 + 体渲染预览（大文件用 level 2–3） | 同上 | 旋转 ≥ 15 fps |
| T1.6 | 悬停显示坐标/灰阶（Quick Probe） | 同上 | 数值与 MRC 原值一致 |

**M1 gate**：4k×4k×600 打开 < 5 s，切层 ≥ 20 fps，3D 可旋转。

### 4.4 M2：交互标注（2 周，最关键的一段）

| ID | 任务 | 产出 | 验收 |
|---|---|---|---|
| T2.1 | LabelStore（uint8、只写改动的 chunk、undo/redo 栈 50 深） | `tomoseg/io/zarr_store.py` | 单测：写 1 万次笔刷无内存增长；undo 全部回到初始 |
| T2.2 | 材质表 + 列表 UI（名字/颜色/锁/可见/体素统计） | `tomoseg/ui/panels/materials.py` | 增删改材质；重启后保持 |
| T2.3 | Brush/Eraser（圆/方、大小、右键填洞） | `tomoseg/ui/tools/brush.py` | 感知延迟 < 30 ms；笔刷到上限不掉帧 |
| T2.4 | 2D Lasso（多边形）+ BSpline 平滑 | `tomoseg/ui/tools/lasso.py` | 控制点可拖拽增删；Enter 确认 |
| T2.5 | Magic wand（seed + 灰阶范围，2D/3D） | `tomoseg/ui/tools/wand.py` | 3D 连通域正确（与 skimage label 对照） |
| T2.6 | Threshold + **masking（灰阶直方图限制）** | `tomoseg/ui/tools/threshold.py` | masking 生效于 brush/lasso/wand 三者 |
| T2.7 | Remove Island（滑动调阈值，实时预览）+ Smooth label + Merge materials | `tomoseg/core/ops.py` | 与 Amira 语义一致（小连通域并入邻接主材质） |
| T2.8 | ROI Set（框选小块体、可移动缩放、多类、存 json） | `tomoseg/ui/panels/roi.py` | 导出 json 可被 T4.3 读取 |
| T2.9 | 快捷键 + 引导（首次打开的三步提示） | — | 不看文档能标第一片 |

**M2 gate**：**45 min 内标出 5 片可用膜标注**（由人类实测，不是 agent 自评）。

### 4.5 M3：SAM 快标（1 周）

| ID | 任务 | 产出 | 验收 |
|---|---|---|---|
| T3.1 | micro-sam EM 权重加载；**每切片 embedding 缓存**（LRU，按 level 与 slice index 作 key） | `tomoseg/ui/tools/sam.py` | 首次编码 < 3 s，重复点 < 1.5 s |
| T3.2 | 正/负/移动 marker 交互；多点累积 prompt | 同上 | 贴膜场景给负点后不越界 |
| T3.3 | 灰度 → 3 通道归一化（百分位裁剪），可选 2.5D 三通道（相邻 3 层） | 同上 | 两种输入都有开关，实测哪个好 |
| T3.4 | "应用到整层 / 只此对象"；结果写 label 前先预览 | 同上 | 不误写；可撤销 |
| T3.5 | 失败案例记录（SAM 在低 SNR 上的失效模式） | `reports/sam_failures.md` | 至少 5 个案例 |

**M3 gate**：单点响应 < 1.5 s；标注速度比纯手刷至少快 2×（同一片计时对比）。

### 4.6 M4：训练（2.5 周，决定成败）

| ID | 任务 | 产出 | 验收 |
|---|---|---|---|
| T4.1 | UNet2D（`shallow` / `plain` / `resnet18` 三种 backbone）+ 类别数任意 | `tomoseg/ai/unet.py` | 参数数量与官方 backbone 量级一致；单测 forward shape |
| T4.2 | ROI/patch 采样（`neg_pos_ratio`、跨 z 采样、多 tomogram 混合） | `tomoseg/ai/dataset.py` | 采样统计：正负比符合配置 ±10% |
| T4.3 | 增强套件：flip/rot90/gamma/noise/弹性 + **missing_wedge** + **fourier_amp_match** | `tomoseg/ai/augment.py` | 每个增强有可视化单测（存图） |
| T4.4 | 训练循环（CE+Dice、AMP、`device=auto`、early stop、最优权重保存） | `tomoseg/ai/train.py` | Mac MPS 跑通 5 epoch；loss 下降 |
| T4.5 | 曲线 + 每 N epoch 存"预测 vs GT"拼图到 `runs/<id>/previews/` | 同上 | 能看出 epoch 2 vs 15 的形态差异 |
| T4.6 | 按 tomogram 划分 val；per-class Dice/IoU/P/R | `tomoseg/ai/evaluate.py` | 报告 markdown + 混淆矩阵 |
| T4.7 | **model_card.json 落盘**（§3.7） | `tomoseg/ai/modelcard.py` | 卡片含归一化参数与 commit |
| T4.8 | 消融：有/无 MW aug、有/无 FAM、thickness 1 vs 3 vs 5 | `reports/ablation.md` | 至少 3 组对比数字 |

**M4 gate**：**独立 tomogram 上膜 Dice ≥ 0.70**；Mac MPS 上 100 epoch ≤ 40 min。达不到 → 先回头查标注质量与负样本比例，别换网络。

### 4.7 M5：推理与评估（1.5 周）

| ID | 任务 | 产出 | 验收 |
|---|---|---|---|
| T5.1 | tile 推理 + Hann overlap 融合；支持 2D/2.5D/3D | `tomoseg/ai/infer.py` | 与"整卷一次前向"在小体上数值一致（±1e-3） |
| T5.2 | 概率图落 Zarr（每类一层）+ label 生成 | 同上 | 同模型换阈值不改权重即可出不同 label |
| T5.3 | 后处理链（阈值→watershed 分离粘连→remove islands→smooth） | `tomoseg/core/ops.py` | 参数全部可配、可关 |
| T5.4 | 评估 CLI（`--per-object`、FP/µm³） | `tomoseg/cli.py` | 出 markdown 报告 + 最差 3 例切片图 |
| T5.5 | GUI 里"推理进度 + 结果加载 + 并排对比" | `tomoseg/ui/panels/eval.py` | 全卷推理期间 UI 不冻结（worker 线程） |

**M5 gate**：全卷 4k×4k×600 < 10 min；报告含 8 项指标；UI 不冻结。

### 4.8 M6：经典工具补全（2 周）

T6.1 Hierarchical Watershed（层级树 + 交互融合阈值）｜T6.2 Texture Classification（从 label 训，含 uncertainty）｜T6.3 Interpolate（隔 N 片标注→插值）｜T6.4 Colocalization｜T6.5 去噪：N2V2（2D）/ Noise2Clean / cryoCARE 接口｜T6.6 Stack Normalization + Slice Correction（坏片检测：mean/NCC/SSIM）。

**Gate**：AI 粗分割 + 经典修整的混合流程能处理"膜粘连"实例；去噪前后 Dice 对比有数字。

### 4.9 M7：结构与定量（2 周）

T7.1 Generate Surface（marching cubes + 平滑 + 简化）｜T7.2 表面测量（面积/体积/膜厚度/曲率）｜T7.3 **丝追踪**（归一化交叉相关模板匹配，参考 Amira Trace Filament；不依赖分割）｜T7.4 骨架化（skan）+ Spatial Graph 统计（长度/取向/弯曲度/分支）｜T7.5 定量表导出 CSV + 图｜T7.6 可选：Molecule Cloud View（PDB + 坐标 + 取向）。

**Gate**：出 3 张可直接进论文的定量图/表（膜形态、丝取向分布、颗粒密度）。

### 4.10 M8：批处理与交付（1.5 周）

T8.1 `jobs.yaml` 队列 + `--resume`｜T8.2 `--remote ssh://` 远端执行 + rsync 回传｜T8.3 copick 适配（读/写 picks、segmentation、mesh）｜T8.4 打包（macOS `.app` / Linux AppImage；Windows 视需求）｜T8.5 文档 + 5 分钟上手视频脚本｜T8.6 Recipe 保存/复用（参数化 + Module Browser 式入口）。

**Gate**：组内一位没用过的人，只看文档能独立完成"转换→标注→训练→推理→导出"。

### 4.11 依赖与并行

```
M0 ──┬─ M1 ── M2 ── M3
     └─────────────── M4 ── M5 ──┬─ M6
                                 ├─ M7
                                 └─ M8
```

- M1 的 I/O 与 M2 的 UI 可并行（两人时）。
- **M4 不应等 M3 完成**：M2 出第一批标注即可开训（2.5D 只依赖灰阶+label）。
- M6/M7/M8 彼此独立，可并行。

### 4.12 里程碑 Gate 汇总（写进 WORKLOG，缺一不算过）

| Gate | 判定 |
|---|---|
| M0 | 有基线 Dice 数字 + "是否自训"的判断 |
| M1 | 4k³ 级数据 < 5 s 可交互、20 fps |
| M2 | 45 min 标 5 片（人类实测） |
| M3 | 单点 < 1.5 s、标注快 2× |
| M4 | **独立 tomogram Dice ≥ 0.70**、100 epoch ≤ 40 min |
| M5 | 全卷 < 10 min、报告 8 项指标 |
| M6 | 混合流程解决粘连；去噪前后有对比 |
| M7 | 3 张论文级定量图 |
| M8 | 他人独立跑通 |

---

## 5. 仓库骨架

```
tomoseg/
├── pyproject.toml               # uv; extras: [ui] [train] [dev]
├── README.md                    # 5 分钟上手
├── WORKLOG.md                   # 交接必填：环境、每里程碑数字、决策变更
├── configs/
│   ├── base.yaml
│   └── membrane_2_5d.yaml
├── tomoseg/
│   ├── __init__.py
│   ├── cli.py                   # typer：convert/ui/train/infer/eval/batch/export
│   ├── io/
│   │   ├── mrc.py               # MRC/ST/SITIFF 读写（含 header 与 voxel size）
│   │   ├── convert.py           # mrc → OME-Zarr 多分辨率
│   │   ├── zarr_store.py        # Volume / LabelStore（undo、增量写）
│   │   └── copick_adapter.py    # M8
│   ├── core/
│   │   ├── types.py             # Volume / LabelVolume / MaterialTable / SpatialGraph
│   │   ├── registry.py          # @register("op_name") 插件注册
│   │   └── ops.py               # threshold/region_grow/watershed/remove_islands/smooth_label/interpolate
│   ├── ai/
│   │   ├── unet.py              # UNet2D/3D + backbone（shallow/plain/vgg16/resnet18）
│   │   ├── dataset.py           # ROI/patch 采样
│   │   ├── augment.py           # flip/gamma/noise/elastic + missing_wedge + fourier_amp_match
│   │   ├── train.py
│   │   ├── infer.py             # tile + hann merge + probmap
│   │   ├── evaluate.py          # dice/iou/p/r/per-object/FP density
│   │   └── modelcard.py         # schema + ModelStore
│   └── ui/
│       ├── app.py               # QApplication + MainWindow
│       ├── viewer.py            # napari Viewer 嵌入（三视图 + 十字准星）
│       ├── tools/{brush,lasso,wand,threshold,sam}.py
│       └── panels/{materials,roi,train,models,eval,batch}.py
├── tests/                       # 每个 T 任务至少 1 个单测
├── scripts/
│   ├── check_env.py             # §0.4 的探测脚本
│   └── make_baseline.py         # M0：跑 membrain-seg 出报告
└── reports/                     # baseline / ablation / sam_failures
```

**约定**：每个 `op` 必须有 `param_schema`（dataclass 或 pydantic），GUI 由 schema 自动生成控件——这样 M6 加工具不用重写面板。

---

## 6. 接口契约（改动必须通知人类并同步本文档）

1. **数据布局**：§3.3.1 的目录结构与 §3.3.2 的 `meta.json` 字段名。
2. **config 字段**：§3.5 的 `data / model / train / infer` 四段与键名。
3. **CLI**：§3.6 的子命令与参数名、退出码含义。
4. **model_card**：§3.7 的字段；`preprocess` 必须与权重同存。
5. **label 语义**：uint8、0=未标注/背景、1..255=材质、材质表在 `meta.json`。
6. **物理单位**：所有 z 方向解释前必须查 `voxel_size_angstrom` 与 `is_isotropic`。

---

## 7. 风险登记册

| # | 风险 | 影响 | 缓解 | 触发信号 |
|---|---|---|---|---|
| R1 | 实验室机器无 NVIDIA GPU / 显存 < 8 GB | M4 训练慢、3D 不可行 | 先 2.5D + 小 tile；训练交 ssh 远端或云 | `nvidia-smi` 显示 <8 GB |
| R2 | Mac MPS 上 3D conv 静默回退 CPU | 训练速度骤降 10× | `PYTORCH_ENABLE_MPS_FALLBACK=1` + 实测吞吐；2.5D 优先 | 每 epoch 时间异常 |
| R3 | 标注质量不够（正样本偏置、无负样本） | Dice 上不去，误判为"模型不行" | M2 gate 强制人类实测；采样器强制负比例 | val Dice 卡在 0.4–0.5 |
| R4 | 验证集泄漏（同 tomogram 随机切） | 指标虚高 0.1–0.2，上线崩 | §3.4.4 硬规则；代码层面禁止同 tomogram 跨 split | 训练/验证 Dice 差 < 0.03 |
| R5 | 内存爆（整卷 materialize） | 崩溃、OOM | 全程 zarr + 只取 slice/patch；`np.asarray(whole)` 加断言禁止 | 进程 RSS 突增 |
| R6 | napari 与 PySide6 版本冲突 | 装不上/启动崩 | 锁定组合并写进 lock；升级前跑 smoke test | `ImportError: Qt` |
| R7 | SAM embedding 内存累积 | 长会话变慢/崩 | LRU 上限（按片数，默认 32）+ 手动清 | RSS 单调增长 |
| R8 | micro-sam / membrain-seg 许可证（Ais 是 GPLv3） | 若将来分发可能受限 | **只 import 不拷贝代码**；分发前审许可证；核心自写 | 打包分发前 |
| R9 | 范围蔓延（要"也做粒子拾取/荧光配准"） | 交付延期 | §1.3 不做清单；新需求进 backlog 不插队 | 出现 §1.3 里的功能请求 |
| R10 | 单一 tomogram 过拟合，换样品就废 | 工具不可用 | 训练集必须 ≥2 个 tomogram；FAM 增强跨样品 | 新样品 Dice 掉 > 0.2 |

---

## 8. 坑清单（每条：现象 → 机制 → 做法）

1. **体积内存**：4k×4k×600 float32 ≈ 38 GB。任何 `np.asarray(whole_tomo)` 都会爆 → 全程 Zarr + 只 materialize 当前 slice/patch；在 `Volume.__array__` 里直接 `raise`。
2. **label 写放大**：每次笔刷写全卷 = 灾难 → Zarr chunk 级差异写；undo 存 chunk 快照（bbox + data）。
3. **z 各向异性**：常见 3.4×3.4×10 Å → Thickness 必须在**等向重采样后**的体上定义；报告注明重采样倍数。
4. **缺楔伪影被学成结构**：模型学"沿缺楔方向的条纹" → 训练集含不同缺楔角数据 + MW augmentation。
5. **验证集泄漏**：相邻切片高度相关 → 按 tomogram / 样品批次划分（见 R4）。
6. **SAM 在灰度低 SNR 上失效**：原版 SAM 训练于 RGB → 灰度复制 3 通道 + 百分位归一化 + 用 micro-sam 的 EM 权重 + **给负点是刚需**（膜贴膜只给正点会漏）。
7. **MPS 的 3D conv**：部分算子无 Metal 实现静默回退 CPU → `PYTORCH_ENABLE_MPS_FALLBACK=1` 并实测，别假设。
8. **Dice 在小目标上不稳**：空预测也可能高 Dice → 同时报 per-object 召回与 FP/µm³。
9. **uint8 类别上限**：≤255 材质够用；材质表单独存 JSON，别塞进数据。
10. **模型找不到对应数据**：`model_card.preprocess` 必须存归一化参数与预处理版本号（§3.7）。
11. **不要自造格式**：`.am` 的教训 → 用 OME-Zarr；用户要 MRC 就导出。
12. **napari 的 GIL**：重计算放 worker/子进程，否则拖切片时笔刷卡。
13. **阈值与概率图**：直接输出 label 的模型无法调阈值 → 永远先落 prob map（§3.4.2）。
14. **window/level 与训练归一化不一致**：显示用窗宽窗位、训练用百分位归一化，两套不能混用；统一在 `preprocess.version` 里。

---

## 9. 待核实 / 待人类拍板

**默认答案已给，不拍板就按默认走**（不要因此停工）。

| # | 问题 | 默认 | 影响 |
|---|---|---|---|
| Q1 | 实验室机器 OS + GPU 型号/显存 | 当作有 NVIDIA（≥8 GB），同时保证纯 CPU/MPS 能跑小规模 | M4 训练参数、能否 3D |
| Q2 | 是否需要 Windows 分发（组内他人用） | 不优先；先 macOS/Linux | M8 打包 |
| Q3 | 是否多人同时标注 | 不做并发（单写者 + 文件锁） | M2 数据层复杂度 |
| Q4 | 数据层用自有 Zarr 还是直接 copick | 自有 Zarr + M8 加 copick 适配 | 生态互通 |
| Q5 | 优先做哪类结构：膜 / 衣壳 / 尾丝 / 核糖体 | **膜**（membrain-seg 有预训练，最容易拿到 0.70） | M0 数据与 M4 指标 |
| Q6 | 是否有历史标注可复用 | 当作没有；有则 M2 省一半时间 | M2 周期 |
| Q7 | 训练算力：本机 / 所里 GPU / 云 | 本机 MPS 为主，远端为备 | R1 |
| Q8 | 是否有 Amira 授权可用（做同一数据同一指标对照） | 当作没有；有的话 M5 加一个对照实验，说服力最强 | 论文方法学表述 |

**厂商信息缺口**（查了但未取到全文，不影响动手）：
- Amira 2025.1 之后（2026.x）是否有 3D 训练改进 / SAM2 / 原生 Zarr —— 2025.1 release notes PDF 在其 CDN 上被网络阻断（`curl` 返回 `000`），仅有官方新闻稿口径。
- 授权价格（学术席位年费）—— 公开资料与现场均未给数字。
- Seg+ 的 SAM 具体变体（SAM1 / SAM2 / 自训微调）—— 官方未披露；从 "seed-based + add/remove/move markers" 看更像 SAM1 + 自训微调。

---

## 10. 来源

**厂商资料**
- Amira Software for cryo-electron tomography（datasheet, DTAS-15504230 EN 07 2026）<https://documents.thermofisher.com/TFS-Assets/MSD/Datasheets/amira-software-cryo-et-workflow.pdf>
- Segmentation+ Workroom 产品页 <https://www.thermofisher.com/us/en/home/electron-microscopy/products/software-em-3d-vis/3d-visualization-analysis-software/segmentation-workroom.html>
- Amira AI tools（Life Sciences）<https://www.thermofisher.com/us/en/home/electron-microscopy/products/software-em-3d-vis/amira-software/features/ai-tools-life-sciences.html>
- Release notes 2023.1 / 2023.2 / 2024.1 / 2024.2（Thermo documents CDN）
- 2025.1 公告 <https://www.thermofisher.com/software-em-3d-vis/customerportal/article/amira-and-avizo-software-version-2025-1-is-available>
- 2024.2 公告（VGG16/19/ResNet18、ROI 取代 Patch Set）<https://www.thermofisher.com/software-em-3d-vis/customerportal/news/amira-avizo-2024-2-advanced-ai-features-and-exciting-enhancements>
- 包与扩展对照（FL0242-EN-05-2025）/ Amira for EM（BR0195）/ Cell Biology 版（TN006）/ 综合工具箱（BR0145d）
- 深度学习环境安装（KA-01211）<https://msdcss.powerappsportals.com/knowledgebase/article/KA-01211/en-us>

**开源与文献**
- membrain-seg <https://github.com/teamtomo/membrain-seg>；MemBrain v2, bioRxiv 2024.01.05.574336
- Ais <https://github.com/bionanopatterning/Ais>（GPLv3）
- copick <https://copick.github.io/copick/>（MIT）
- micro-sam / Segment Anything for Microscopy, Nat Methods 2024 <https://doi.org/10.1038/s41592-024-02580-4>
- TomoTwin, Nat Methods 2023 <https://doi.org/10.1038/s41592-023-01878-z>
- DeepETPicker, Nat Commun 2024 <https://doi.org/10.1038/s41467-024-46041-0>
- nnU-Net, Nat Methods 2021 <https://doi.org/10.1038/s41592-020-01008-z>
- Noise2Void / N2V2 <https://doi.org/10.48550/arXiv.2211.08512>

**公开数据（M0 用）**
- EMPIAR-11370 / 11830 / 10989（Amira 官方 datasheet 用过的同一批，便于对照）
- CZ cryoET Data Portal <https://cryoetdataportal.czscience.com/>

## 11. 相关笔记

- [[会议笔记_AI辅助CryoET处理流水线_Thermo_2026-10-30]]（同一份 PPT 的逐页笔记）
- [[方法学_Noise2Void_自监督去噪_调研]]
- [[方法学_Segmentation引导提取与IPET联用_Pipeline]]
- [[论文笔记_TomoROIS_SurfORA_膜ROI分割与形态分析]]
- [[cryo-iPET_单颗粒冷冻电子断层成像_技术笔记]]

---

> **交接说明**：本文档由 Mac mini 上的 Hermes 于 2026-11-03 生成，合并了此前的《调研_Amira软件功能拆解与自研tomogram分割工具方案》（已删除，内容全在本文件 §2）。
> 接手时若有任何与本文冲突的既有计划，以本文 §1.3（不做清单）、§3（契约）、§6（接口）为准；其余可商量。
