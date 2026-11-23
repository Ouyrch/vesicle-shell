# 部署安装教程（从一台什么都没装的 Windows 电脑开始）

本教程按"一步一步照做"写：每一步都给出**要敲的命令**、**应该看到的输出**、**看不到时的处理**。
全程约 20–40 分钟，其中 10–25 分钟是下载依赖。

教程里出现的 `tomo` 是 conda 环境名，`vesicle-shell` 是代码目录名，都可以改，改了就全文替换。

---

## 目录

| 章节 | 内容 | 耗时 |
|---|---|---|
| 1 | 检查这台电脑能不能跑 | 2 分钟 |
| 2 | 装 Miniconda | 5 分钟 |
| 3 | 拿到代码 | 2 分钟 |
| 4 | 一键安装 | 10–25 分钟（主要在下载） |
| 5 | 放模型权重 | 2 分钟 |
| 6 | 第一次启动 | 1 分钟 |
| 7 | 导入自己的数据 | 5 分钟 |
| 8 | 训练 | 15–40 分钟 |
| 9 | 预测 / 扫阈值 / 评分 | 5–15 分钟 |
| 10 | 迁移、升级、卸载 | — |
| 11 | 故障排查（按症状查） | — |

---

## 1. 检查这台电脑能不能跑

打开 **PowerShell**（开始菜单里搜 "PowerShell"），逐条执行。

**1.1 系统版本**

```powershell
winver
```

看到 Windows 10 或 11 即可。低于 Windows 10 不支持（脚本用了较新的 PowerShell 语法）。

**1.2 显卡**

```powershell
nvidia-smi
```

| 看到什么 | 含义 |
|---|---|
| 一张表格，右上角 `CUDA Version: 12.x`，显存 ≥ 8192 MiB | 可以用 GPU，正常路径 |
| 一张表格，显存 4096–6144 MiB | 能跑，训练时把 `batch_size` 改成 1（第 8 章） |
| `'nvidia-smi' 不是内部或外部命令` | 没有 NVIDIA 显卡或驱动，**改用 CPU 模式**：安装时加 `-Cpu`，其余步骤不变 |

**1.3 磁盘空间**

```powershell
Get-PSDrive C | Select-Object Used,Free
```

需要 **≥ 50 GB 空闲**。一个 900 Mvox 的断层图推理一次会产生约 6 GB（概率图 + 膜壳）。

**1.4 conda（有就跳过第 2 章）**

```powershell
conda --version
```

- 打印 `conda 2x.x.x` → 已有 conda，**跳到第 3 章**；
- 报错 → 做第 2 章。

---

## 2. 装 Miniconda

**2.1** 打开 <https://docs.conda.io/en/latest/miniconda.html>，下载 **Miniconda3 Windows 64-bit**。

**2.2** 双击安装包，按下面选：

| 安装页面 | 选什么 |
|---|---|
| Welcome | Next |
| License Agreement | I Agree |
| Install for | **Just Me (recommended)** |
| Destination Folder | 保持默认（`C:\Users\<你的用户名>\miniconda3`） |
| Advanced Options | **两项都不勾**（不要勾 Add to PATH，也不要勾 Register as system Python） |
| 完成页 | 两个勾都取消，点 Finish |

**2.3** 关掉所有 PowerShell 窗口，重新开一个，验证：

```powershell
& "$env:USERPROFILE\miniconda3\Scripts\conda.exe" --version
```

期望：`conda 24.x.x` 或更高。

> 安装脚本能自动在常见位置找 conda，**不需要**把 conda 加进 PATH。

---

## 3. 拿到代码

**建议放这里**：`D:\tools\vesicle-shell`（不要放在 OneDrive / 桌面同步目录，会拖慢训练时的文件扫描）。

**方式 A：有 git**

```powershell
mkdir D:\tools -Force
cd D:\tools
git clone https://github.com/Ouyrch/vesicle-shell.git
cd vesicle-shell
```

**方式 B：没有 git**

1. 打开 <https://github.com/Ouyrch/vesicle-shell>；
2. 绿色 **Code** 按钮 → **Download ZIP**；
3. 解压到 `D:\tools\`，把解压出来的文件夹重命名为 `vesicle-shell`。

**3.1 验证目录结构**

```powershell
cd D:\tools\vesicle-shell
dir
```

应能看到这些名字：

```
app  configs  docs  tools  vesicle_shell  tests
install.ps1   run_gui.bat   run_gui.vbs
README.md     LICENSE       requirements.txt   pyproject.toml
START_HERE.txt
```

看不到 `install.ps1` → 你解压到了下一层目录，用 `cd` 进去一层再 `dir`。

---

## 4. 一键安装

```powershell
cd D:\tools\vesicle-shell
powershell -ExecutionPolicy Bypass -File install.ps1
```

### 4.1 它会依次做四件事

| 步骤 | 你看到的输出（示例） | 耗时 |
|---|---|---|
| 找 conda | `conda: C:\Users\you\miniconda3\Scripts\conda.exe` | 秒 |
| 建环境 | `creating env 'tomo' ...` | 1–2 分钟 |
| 装依赖 | `installing requirements ...` | 3–8 分钟 |
| 装 PyTorch | `installing PyTorch (cu121) ...` | 5–15 分钟 |
| 建快捷方式 | `shortcut: C:\Users\you\Desktop\vesicle-shell.lnk` | 秒 |

### 4.2 成功的样子

最后几行应该是：

```
verifying imports ...
torch 2.5.1+cu121 | cuda available: True
shortcut: C:\Users\you\Desktop\vesicle-shell.lnk

Done. Start the tool with the desktop shortcut, or:
  ... conda.exe run -n tomo python app\workbench.py 8765 --open-browser
```

看到 `cuda available: True` 就说明 GPU 可用。CPU 机器上显示 `False` 是**正常的**，能跑，只是慢约 3 倍。

### 4.3 常用参数

| 参数 | 什么时候用 | 例子 |
|---|---|---|
| `-Cpu` | 没有 NVIDIA 显卡 | `... -File install.ps1 -Cpu` |
| `-EnvName tomo2` | 一台机器装两个版本 | `... -EnvName tomo2` |
| `-SkipTorch` | 内网镜像，PyTorch 自己装 | `... -SkipTorch` |
| `-NoShortcut` | 不想在桌面放图标 | `... -NoShortcut` |
| `-DryRun` | 只想看它打算做什么 | `... -DryRun` |

### 4.4 如果失败

| 报错 | 原因 | 处理 |
|---|---|---|
| `conda not found. Install Miniconda first` | 没装 conda，或装在非标准路径 | 按第 2 章装；或把 `conda.exe` 所在目录告诉脚本（手动跑第 4.5 节） |
| `conda create failed` | 网络断、或磁盘满 | 换网络重试；`conda clean -a` 后重试 |
| `torch install failed` | 显卡驱动太旧 / 没有显卡 | 加 `-Cpu` 重跑 |
| `dependency install failed` | pip 源不通 | 换 pypi 镜像后重跑（见 4.5） |

### 4.5 手动安装（脚本跑不通时的等价步骤）

```powershell
# 1) 建环境
conda create -y -n tomo python=3.10
# 2) 装依赖
conda run --no-capture-output -n tomo python -m pip install -r requirements.txt
# 3) 装 PyTorch（有显卡用 cu121，没有就把 index-url 换成 .../whl/cpu）
conda run --no-capture-output -n tomo python -m pip install torch torchvision `
    --index-url https://download.pytorch.org/whl/cu121
# 4) 验证
conda run -n tomo python -c "import torch, yaml, mrcfile, skimage; print('ok', torch.cuda.is_available())"
```

---

## 5. 放模型权重

仓库里**不含权重**（210 MB）。两种方式选一种。

### 5.1 下载现成的三种子集成（推荐）

1. 打开 <https://github.com/Ouyrch/vesicle-shell/releases>；
2. 下载 `vesicle-shell-2.0.0-with-weights.zip`（186 MB）；
3. 解压，把里面的 `checkpoints` 文件夹整体覆盖到 `D:\tools\vesicle-shell\`。

**验证**：

```powershell
dir D:\tools\vesicle-shell\checkpoints
```

应看到三个文件夹：`e1_2p5d_t3`、`seed_2p5d_s13`、`seed_2p5d_s7`，每个里面有 `best.pt`（约 70 MB）。

### 5.2 自己训练

跳过这一步，直接做第 7、8 章。训练完 `checkpoints\<你的模型名>\best.pt` 会自动出现。

---

## 6. 第一次启动

双击桌面 **vesicle-shell** 图标。浏览器会自动打开 `http://127.0.0.1:8765`。

### 6.1 界面分区

| 区域 | 用途 |
|---|---|
| 顶部菜单 | 导入数据 / 一键跑通 / 训练 / 预测 / 评分 / napari / 退出 |
| 左侧 | 项目树：数据（每个断层图）、模型、预测结果 |
| 中间 | 2D 切片视图；勾选「3D 表面」后变 3D |
| 右侧 | 选中对象的属性：阈值、最小对象、拆分粘连等 |
| 底部 | 控制台：所有命令与日志都打在这里 |

右上角小标签显示 `napari 环境缺失` 是正常的（napari 是可选的三维查看器）。

### 6.2 手动启动（想看日志时用）

```powershell
cd D:\tools\vesicle-shell
conda run --no-capture-output -n tomo python app\workbench.py 8765 --open-browser
```

关掉这个窗口 = 关掉工具。

### 6.3 退出

菜单 **退出**，或直接关闭那个命令行窗口。

---

## 7. 导入自己的数据

菜单 **文件 · 导入数据**。

| 字段 | 怎么填 | 填错的后果 |
|---|---|---|
| 体名 | 唯一、短、英文，如 `tomoA` | 重复会被拒绝 |
| 重建图像 | 你的 tomogram（MRC / TIFF） | — |
| 标注（可选） | IMOD 导出的 seg（二值掩膜）；**训练/验证必须给** | 不给就只能推理、不能训练 |
| 体素 Å | 重建的像素尺寸，如 `8.28,8.28,8.28` | 错一倍 → 尺寸错 2 倍、体积错 8 倍 |
| 预期厚度 | 膜一般 `9,22`（体素）；颗粒按直径 | 只影响标注检查报警，不影响训练 |
| 对比度 | 膜比背景**亮**就勾「反向」；不确定就留空 | 勾错 → 模型什么都找不到（Dice 0.00） |
| 用途 | 训练 / 验证（留出） / 测试（仅推理） | 弄混 → 验证分虚高，见第 8 章 |

**导入后看底部控制台**，工具会自动报告两件事：

```
检测到膜比背景暗（对比 -3.57）→ 与训练数据同极性，不需要反向
⚠ 体素 13.48 Å，比模型训练的 8.28 Å 更粗 1.63 倍 ……
```

第二行是警告：像素尺寸差太多时，先用别的工具重采样到接近 8.28 Å，或者干脆在这份数据上重训。

**命令行等价操作**（批量导入时用）：

```powershell
conda run -n tomo python -m vesicle_shell manifest --manifest manifest.yaml
```

---

## 8. 训练

### 8.1 最少需要多少数据

| 数量 | 结果 |
|---|---|
| 1 个训练体 | 能训，但**验证分会比真实泛化高 0.2–0.3**（实测过） |
| **2 训 + 1 验（推荐起点）** | 训练体用来学，验证体只用于选最佳轮次 |
| 3 训 + 1 验 + 1 留出 | 能给出可信的留出分，这才适合对外报数 |

### 8.2 两种训练方式

**方式 A：一键跑通（省心）**

菜单 **流程 · 一键跑通** → 填模型名、选评测体 → 确定。
它会连续做完：训练 → 预测 → 扫阈值 → 评分，并在结束时报出最佳阈值。

**方式 B：命令行（可控）**

```powershell
conda run --no-capture-output -n tomo python -m vesicle_shell train --config configs\e1_2p5d.yaml
```

### 8.3 参数怎么理解

| 参数 | 默认 | 说明 |
|---|---|---|
| `epochs` | 60 | 整份数据过一遍算一轮；60 轮约 15–25 分钟（RTX 4060 Ti） |
| `samples_per_epoch` | 800 | 每轮抽多少个 patch；数据多时可加大 |
| `batch_size` | 4 | 显存不足就降，降到 1 还能跑 |
| `patch_size_zyx` | 1×256×256 | 2.5D 只取一层（三个通道是相邻三层） |
| `learning_rate` | 1e-3 | 一般不用改 |
| `monitor` | `surface_dice` | 用验证集的表面重合度挑最佳轮次 |

### 8.4 训练期间看什么

控制台每 5 轮打一行：

```
epoch=015 train_loss=1.3536 dice=0.6374 surface_dice=0.5689 recall=0.5366 precision=0.7848 (volume)
```

- `train_loss` 应该稳定下降（起步 2.x → 收敛 1.0–1.3）；
- `dice` 是**验证体全卷**的分数，不是训练集；
- 出现 `saved new best checkpoint` 说明刷新了最佳；
- 60 轮里最佳通常落在第 10–35 轮，之后验证分会回落（过拟合），早停会自动处理。

### 8.5 训练完的产物

```
checkpoints\<模型名>\best.pt     ← 最佳权重（后面预测用这个）
checkpoints\<模型名>\last.pt     ← 最后一轮
runs\ui\<模型名>\config.yaml     ← 这次训练用的完整配置
```

---

## 9. 预测 / 扫阈值 / 评分

### 9.1 预测

界面：左侧选中一个断层图 → 右侧 **预测此体**。

命令行：

```powershell
conda run -n tomo python -m vesicle_shell predict --config configs\e1_2p5d.yaml
```

产物在 `predictions\<名字>\`：`<tomo>_shell.mrc`（膜壳）、`<tomo>_prob.npy`（概率图）。

### 9.2 扫阈值（**别跳过这一步**）

界面：右侧 **扫阈值**。

```powershell
conda run -n tomo python tools\thr_scan.py `
  --prob predictions\ui_tomoA\tomoA_prob.npy --manifest manifest.yaml --tomo tomoA
```

控制台会打出每个阈值的 Dice / recall / precision，并把最佳值自动填回阈值框。

> 实测最优点差别很大：自有数据 0.45–0.85 都出现过。**换了数据就重扫，不要继承。**

### 9.3 评分

界面：右侧 **评分**。

```powershell
conda run -n tomo python tools\regress.py --manifest manifest.yaml `
  --tomo tomoA --pred predictions\ui_tomoA\tomoA_shell.mrc
```

读三张表：

| 表 | 关心什么 | 好/差参考 |
|---|---|---|
| 膜级 | Dice、recall、precision | Dice ≥ 0.6 可用；< 0.5 先查极性与阈值 |
| 对象级 | instance F1、体积偏差 | F1 ≥ 0.4 尚可；体积偏差 > 20% 查最小对象设置 |
| 厚度 | 预测/标注厚度比 | 0.85–1.15 正常；偏离说明阈值没调好 |

### 9.4 抽检（交付前必做）

菜单 **napari**（装了 napari 才可用），或在 2D 视图里翻几层看叠加图。重点看：膜交汇处、细小结构、边缘。

---

## 10. 迁移、升级、卸载

### 10.1 换一台电脑

带三样东西就够：

1. 代码目录（或重新 clone）；
2. `checkpoints\` 整个文件夹；
3. `manifest.yaml` + 你的数据（按清单里的路径放好）。

新机器上重跑第 4 章安装，其余照旧。

### 10.2 升级代码

```powershell
cd D:\tools\vesicle-shell
git pull
powershell -ExecutionPolicy Bypass -File install.ps1     # 依赖有更新时跑一次，没有会自动跳过
```

### 10.3 卸载

```powershell
conda env remove -n tomo
```

再删桌面快捷方式和代码目录。工具只在 `app\server.log` 写日志，不碰系统目录。

---

## 11. 故障排查（按症状查）

| 症状 | 最可能的原因 | 处理 |
|---|---|---|
| 双击快捷方式没反应 | 环境被改名/删除，或代码目录搬了家 | 看 `app\server.log` 最后几行；重跑 `install.ps1` |
| 浏览器打开是空白 | 端口被占用 | 换端口：`python app\workbench.py 8770 --open-browser` |
| 界面显示"0 个对象" | ① 极性反了 ② 阈值太高 ③ 最小对象太大 | 先看导入时的极性提示；再扫阈值；再把最小对象降到 300 试 |
| 训练一开始报 `expect_preprocess_id` | 清单 `preprocess_id` 与配置不一致 | 两者改成同一个字符串 |
| `CUDA out of memory` | 显存不足 | 配置里 `batch_size: 1`，`patch_size_zyx: [1,128,128]` |
| Dice 一直是 0.0 | 几乎都是**极性**问题 | 清单里给该体加 `invert: true`（或去掉），重测 |
| 膜被画得很胖（厚度比 > 1.3） | 像素尺寸比训练数据粗 | 重采样到 8.28 Å，或在该数据上重训 |
| 训练很慢（> 10 分钟/轮） | 数据在机械硬盘/网络盘 | 把数据放 SSD，或配置里开 `cache_in_memory: true` |
| 中文路径报错 | 少数库对非 ASCII 路径敏感 | 数据与导出路径改英文，界面本身支持中文 |
| `ModuleNotFoundError: vesicle_shell` | 不在代码目录下运行 | 先 `cd` 到 `vesicle-shell` 再执行 |

---

## 12. 交接给别人时的一句话

> 解压 `vesicle-shell-2.0.0-with-weights.zip`，在这个目录里跑
> `powershell -ExecutionPolicy Bypass -File install.ps1`，然后双击桌面图标。
> 用之前先看 `docs/capability_and_limits.pdf`——膜的面积/体积可以报，**囊泡计数与尺寸分布还不能**。

---

*本教程对应 vesicle-shell 2.0.0。命令在 Windows 10/11 + PowerShell 5.1 上实测通过。*
