# Windows 安装部署（实验室其他电脑）

> 需要"每一步都带期望输出、按症状查表"的完整版：
> **[`DEPLOYMENT_GUIDE.md`](DEPLOYMENT_GUIDE.md)** / [`DEPLOYMENT_GUIDE.pdf`](DEPLOYMENT_GUIDE.pdf)。
> 本文是简版速查。

目标：另一台 Windows 10/11 电脑上，从零到能跑自己的断层图，全程约 20–40 分钟（取决于网速）。

## 0. 前提

| 项 | 要求 | 说明 |
|---|---|---|
| 系统 | Windows 10 / 11 64-bit | 亦可 Linux，但脚本只写了 Windows |
| 显卡 | NVIDIA，≥8 GB 显存（推荐 ≥16 GB） | 没有也能跑，纯 CPU 推理约慢 3 倍 |
| 磁盘 | ≥50 GB 空闲 | 一个 900 Mvox 体 + 概率图 ≈ 6 GB |
| 网络 | 能访问 pypi 与 pytorch.org | 首次安装约 2–3 GB |

## 1. 装 Miniconda（只需一次）

下载 <https://docs.conda.io/en/latest/miniconda.html> 的 Windows 64-bit 安装包，
一路默认即可（**不需要**勾选加入 PATH，安装脚本会自己找）。

装完在「开始菜单」里打开 **Anaconda Prompt (miniconda3)**，或者直接打开 PowerShell。

## 2. 拿到代码

```powershell
cd $HOME
git clone https://github.com/Ouyrch/vesicle-shell.git
cd vesicle-shell
```

没有 git 时：在 GitHub 页面 **Code → Download ZIP**，解压到 `C:\Users\<你>\vesicle-shell`。

## 3. 一键安装

```powershell
powershell -ExecutionPolicy Bypass -File install.ps1
```

它做四件事：

1. 找到 conda（找不到会打印下载链接后退出，不会乱装）；
2. 创建环境 `tomo`（Python 3.10）；
3. 安装依赖 + PyTorch **CUDA 12.1** 版本（纯 CPU 机器加 `-Cpu`）；
4. 在桌面放一个 **囊泡分割工具** 快捷方式（无黑窗口）。

常用参数：

| 参数 | 作用 |
|---|---|
| `-EnvName tomo2` | 换环境名（一台机器多个版本时用） |
| `-Cpu` | 装 CPU 版 PyTorch（无显卡机器） |
| `-NoShortcut` | 不创建桌面快捷方式 |
| `-SkipTorch` | 只装依赖，PyTorch 自己装（内网镜像时用） |

安装完可以验证：

```powershell
conda run -n tomo python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

期望看到 `2.x.x True`（CPU 机器上是 `False`，可以正常用）。

## 4. 放权重

模型权重不在仓库里（210 MB）。两种方式：

**A. 下载三种子集成**（推荐，与文档里的数字一致）

从 GitHub 项目页 **Releases** 下载 `vesicle-shell-<版本>-with-weights.zip`
（只想要代码时用不带后缀的 `vesicle-shell-<版本>.zip`），解压后目录结构是：

```
vesicle-shell/
  checkpoints/
    seed_2p5d_s7/best.pt
    seed_2p5d_s13/best.pt
    e1_2p5d_t3/best.pt
```

**B. 自己训**（用自己的数据，见第 6 步）

## 5. 第一次启动

双击桌面 **囊泡分割工具**，浏览器会自动打开 `http://127.0.0.1:8765`。

界面左侧是项目树，首次运行时清单是空的，先导入数据。

想看到诊断信息时改用命令行启动（会显示日志）：

```powershell
conda run -n tomo python app\workbench.py 8765 --open-browser
```

## 6. 导入自己的数据

**界面方式**：菜单 **文件 · 导入数据** →

| 字段 | 填什么 |
|---|---|
| 体名 | 任意唯一名字，例如 `tomoA` |
| 重建图像 | 你的 tomogram（MRC / TIFF） |
| 标注（可选） | IMOD 导出的 seg（二值 MRC / TIFF）；训练/验证时必须给 |
| 体素 Å | 重建时的像素尺寸，**必填且必须准确**（TIFF 头里没有这个信息） |
| 预期厚度 | 膜一般 9–22 体素；颗粒按直径填 |
| 对比度 | 膜比背景**亮**就勾「反向」——不确定就留空，导入后工具会自己判并提示 |
| 用途 | 训练 / 验证 / 测试 |

**命令行方式**（批量、可脚本化）：

```powershell
conda run -n tomo python -m vesicle_shell manifest --manifest manifest.yaml
```

清单格式见 `manifest.template.yaml`；`voxel_size_angstrom` 与 `preprocess_id` 是必填项，
工具用它防止"训练和推理用了不同预处理"这种静默错误。

## 7. 训练 → 预测 → 评分

界面：菜单 **流程 · 一键跑通**（训练 → 预测 → 扫阈值 → 评分，一个任务跑完）。

命令行：

```powershell
conda run -n tomo python -m vesicle_shell train --config configs\e1_2p5d.yaml
conda run -n tomo python -m vesicle_shell predict --config configs\e1_2p5d.yaml
```

## 8. 常见问题

| 现象 | 原因 / 处理 |
|---|---|
| 双击快捷方式没反应 | 打开 `app\server.log` 看最后几行；多为 conda 环境路径变了，重跑 `install.ps1` |
| 界面显示"0 个对象" | 先看对比度极性对不对（导入时会提示），再看阈值与最小对象体积 |
| 训练一开始就报 `expect_preprocess_id` | 清单里的 `preprocess_id` 和配置里的不一致，两者必须相同 |
| 显存不足 | 训练配置里把 `batch_size` 调到 1，或 `patch_size_zyx` 降到 128×128 |
| napari 打不开 | 设置环境变量 `VESICLE_NAPARI_PYTHON` 指向装了 napari 的 python；不设则用本环境 |
| 中文路径报错 | 数据与导出路径尽量用英文；界面本身支持中文名 |

## 9. 卸载

```powershell
conda env remove -n tomo
```

再删除桌面快捷方式和代码目录即可；工具不在系统目录写任何东西（只写自己的 `app\server.log`）。
