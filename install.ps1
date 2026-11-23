<#
.SYNOPSIS
    Install vesicle-shell on a Windows machine: conda env, dependencies, PyTorch,
    and a console-free desktop shortcut.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File install.ps1
    powershell -ExecutionPolicy Bypass -File install.ps1 -Cpu -EnvName tomo-cpu

.NOTES
    Writes nothing outside the conda env, the desktop shortcut and this folder.
#>
[CmdletBinding()]
param(
    [string]$EnvName = "tomo",
    [string]$PythonVersion = "3.10",
    [string]$CudaTag = "cu121",
    [switch]$Cpu,
    [switch]$SkipTorch,
    [switch]$NoShortcut,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

function Say($msg) { Write-Host $msg }
function Fail($msg) { Write-Host "ERROR: $msg" -ForegroundColor Red; exit 1 }

Say "== vesicle-shell installer =="
Say "root: $Root"
Say "env : $EnvName (python $PythonVersion)"

# ---------------------------------------------------------------- 1. locate conda
function Find-Conda {
    $cmd = Get-Command conda -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $candidates = @(
        (Join-Path $env:USERPROFILE "miniconda3\Scripts\conda.exe"),
        (Join-Path $env:USERPROFILE "anaconda3\Scripts\conda.exe"),
        (Join-Path $env:USERPROFILE "miniforge3\Scripts\conda.exe"),
        "C:\ProgramData\miniconda3\Scripts\conda.exe",
        "C:\ProgramData\anaconda3\Scripts\conda.exe"
    )
    foreach ($path in $candidates) { if (Test-Path $path) { return $path } }
    return $null
}

$conda = Find-Conda
if (-not $conda) {
    Fail @"
conda not found. Install Miniconda first:
  https://docs.conda.io/en/latest/miniconda.html
Then re-run this script (a new PowerShell window may be needed).
"@
}
Say "conda: $conda"

if ($DryRun) {
    Say "[dry run] would create/verify env '$EnvName', install requirements,"
    Say "[dry run] install torch ($(if ($Cpu) { 'cpu' } else { $CudaTag })), write the desktop shortcut."
    exit 0
}

# ---------------------------------------------------------------- 2. environment
$envList = & $conda env list
$exists = $envList | Select-String -Pattern "^\s*$([regex]::Escape($EnvName))\s" -Quiet
if ($exists) {
    Say "env '$EnvName' already exists, reusing it"
} else {
    Say "creating env '$EnvName' ..."
    & $conda create -y -n $EnvName "python=$PythonVersion"
    if ($LASTEXITCODE -ne 0) { Fail "conda create failed" }
}

function Conda-Python {
    param([string[]]$ArgList)
    & $conda run --no-capture-output -n $EnvName python @ArgList
}

Say "upgrading pip ..."
Conda-Python @("-m", "pip", "install", "--upgrade", "pip", "--quiet")
if ($LASTEXITCODE -ne 0) { Fail "pip upgrade failed" }

Say "installing requirements ..."
Conda-Python @("-m", "pip", "install", "-r", "requirements.txt")
if ($LASTEXITCODE -ne 0) { Fail "dependency install failed" }

if (-not $SkipTorch) {
    if ($Cpu) {
        Say "installing PyTorch (CPU build, CUDA index skipped) ..."
        Conda-Python @("-m", "pip", "install", "torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cpu")
    } else {
        Say "installing PyTorch ($CudaTag) ..."
        Conda-Python @("-m", "pip", "install", "torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/$CudaTag")
    }
    if ($LASTEXITCODE -ne 0) {
        Say "PyTorch install failed -- retry with -Cpu if this machine has no NVIDIA GPU" -ForegroundColor Yellow
        Fail "torch install failed"
    }
}

Say "verifying imports ..."
Conda-Python @("-c", "import torch, numpy, yaml, mrcfile, skimage, scipy, tifffile; print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available())")
if ($LASTEXITCODE -ne 0) { Fail "import check failed" }

# ---------------------------------------------------------------- 3. shortcut
if (-not $NoShortcut) {
    $prefix = (& $conda run -n $EnvName python -c "import sys; print(sys.prefix)").Trim()
    $pythonw = Join-Path $prefix "pythonw.exe"
    if (-not (Test-Path $pythonw)) {
        $pythonw = Join-Path $prefix "python.exe"
        Say "pythonw.exe missing, shortcut will open a console window"
    }
    $desktop = [Environment]::GetFolderPath("Desktop")
    $linkPath = Join-Path $desktop "vesicle-shell.lnk"
    $shell = New-Object -ComObject WScript.Shell
    $shortcut = $shell.CreateShortcut($linkPath)
    $shortcut.TargetPath = $pythonw
    $shortcut.Arguments = "app\workbench.py 8765 --open-browser"
    $shortcut.WorkingDirectory = $Root
    $shortcut.IconLocation = "$pythonw,0"
    $shortcut.Description = "vesicle-shell membrane segmentation GUI"
    $shortcut.Save()
    Say "shortcut: $linkPath"
}

# ---------------------------------------------------------------- 4. weights
$ensemble = @("seed_2p5d_s7", "seed_2p5d_s13", "e1_2p5d_t3")
$missing = $ensemble | Where-Object { -not (Test-Path (Join-Path $Root "checkpoints\$_\\best.pt")) }
if ($missing.Count -gt 0) {
    Say ""
    Say "NOTE: no weights found for: $($missing -join ', ')" -ForegroundColor Yellow
    Say "      Download vesicle-shell-<ver>-with-weights.zip from the GitHub release and unpack it into checkpoints\"
    Say "      or train your own (GUI: 流程 - 一键跑通)."
}

Say ""
Say ""
Say "Step-by-step guide : docs\DEPLOYMENT_GUIDE.md"
Say "                    docs\DEPLOYMENT_GUIDE.pdf (printable)"
Say "Read before publishing numbers: docs\capability_and_limits.pdf"
Say ""
Say "Done. Start the tool with the desktop shortcut, or:"
Say "  $conda run -n $EnvName python app\workbench.py 8765 --open-browser"
