[CmdletBinding()]
param(
    [string]$Python = "python"
)
$ErrorActionPreference = "Stop"
$PackageRoot = $PSScriptRoot
$VenvPath = Join-Path $PackageRoot ".venv"
$VenvPython = Join-Path $VenvPath "Scripts\python.exe"

if (-not (Test-Path -LiteralPath $VenvPython)) {
    & $Python -c "import sys; assert sys.version_info[:2] == (3, 12), 'Python 3.12 is required'"
    if ($LASTEXITCODE -ne 0) { throw "Python version check failed" }
    & $Python -m venv $VenvPath
    if ($LASTEXITCODE -ne 0) { throw "Could not create virtual environment" }
}

& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip setup failed" }
& $VenvPython -m pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/xpu
if ($LASTEXITCODE -ne 0) { throw "Intel XPU PyTorch installation failed. Check the tested versions and official XPU wheel index." }
& $VenvPython -m pip install -r (Join-Path $PackageRoot "requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed" }
& $VenvPython -c "import torch; assert torch.xpu.is_available(), 'Intel XPU is not available'; print(torch.__version__, torch.xpu.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw "Intel XPU check failed" }
Write-Host "DrawGrad 3D Python environment ready. Next run .\drawgrad.cmd prepare --resolution 512"
