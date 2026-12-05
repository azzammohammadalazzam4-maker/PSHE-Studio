$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
Set-Location -LiteralPath $root

$pythonCommand = $null
$pythonArgs = @()
$launcher = Get-Command py -ErrorAction SilentlyContinue
if ($launcher) {
    $pythonVersion = & py -3.12 -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
    if ($LASTEXITCODE -eq 0) {
        $pythonCommand = "py"
        $pythonArgs = @("-3.12")
    }
}
if (-not $pythonCommand) {
    $launcher = Get-Command python -ErrorAction SilentlyContinue
    if (-not $launcher) {
        throw "Python 3.10 or later is required. Install Python and run this launcher again."
    }
    $pythonCommand = "python"
    $pythonArgs = @()
    $pythonVersion = & $pythonCommand -c "import sys; print('%d.%d' % sys.version_info[:2])"
    if ($LASTEXITCODE -ne 0) {
        throw "Unable to run Python."
    }
}
if ([version]$pythonVersion -lt [version]"3.10") {
    throw "Python 3.10 or later is required; found $pythonVersion."
}

$venvPython = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $venvPython)) {
    & $pythonCommand @pythonArgs -m venv (Join-Path $root ".venv")
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create the local Python environment."
    }
}

& $venvPython -m pip install -r (Join-Path $root "requirements.txt")
if ($LASTEXITCODE -ne 0) {
    throw "Dependency installation failed. Check your internet connection and try again."
}

Write-Host "PSHE Studio is starting at http://127.0.0.1:8765/"
Write-Host "Choose a local Safetensors model, or install requirements-gguf.txt for GGUF generation."
Write-Host "Open http://127.0.0.1:8765/ in your browser."
& $venvPython (Join-Path $root "pshe_studio.py") --host 127.0.0.1 --port 8765
