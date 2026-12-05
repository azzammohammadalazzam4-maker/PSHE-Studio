$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "Run Start-PSHEStudio.cmd first so the Python environment is installed."
}

$answer = Read-Host "Download BLOOM-560M (about 1.1 GB) from Hugging Face for the tested Safetensors path? [y/N]"
if ($answer -notin @("y", "Y", "yes", "YES")) {
    Write-Host "Download cancelled."
    exit 0
}

$destination = Join-Path $root "models\bloom-560m"
New-Item -ItemType Directory -Force -Path $destination | Out-Null
$env:PSHE_MODEL_DIR = $destination
try {
    & $python -c "import os; from huggingface_hub import snapshot_download; snapshot_download(repo_id='bigscience/bloom-560m', local_dir=os.environ['PSHE_MODEL_DIR'])"
    if ($LASTEXITCODE -ne 0) {
        throw "BLOOM-560M download failed."
    }
} finally {
    Remove-Item Env:PSHE_MODEL_DIR -ErrorAction SilentlyContinue
}

Write-Host "Model downloaded to: $destination"
Write-Host "In PSHE Studio, initialize this folder to use the tested Safetensors inference path."
