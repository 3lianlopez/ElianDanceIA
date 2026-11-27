$ErrorActionPreference = "Stop"

$audioSepHome = Join-Path $env:LOCALAPPDATA "ElianDanceAI\AudioSep"
$sourcePath = Join-Path $audioSepHome "source"
$checkpointPath = Join-Path $sourcePath "checkpoint"
$pythonPath = Join-Path $audioSepHome "venv\Scripts\python.exe"
$sourceCommit = "944583f18b84589dc965de3ad77525c945334252"
$audioCheckpoint = @{
    Name = "audiosep_base_4M_steps.ckpt"
    Url = "https://huggingface.co/spaces/badayvedat/AudioSep/resolve/main/checkpoint/audiosep_base_4M_steps.ckpt"
    Sha256 = "F8CDA01BFD0EBD141EEF45D41DB7A3ADA23A56568465840D3CFF04B8010CE82C"
}
$clapCheckpoint = @{
    Name = "music_speech_audioset_epoch_15_esc_89.98.pt"
    Url = "https://huggingface.co/spaces/badayvedat/AudioSep/resolve/main/checkpoint/music_speech_audioset_epoch_15_esc_89.98.pt"
    Sha256 = "51C68F12F9D7EA25FDAACCF741EC7F81E93EE594455410F3BCA4F47F88D8E006"
}

New-Item -ItemType Directory -Force -Path $audioSepHome | Out-Null

if (-not (Test-Path (Join-Path $sourcePath ".git"))) {
    git clone https://github.com/Audio-AGI/AudioSep.git $sourcePath
    if ($LASTEXITCODE -ne 0) {
        throw "No se pudo descargar el código de AudioSep."
    }
    git -C $sourcePath checkout $sourceCommit
    if ($LASTEXITCODE -ne 0) {
        throw "No se pudo fijar la revisión verificada de AudioSep."
    }
}

$installedCommit = (git -C $sourcePath rev-parse HEAD).Trim()
if ($installedCommit -ne $sourceCommit) {
    throw "La revisión de AudioSep no coincide con la versión verificada: $installedCommit"
}

New-Item -ItemType Directory -Force -Path $checkpointPath | Out-Null

if (-not (Test-Path $pythonPath)) {
    py -3.11 -m venv (Join-Path $audioSepHome "venv")
    if ($LASTEXITCODE -ne 0) {
        throw "No se pudo crear el entorno aislado de AudioSep con Python 3.11."
    }
}

& $pythonPath -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    throw "No se pudo actualizar pip en el entorno de AudioSep."
}

& $pythonPath -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) {
    throw "No se pudieron instalar PyTorch y CUDA para la RTX 5060 Ti."
}

& $pythonPath -m pip install -r (Join-Path $PSScriptRoot "..\requirements-audiosep.txt")
if ($LASTEXITCODE -ne 0) {
    throw "No se pudieron instalar las dependencias de AudioSep."
}

foreach ($checkpoint in @($audioCheckpoint, $clapCheckpoint)) {
    $destination = Join-Path $checkpointPath $checkpoint.Name
    if (Test-Path $destination) {
        $actualHash = (Get-FileHash $destination -Algorithm SHA256).Hash
        if ($actualHash -ne $checkpoint.Sha256) {
            throw "El hash del modelo $($checkpoint.Name) no coincide. No se modificó el archivo."
        }
        continue
    }

    $partialPath = "$destination.partial"
    curl.exe --fail --location --retry 3 --continue-at - $checkpoint.Url --output $partialPath
    if ($LASTEXITCODE -ne 0) {
        throw "No se pudo descargar $($checkpoint.Name)."
    }

    $actualHash = (Get-FileHash $partialPath -Algorithm SHA256).Hash
    if ($actualHash -ne $checkpoint.Sha256) {
        throw "El hash descargado de $($checkpoint.Name) no coincide."
    }
    Move-Item -Force $partialPath $destination
}

$env:HF_HOME = Join-Path $audioSepHome "hf_cache"
& $pythonPath -c "import torch; assert torch.cuda.is_available(), 'CUDA no está disponible'; print(torch.__version__, torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) {
    throw "PyTorch no detectó una GPU CUDA compatible."
}

Write-Host "AudioSep quedó instalado en: $audioSepHome"
