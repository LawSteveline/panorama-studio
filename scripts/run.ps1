$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
$binary = Join-Path $projectRoot 'build\bin\PanoramaStudio.exe'
$env:Path = "C:\msys64\ucrt64\bin;$env:Path"

if (-not (Test-Path $binary)) {
    & "$PSScriptRoot\build.ps1"
}

& $binary
