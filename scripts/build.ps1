$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
$toolRoot = 'C:\msys64\ucrt64\bin'
$cmake = Join-Path $toolRoot 'cmake.exe'
$ninja = Join-Path $toolRoot 'ninja.exe'

if (-not (Test-Path $cmake)) {
    throw "CMake wurde nicht gefunden: $cmake"
}

& $cmake -S $projectRoot -B "$projectRoot\build" -G Ninja "-DCMAKE_MAKE_PROGRAM=$ninja" '-DCMAKE_BUILD_TYPE=Release'
& $cmake --build "$projectRoot\build" --parallel 8
