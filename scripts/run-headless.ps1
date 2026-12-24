param(
    [Parameter(Mandatory = $true)] [string] $Base,
    [Parameter(Mandatory = $true)] [string] $Detail,
    [string] $Work = "$PSScriptRoot\..\data\work\headless",
    [string] $Output = "$PSScriptRoot\..\data\exports",
    [string] $Name = 'panorama',
    [ValidateSet('spherical', 'cylindrical', 'planar')] [string] $Projection = 'spherical',
    [switch] $Dng,
    [switch] $NoTiff,
    [switch] $NoJpeg,
    [int] $Threads = 0
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$binary = Join-Path $projectRoot 'build\bin\PanoramaStudio.exe'
$env:Path = "C:\msys64\ucrt64\bin;$env:Path"

if (-not (Test-Path $binary)) {
    & "$PSScriptRoot\build.ps1"
}

$options = @()
if ($Dng) { $options += '--dng' }
if ($NoTiff) { $options += '--no-tiff' }
if ($NoJpeg) { $options += '--no-jpeg' }
& $binary --headless --base $Base --detail $Detail --work $Work --output $Output --name $Name --projection $Projection --threads $Threads @options
