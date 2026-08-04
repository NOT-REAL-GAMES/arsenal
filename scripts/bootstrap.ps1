$ErrorActionPreference = 'Stop'

$version = '2026.14.1'
$archiveName = "slang-$version-windows-x86_64.zip"
$expectedHash = '5ed0a59d650a0af0aca45d5db4e083b3d8fb5cea05748747dd95dfbe9c580658'
$repositoryRoot = Split-Path -Parent $PSScriptRoot
$toolRoot = Join-Path $repositoryRoot '.cache\tools'
$archive = Join-Path $toolRoot $archiveName
$destination = Join-Path $toolRoot 'slang'
$url = "https://github.com/shader-slang/slang/releases/download/v$version/$archiveName"

New-Item -ItemType Directory -Force -Path $toolRoot | Out-Null
if (-not (Test-Path -LiteralPath $archive)) {
    Write-Host "Downloading Slang $version..."
    curl.exe -L --fail --retry 3 --output $archive $url
}

$actualHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $archive).Hash.ToLowerInvariant()
if ($actualHash -ne $expectedHash) {
    throw "Slang archive checksum mismatch: $actualHash"
}

if (-not (Test-Path -LiteralPath (Join-Path $destination 'bin\slangc.exe'))) {
    New-Item -ItemType Directory -Force -Path $destination | Out-Null
    tar -xf $archive -C $destination
}

Write-Host "Slang ready at $(Join-Path $destination 'bin\slangc.exe')"
Write-Host 'CMake will build the matching pinned SPIR-V validator.'
