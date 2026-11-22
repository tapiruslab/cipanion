# Cipanion Studio MSIX Builder (Microsoft Store & Local Sideload Testing)
# Copyright (c) 2026 Ahmad Faiz (faiz@tapirusdb.com) - Tapirus Tech Lab

[CmdletBinding()]
param(
    [ValidateSet("LocalDev", "Store")]
    [string]$Mode = "LocalDev",
    [string]$Version = "",
    [string]$IdentityName = "TapirusTechLab.CipanionStudio",
    [string]$Publisher = "",
    [string]$PublisherDisplayName = "Ahmad Faiz (Tapirus Tech Lab)",
    [string]$OutputPath = "",
    [string]$PfxPath = "",
    [string]$PfxPassword = ""
)

$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = (Resolve-Path (Join-Path $scriptDir "..\..\..")).Path

if ([string]::IsNullOrWhiteSpace($Version)) {
    $cargoToml = Get-Content (Join-Path $repoRoot "Cargo.toml") -Raw
    if ($cargoToml -match '(?m)^version\s*=\s*"([^"]+)"') {
        $Version = $Matches[1]
    } else {
        $Version = "0.1.0"
    }
}

$cleanVer = ($Version -split '-')[0]
$parts = $cleanVer.Split('.')
while ($parts.Count -lt 3) { $parts += "0" }
$msixVersion = "$($parts[0]).$($parts[1]).$($parts[2]).0"

if ([string]::IsNullOrWhiteSpace($Publisher)) {
    if ($Mode -eq "Store") {
        throw "In -Mode Store, pass your Partner Center Publisher ID, e.g. -Publisher 'CN=XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX'."
    }
    # Windows 10/11 requires this OID marker to permit Add-AppxPackage -AllowUnsigned local testing.
    $Publisher = "CN=Ahmad Faiz, OID.2.25.311729368913984317654407730594956997722=1"
}

$studioExe = Join-Path $repoRoot "crates\cipanion-desktop\target\release\cipanion-studio.exe"
$cliExe = Join-Path $repoRoot "target\release\cipanion.exe"
if (-not (Test-Path $studioExe)) {
    $altStudio = Join-Path $repoRoot "crates\cipanion-desktop\target\x86_64-pc-windows-msvc\release\cipanion-studio.exe"
    if (Test-Path $altStudio) { $studioExe = $altStudio }
}
if (-not (Test-Path $cliExe)) {
    $altCli = Join-Path $repoRoot "target\x86_64-pc-windows-msvc\release\cipanion.exe"
    if (Test-Path $altCli) { $cliExe = $altCli }
}

if (-not (Test-Path $studioExe)) {
    throw "Missing cipanion-studio.exe release binary. Run: cargo build --release --locked --manifest-path crates/cipanion-desktop/Cargo.toml"
}
if (-not (Test-Path $cliExe)) {
    throw "Missing cipanion.exe release binary. Run: cargo build --release --locked -p cipanion-cli"
}

$makeappx = Get-Command makeappx.exe -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source
if (-not $makeappx) {
    $makeappx = Get-ChildItem "C:\Program Files (x86)\Windows Kits\10\bin\*\x64\makeappx.exe" -ErrorAction SilentlyContinue |
        Sort-Object FullName -Descending | Select-Object -First 1 -ExpandProperty FullName
}
if (-not $makeappx) {
    throw "Windows SDK makeappx.exe not found under C:\Program Files (x86)\Windows Kits\10\bin\*\x64\"
}

if ([string]::IsNullOrWhiteSpace($OutputPath)) {
    $distDir = Join-Path $repoRoot "dist"
    New-Item -ItemType Directory -Force -Path $distDir | Out-Null
    $suffix = if ($Mode -eq "Store") { "-store" } else { "" }
    $OutputPath = Join-Path $distDir "Cipanion-Studio-$cleanVer-Windows-x64$suffix.msix"
} else {
    $parentDir = Split-Path -Parent $OutputPath
    if ($parentDir) { New-Item -ItemType Directory -Force -Path $parentDir | Out-Null }
}

$stageDir = Join-Path ([IO.Path]::GetTempPath()) ("cipanion-msix-stage-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path (Join-Path $stageDir "Assets") | Out-Null

try {
    Copy-Item $studioExe (Join-Path $stageDir "cipanion-studio.exe") -Force
    Copy-Item $cliExe (Join-Path $stageDir "cipanion.exe") -Force
    Copy-Item (Join-Path $repoRoot "LICENSE") (Join-Path $stageDir "LICENSE") -Force
    Copy-Item (Join-Path $repoRoot "README.md") (Join-Path $stageDir "README.md") -Force
    Copy-Item (Join-Path $repoRoot "packaging\windows\README.txt") (Join-Path $stageDir "README.txt") -Force
    Copy-Item (Join-Path $scriptDir "Assets\*.png") (Join-Path $stageDir "Assets") -Force

    $tpl = Get-Content (Join-Path $scriptDir "AppxManifest.template.xml") -Raw
    $manifest = $tpl.Replace("__IDENTITY_NAME__", $IdentityName)
    $manifest = $manifest.Replace("__PUBLISHER__", $Publisher)
    $manifest = $manifest.Replace("__MSIX_VERSION__", $msixVersion)
    $manifest = $manifest.Replace("__PUBLISHER_DISPLAY__", $PublisherDisplayName)
    [IO.File]::WriteAllText((Join-Path $stageDir "AppxManifest.xml"), $manifest, (New-Object System.Text.UTF8Encoding($false)))

    if (Test-Path $OutputPath) { Remove-Item -Force $OutputPath }
    & $makeappx pack /d $stageDir /p $OutputPath /o
    if ($LASTEXITCODE -ne 0) {
        throw "makeappx.exe pack failed with exit code $LASTEXITCODE"
    }

    if (-not [string]::IsNullOrWhiteSpace($PfxPath)) {
        $signtool = Get-ChildItem "C:\Program Files (x86)\Windows Kits\10\bin\*\x64\signtool.exe" -ErrorAction SilentlyContinue |
            Sort-Object FullName -Descending | Select-Object -First 1 -ExpandProperty FullName
        if (-not $signtool) { throw "signtool.exe not found for MSIX signing" }
        & $signtool sign /f $PfxPath /p $PfxPassword /fd SHA256 /tr http://timestamp.digicert.com /td SHA256 $OutputPath
        if ($LASTEXITCODE -ne 0) { throw "signtool failed for $OutputPath" }
    }

    $hash = (Get-FileHash $OutputPath -Algorithm SHA256).Hash
    Write-Host "Built MSIX ($Mode): $OutputPath"
    Write-Host "SHA-256: $hash"
} finally {
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $stageDir
}
