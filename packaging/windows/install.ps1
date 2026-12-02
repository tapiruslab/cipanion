# ==============================================================================
# Cipanion Cross-Platform Installer for Windows (PowerShell)
# Copyright (c) 2026 Ahmad Faiz (faiz@tapirusdb.com) - Tapirus Tech Lab
# ==============================================================================
# Usage:
#   irm https://tapirusdb.com/cipanion/install.ps1 | iex
# ==============================================================================

$ErrorActionPreference = "Stop"

$Repo = if ($env:CIPANION_REPO) { $env:CIPANION_REPO } else { "tapiruslab/cipanion" }
$Version = if ($env:CIPANION_VERSION) { $env:CIPANION_VERSION } else { "0.3.1" }
$InstallDir = if ($env:CIPANION_INSTALL_DIR) { $env:CIPANION_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA "Cipanion" }
$BuildFromSource = ($env:CIPANION_FROM_SOURCE -eq "1")
$FallbackSiteZipUrl = "https://tapirusdb.com/downloads/Cipanion-Studio-$Version-Windows-x64.zip"
$FallbackSiteSha256 = "3FBF2D3C2155644A00CBE73AF86C81D5364D31DFDE1BA63AA2A4A73704EFC454"

Write-Host "`n==> Cipanion Windows Installer (v$Version)" -ForegroundColor Cyan
Write-Host "Zero-dependency local & 3-tier NVMe AI engine + Cipanion Studio Desktop.`n"

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null

$archOk = ($env:PROCESSOR_ARCHITECTURE -eq "AMD64" -or $env:PROCESSOR_ARCHITEW6432 -eq "AMD64")
if ($BuildFromSource -or -not $archOk) {
    if (-not (Get-Command cargo -ErrorAction SilentlyContinue) -or -not (Get-Command git -ErrorAction SilentlyContinue)) {
        throw "Building from source requires both git and Rust cargo (https://rustup.rs)."
    }
    Write-Host "==> Building Cipanion CLI & Studio Desktop from source..." -ForegroundColor Cyan
    $tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("cipanion-src-" + [System.Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Force -Path $tmp | Out-Null
    Push-Location
    try {
        git clone --depth 1 "https://github.com/$Repo.git" "$tmp\src" | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "git clone failed." }
        Set-Location "$tmp\src"
        cargo build --release --locked -p cipanion-cli
        if ($LASTEXITCODE -ne 0) { throw "cargo build (cipanion-cli) failed." }
        Copy-Item "target\release\cipanion.exe" (Join-Path $InstallDir "cipanion.exe") -Force
        if (Test-Path "crates\cipanion-desktop\Cargo.toml") {
            cargo build --release --locked --manifest-path "crates\cipanion-desktop\Cargo.toml"
            if ($LASTEXITCODE -eq 0 -and (Test-Path "crates\cipanion-desktop\target\release\cipanion-studio.exe")) {
                Copy-Item "crates\cipanion-desktop\target\release\cipanion-studio.exe" (Join-Path $InstallDir "cipanion-studio.exe") -Force
            }
        }
    } finally {
        Pop-Location
        Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }
} else {
    $tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("cipanion-bin-" + [System.Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Force -Path $tmp | Out-Null
    try {
        $zipPath = Join-Path $tmp "Cipanion-Windows-x64.zip"
        $ghBase = if ($Version -eq "latest") {
            "https://github.com/$Repo/releases/latest/download"
        } else {
            "https://github.com/$Repo/releases/download/v$Version"
        }
        $ghStudioUrl = "$ghBase/Cipanion-Studio-$Version-Windows-x64.zip"
        $downloaded = $false
        $expectedHash = $null

        try {
            Write-Host "==> Downloading Cipanion Windows x64 bundle..." -ForegroundColor Cyan
            Invoke-WebRequest -Uri $ghStudioUrl -OutFile $zipPath -UseBasicParsing
            $downloaded = $true
            try {
                $sumsPath = Join-Path $tmp "SHA256SUMS.txt"
                Invoke-WebRequest -Uri "$ghBase/SHA256SUMS.txt" -OutFile $sumsPath -UseBasicParsing
                $line = Get-Content -LiteralPath $sumsPath | Where-Object { $_ -match "Cipanion-Studio-.*-Windows-x64\.zip$" } | Select-Object -First 1
                if ($line) { $expectedHash = ($line.Trim() -split '\s+')[0] }
            } catch {}
        } catch {
            Write-Host "    GitHub Release archive not available yet; using TapirusDB mirror..." -ForegroundColor Yellow
            Invoke-WebRequest -Uri $FallbackSiteZipUrl -OutFile $zipPath -UseBasicParsing
            $downloaded = $true
            $expectedHash = $FallbackSiteSha256
        }

        if (-not $downloaded -or -not (Test-Path $zipPath)) {
            throw "Failed to download Cipanion Windows package."
        }
        if ($expectedHash -and ($expectedHash -match '^[0-9a-fA-F]{64}$')) {
            $actualHash = (Get-FileHash -LiteralPath $zipPath -Algorithm SHA256).Hash
            if ($actualHash.ToUpperInvariant() -ne $expectedHash.ToUpperInvariant()) {
                throw "SHA-256 checksum mismatch! Expected=$expectedHash Actual=$actualHash"
            }
            Write-Host "==> SHA-256 checksum verified." -ForegroundColor Green
        }

        $unpacked = Join-Path $tmp "unpacked"
        Expand-Archive -LiteralPath $zipPath -DestinationPath $unpacked -Force
        Get-ChildItem -LiteralPath $unpacked -File | ForEach-Object {
            Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $InstallDir $_.Name) -Force
        }
    } finally {
        Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }
}

$userPath = [Environment]::GetEnvironmentVariable("Path", [EnvironmentVariableTarget]::User)
$pathEntries = @($userPath -split ';' | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
if (-not ($pathEntries | Where-Object { $_.TrimEnd('\') -ieq $InstallDir.TrimEnd('\') })) {
    $newPath = (@($pathEntries + $InstallDir) -join ';')
    [Environment]::SetEnvironmentVariable("Path", $newPath, [EnvironmentVariableTarget]::User)
    $env:PATH = "$env:PATH;$InstallDir"
    Write-Host "==> Added $InstallDir to User PATH." -ForegroundColor Green
}

Write-Host @"

Cipanion installed successfully!
  Install folder : $InstallDir
  CLI engine     : $InstallDir\cipanion.exe
  Desktop Studio : $InstallDir\cipanion-studio.exe

Quick start:
  cipanion hw
  cipanion ui                        # Open Cipanion Studio Web UI & Model Hub
  cipanion launch claude             # Connect Claude Code to local Cipanion
  cipanion launch codex              # Connect Codex CLI to local Cipanion
  cipanion launch opencode           # Connect OpenCode to local Cipanion
"@ -ForegroundColor Green
