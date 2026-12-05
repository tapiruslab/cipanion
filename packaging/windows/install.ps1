# ==============================================================================
# Cipanion Cross-Platform Installer for Windows (PowerShell)
# Copyright (c) 2026 Ahmad Faiz (faiz@tapirusdb.com) - Tapirus Tech Lab
# ==============================================================================
# Usage:
#   irm https://tapirusdb.com/cipanion/install.ps1 | iex
# ==============================================================================

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Version = if ($env:CIPANION_VERSION) { $env:CIPANION_VERSION } else { "0.3.13" }
$BaseUrl = if ($env:CIPANION_BASE_URL) { $env:CIPANION_BASE_URL.TrimEnd('/') } else { "https://tapirusdb.com/downloads/cipanion/v$Version" }
$InstallDir = if ($env:CIPANION_INSTALL_DIR) { $env:CIPANION_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA "Cipanion" }
$Asset = "Cipanion-Studio-$Version-Windows-x64.zip"

function Download-File {
    param([string]$Url, [string]$OutFile)
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        & curl.exe -fsSL --retry 3 --retry-delay 1 -o $OutFile $Url
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to download $Url (curl exit code $LASTEXITCODE)"
        }
    } else {
        Invoke-WebRequest -Uri $Url -OutFile $OutFile -UseBasicParsing
    }
}

Write-Host "`n==> Cipanion Windows Installer (v$Version)" -ForegroundColor Cyan
Write-Host "Zero-dependency local & 3-tier NVMe AI engine + Cipanion Studio Desktop.`n"

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null

$tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("cipanion-bin-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $tmp | Out-Null

try {
    $zipPath = Join-Path $tmp $Asset
    $sumsPath = Join-Path $tmp "SHA256SUMS.txt"

    Write-Host "==> Downloading $Asset..." -ForegroundColor Cyan
    Download-File -Url "$BaseUrl/$Asset" -OutFile $zipPath

    if ($env:CIPANION_SKIP_VERIFY -ne "1") {
        Write-Host "==> Verifying SHA-256 checksum..." -ForegroundColor Cyan
        Download-File -Url "$BaseUrl/SHA256SUMS.txt" -OutFile $sumsPath
        $line = Get-Content -LiteralPath $sumsPath | Where-Object { $_ -match ([regex]::Escape($Asset) + '$') } | Select-Object -First 1
        if (-not $line) {
            throw "Checksum entry for $Asset not found in SHA256SUMS.txt"
        }
        $expectedHash = ($line.Trim() -split '\s+')[0].ToLowerInvariant()
        $actualHash = (Get-FileHash -LiteralPath $zipPath -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actualHash -ne $expectedHash) {
            throw "SHA-256 checksum mismatch! Expected=$expectedHash Actual=$actualHash"
        }
        Write-Host "==> SHA-256 checksum verified ($actualHash)." -ForegroundColor Green
    }

    $unpacked = Join-Path $tmp "unpacked"
    Expand-Archive -LiteralPath $zipPath -DestinationPath $unpacked -Force

    # Stop any running Cipanion processes inside $InstallDir so Windows releases file locks cleanly during updates
    $wasRunning = $false
    $normInstall = $InstallDir.TrimEnd('\')
    Get-Process -Name "cipanion","cipanion-studio" -ErrorAction SilentlyContinue | ForEach-Object {
        try {
            if ($_.Path -and $_.Path.StartsWith($normInstall, [System.StringComparison]::OrdinalIgnoreCase)) {
                $wasRunning = $true
                Write-Host "==> Stopping running $($_.ProcessName) (PID $($_.Id)) before updating..." -ForegroundColor Yellow
                Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue
            }
        } catch {}
    }
    Start-Sleep -Milliseconds 350

    Get-ChildItem -LiteralPath $unpacked -File | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $InstallDir $_.Name) -Force
    }
} finally {
    Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
}

if ($env:CIPANION_NO_MODIFY_PATH -ne "1") {
    $userPath = [Environment]::GetEnvironmentVariable("Path", [EnvironmentVariableTarget]::User)
    $pathEntries = @($userPath -split ';' | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
    if (-not ($pathEntries | Where-Object { $_.TrimEnd('\') -ieq $InstallDir.TrimEnd('\') })) {
        $newPath = (@($pathEntries + $InstallDir) -join ';')
        [Environment]::SetEnvironmentVariable("Path", $newPath, [EnvironmentVariableTarget]::User)
        $env:PATH = "$env:PATH;$InstallDir"
        Write-Host "==> Added $InstallDir to User PATH." -ForegroundColor Green
    }
}

$icoPath = Join-Path $InstallDir "cipanion.ico"
try {
    if (-not (Test-Path -LiteralPath $icoPath)) {
        Download-File -Url "https://tapirusdb.com/cipanion/studio/cipanion.ico" -OutFile $icoPath
    }
} catch {
    # Optional icon download; fall back to executable icon if offline
}

$vbsPath = Join-Path $InstallDir "Cipanion-Studio-App.vbs"
$cipExePath = Join-Path $InstallDir "cipanion.exe"
$vbsContent = @"
Set sh = CreateObject("WScript.Shell")
sh.Run Chr(34) & "$cipExePath" & Chr(34) & " ui --app", 0, False
"@
Set-Content -LiteralPath $vbsPath -Value $vbsContent -Encoding ASCII

$bgVbsPath = Join-Path $InstallDir "Start-Cipanion-Background.vbs"
$bgVbsContent = @"
Set sh = CreateObject("WScript.Shell")
sh.Run Chr(34) & "$cipExePath" & Chr(34) & " serve --port 11434", 0, False
"@
Set-Content -LiteralPath $bgVbsPath -Value $bgVbsContent -Encoding ASCII

# Register per-user cipanion:// URI handler (zero admin required) so 1-click "Launch Engine" in Studio works
try {
    $protoBase = "HKCU:\Software\Classes\cipanion"
    New-Item -Path "$protoBase\DefaultIcon" -Force | Out-Null
    New-Item -Path "$protoBase\shell\open\command" -Force | Out-Null
    Set-ItemProperty -Path $protoBase -Name "(default)" -Value "URL:Cipanion Local Engine Protocol"
    Set-ItemProperty -Path $protoBase -Name "URL Protocol" -Value ""
    Set-ItemProperty -Path "$protoBase\DefaultIcon" -Name "(default)" -Value "`"$cipExePath`",0"
    $wscriptExe = Join-Path $env:SystemRoot "System32\wscript.exe"
    Set-ItemProperty -Path "$protoBase\shell\open\command" -Name "(default)" -Value "`"$wscriptExe`" //B `"$bgVbsPath`""
} catch {
    Write-Host "==> Note: Skipped cipanion:// protocol registration ($($_.Exception.Message))." -ForegroundColor Yellow
}

# If Cipanion was already running before this update, restart the local engine automatically so open Studio windows reconnect cleanly
if ($wasRunning -and $env:CIPANION_NO_RESTART -ne "1") {
    try {
        Start-Process -FilePath $cipExePath -ArgumentList @("serve", "--port", "11434") -WindowStyle Hidden
        Write-Host "==> Restarted Cipanion local engine (v$Version) on http://127.0.0.1:11434." -ForegroundColor Green
    } catch {
        Write-Host "==> Note: Could not auto-restart engine ($($_.Exception.Message)). Run `cipanion ui` to start." -ForegroundColor Yellow
    }
}

if ($env:CIPANION_NO_SHORTCUT -ne "1") {
    try {
        $startMenuDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"
        New-Item -ItemType Directory -Force -Path $startMenuDir | Out-Null
        $lnkPath = Join-Path $startMenuDir "Cipanion Studio.lnk"
        $wsh = New-Object -ComObject WScript.Shell
        $sc = $wsh.CreateShortcut($lnkPath)
        $sc.TargetPath = (Join-Path $env:SystemRoot "System32\wscript.exe")
        $sc.Arguments = "//B `"$vbsPath`""
        $sc.WorkingDirectory = $InstallDir
        $sc.Description = "Cipanion Studio (Desktop App Window)"
        if (Test-Path -LiteralPath $icoPath) {
            $sc.IconLocation = "$icoPath,0"
        } else {
            $sc.IconLocation = "$cipExePath,0"
        }
        $sc.Save()
        Write-Host "==> Created Start Menu shortcut: Cipanion Studio." -ForegroundColor Green
    } catch {
        Write-Host "==> Note: Skipped Start Menu shortcut creation ($($_.Exception.Message))." -ForegroundColor Yellow
    }
}

Write-Host @"

Cipanion v$Version installed successfully!
  Install folder : $InstallDir
  CLI engine     : $InstallDir\cipanion.exe
  Desktop Studio : $InstallDir\cipanion-studio.exe
  App Launcher   : Start Menu -> "Cipanion Studio" (Clean Desktop App Window)

Quick start:
  cipanion hw
  cipanion ui                        # Open Cipanion Studio in Desktop App Window
  cipanion ui --tab                  # Open Cipanion Studio in a regular browser tab
  cipanion update                    # Check and install newer Cipanion releases
  cipanion launch claude             # Connect Claude Code to local Cipanion
  cipanion launch codex              # Connect Codex CLI to local Cipanion
  cipanion launch opencode           # Connect OpenCode to local Cipanion

Studio Web App (connect to local or remote LAN/Cloud engine from any device):
  https://tapirusdb.com/cipanion/studio/
"@ -ForegroundColor Green
