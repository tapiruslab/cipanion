# Windows Code Signing & SmartScreen Guide

Cipanion is distributed as zero-dependency Windows binaries (`cipanion.exe`, `cipanion-studio.exe`) and an Inno Setup installer (`Cipanion-Studio-<version>-Windows-x86_64-setup.exe`).

## End-User Guidance (Unsigned Open-Source Releases)

Until a publisher Authenticode / EV code-signing certificate accumulates SmartScreen reputation, Windows 10/11 may show **"Windows protected your PC"** on freshly downloaded executables or installers.

To verify integrity and run safely:

1. Verify the downloaded `.zip` or `-setup.exe` SHA-256 digest against the release `SHA256SUMS.txt` (or the checksum displayed at `https://tapirusdb.com/cipanion#download`):

   ```powershell
   Get-FileHash .\Cipanion-Studio-0.3.11-Windows-x64.zip -Algorithm SHA256
   ```

2. When launching for the first time, click **More info** -> **Run anyway**.

---

## Automated Authenticode Signing in GitHub Actions

`.github/workflows/release.yml` automatically detects optional GitHub Actions repository secrets and signs `cipanion.exe`, `cipanion-studio.exe`, and `Cipanion-Studio-<version>-Windows-x86_64-setup.exe` with `signtool.exe` using an RFC 3161 timestamp server (`http://timestamp.digicert.com`).

### Required GitHub Repository Secrets

| Secret Name | Description |
| :--- | :--- |
| `WINDOWS_SIGNING_CERT_B64` | Base64-encoded PKCS#12 (`.pfx`) code-signing certificate (`[Convert]::ToBase64String([IO.File]::ReadAllBytes("cert.pfx"))`) |
| `WINDOWS_SIGNING_CERT_PASSWORD` | Password protecting the `.pfx` private key |

### Export & Encode Command (PowerShell)

```powershell
[Convert]::ToBase64String([IO.File]::ReadAllBytes("tapirus-codesign.pfx")) | Set-Clipboard
```

When neither secret is configured, release workflows complete cleanly without signing and publish verifiable `SHA256SUMS.txt` digests for every artifact.

For **$0 / free Malaysia-compatible signing & SmartScreen removal**, see [MSIX_AND_SIGNING_GUIDE.md](MSIX_AND_SIGNING_GUIDE.md) covering:
- **Microsoft Store (`MSIX`):** Free ($0) Individual Developer registration (Malaysia supported) with automatic Microsoft signing via `packaging/windows/msix/build-msix.ps1`.
- **SignPath Foundation:** Free open-source code signing for `Apache-2.0` executables and `-setup.exe` installers.
