Cipanion Studio v0.3.14 (Windows x64)
======================================

Quick Start
1. Double-click cipanion-studio.exe (or Start-Cipanion-Studio.cmd) to open the native Cipanion Studio window.
2. On 4-8 GB RAM laptops, double-click Start-Cipanion-Eco-LowRAM.cmd.
3. Click "Model Hub" inside Cipanion Studio to download any GGUF model in 1 click, or browse to a local .gguf file.
4. Click "TAP System-1 Studio (<1ms)" to run sub-millisecond JEV & Laya wire-compatible decisions (POST /v1/systemone).
5. Prefer CLI? Open PowerShell in this folder and run `.\cipanion.exe --help`.

Windows SmartScreen Note (Unsigned Open-Source Build)
- If Windows Defender SmartScreen displays "Windows protected your PC", click "More info" -> "Run anyway".
- You can verify archive integrity against SHA256SUMS.txt before extracting:
  powershell -Command "Get-FileHash Cipanion-Studio-*.zip -Algorithm SHA256"

Support & Source
https://tapirusdb.com/cipanion
https://github.com/tapiruslab/cipanion
