@echo off
if exist "%~dp0cipanion-studio.exe" (
  start "" "%~dp0cipanion-studio.exe" --profile eco
) else (
  start "" "%~dp0cipanion.exe" ui --profile eco
)
