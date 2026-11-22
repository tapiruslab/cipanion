@echo off
if exist "%~dp0cipanion-studio.exe" (
  start "" "%~dp0cipanion-studio.exe"
) else (
  start "" "%~dp0cipanion.exe" ui
)
