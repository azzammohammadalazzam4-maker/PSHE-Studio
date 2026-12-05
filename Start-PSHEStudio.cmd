@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start-PSHEStudio.ps1"
if errorlevel 1 echo PSHE Studio could not start.
pause
