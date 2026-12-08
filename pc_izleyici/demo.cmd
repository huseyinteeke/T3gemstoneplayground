@echo off
rem No board needed: simulated board stream + viewer. Options: -Pattern colors^|life^|bars^|test, -Rtp
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\demo.ps1" %*
if errorlevel 1 pause
