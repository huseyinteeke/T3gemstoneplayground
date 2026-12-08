@echo off
rem One-time: allow the board video (UDP 5000-5001) through Windows Firewall. Asks for administrator rights.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup_firewall.ps1" %*
pause
