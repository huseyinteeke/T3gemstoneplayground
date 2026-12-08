@echo off
rem Live view + recording to recordings\o1_<date>_<time>.mp4 (saved when the window closes)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\view.ps1" -Record auto %*
pause
