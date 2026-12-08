@echo off
rem Is the stream arriving? Reports fps/size/codec and network diagnostics, no window.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\view.ps1" -Check %*
pause
