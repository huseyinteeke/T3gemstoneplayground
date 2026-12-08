@echo off
rem Live view of the O1 stream. Extra options are passed on, e.g.  view.cmd -Rtp
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\view.ps1" %*
if errorlevel 1 pause
