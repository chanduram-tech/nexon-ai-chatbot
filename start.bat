@echo off
cd /d "%~dp0"
title Nexon AI
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_and_run.ps1"
pause
