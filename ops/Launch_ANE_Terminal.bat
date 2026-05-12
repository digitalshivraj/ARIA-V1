@echo off
title AURUM NEURAL EDGE - V18 PRO
cd /d "%~dp0"

echo [SYSTEM] Booting ANE V18 Pro...
echo [SYSTEM] Python engine is checking for active MT5 terminal...

ane_env\Scripts\python.exe ANE_V18_Pro.py
pause