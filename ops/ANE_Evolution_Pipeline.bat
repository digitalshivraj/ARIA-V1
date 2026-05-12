@echo off
title ANE V18 Pro - Nightly Evolution Pipeline
color 0B

:: Set up a log file so we can run this completely unattended
set LOGFILE=Weekly_Evolution_Log.txt
echo =================================================================== >> %LOGFILE%
echo [SYSTEM BOOT] ANE EVOLUTION PIPELINE TRIGGERED AT %date% %time% >> %LOGFILE%
echo =================================================================== >> %LOGFILE%

call ane_env\Scripts\activate.bat

echo [PHASE 1] Syncing Live MT5 Memory to Keras Matrix... >> %LOGFILE%
python ane_memory_sync.py >> %LOGFILE% 2>&1

echo [PHASE 2] Calibrating Deep Neural Network (Autoencoder)... >> %LOGFILE%
python train_ane_offline.py >> %LOGFILE% 2>&1

echo [PHASE 3] Updating the Risk Shield (Meta-Labeler)... >> %LOGFILE%
python ane_meta_labeler.py >> %LOGFILE% 2>&1

echo =================================================================== >> %LOGFILE%
echo [SUCCESS] ALL AI SYSTEMS UPDATED AND SEALED AT %time% >> %LOGFILE%
echo =================================================================== >> %LOGFILE%
echo. >> %LOGFILE%

exit