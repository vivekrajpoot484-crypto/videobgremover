@echo off
setlocal
cd /d "%~dp0"

if not exist "venv\Scripts\pythonw.exe" (
    echo [ERROR] Python virtual environment not found at "%~dp0venv".
    pause
    exit /b 1
)

if not exist "models\rvm_mobilenetv3.pth" (
    echo [ERROR] RVM MobileNetV3 model weights not found at "%~dp0models\rvm_mobilenetv3.pth".
    pause
    exit /b 1
)

if not exist "E:\Temp" mkdir "E:\Temp" >nul 2>&1
set "TEMP=E:\Temp"
set "TMP=E:\Temp"
set "TORCH_HOME=%~dp0models"
set "TORCH_HUB_OFFLINE=1"
set "HF_HUB_OFFLINE=1"

start "" "%~dp0venv\Scripts\pythonw.exe" -m app.main
