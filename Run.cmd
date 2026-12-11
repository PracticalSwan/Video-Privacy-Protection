@echo off
setlocal
cd /d "%~dp0"
where ffmpeg.exe >nul 2>&1
if errorlevel 1 goto :ffmpeg
where ffprobe.exe >nul 2>&1
if errorlevel 1 goto :ffmpeg
if not exist "models\yolo11n.pt" goto :models
if not exist "models\face_detection_yunet_2023mar.onnx" goto :models
if not exist ".venv\Scripts\python.exe" (
    py -3.11 -m venv .venv
    if errorlevel 1 goto :python
)
set "PY=.venv\Scripts\python.exe"
if not exist ".venv\privacy-setup-complete" (
    echo Installing the verified Python dependencies. Internet access is required.
    "%PY%" -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
    if errorlevel 1 goto :failed
    "%PY%" -m pip install -r requirements.txt
    if errorlevel 1 goto :failed
    "%PY%" -m pip check
    if errorlevel 1 goto :failed
    echo Verified dependency setup complete>".venv\privacy-setup-complete"
)
echo Open http://127.0.0.1:7860 in your browser (or the URL printed below).
"%PY%" app.py %*
if errorlevel 1 goto :failed
exit /b 0

:ffmpeg
echo FFmpeg and FFprobe must be installed and available on PATH.
echo See README.md for installation instructions, then reopen this file.
goto :failed
:models
echo Model weights are missing. See models\README.md.
goto :failed
:python
echo Install 64-bit Python 3.11 with the Windows Python launcher.
:failed
echo Setup or startup failed. See the messages above and README.md.
pause
exit /b 1
