@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
if exist "%VENV_PY%" goto run

echo [voice] First run: creating virtual environment .venv ...

set "BASE_PY=python"
where python >nul 2>nul
if not errorlevel 1 goto base_found
set "BASE_PY=C:\Users\Nekromant\Documents\Local-AI-Studio\backend\.venv\Scripts\python.exe"
if not exist "%BASE_PY%" (
    echo [voice] ERROR: Python not found.
    echo [voice] Install Python 3.10+ or restore the Local-AI-Studio backend venv.
    exit /b 1
)

:base_found
echo [voice] Base interpreter: %BASE_PY%
"%BASE_PY%" -m venv ".venv"
if errorlevel 1 (
    echo [voice] ERROR: failed to create .venv
    exit /b 1
)

echo [voice] Installing dependencies: faster-whisper sounddevice numpy keyboard pyperclip httpx nvidia-cublas-cu12 nvidia-cudnn-cu12 ...
"%VENV_PY%" -m pip install --disable-pip-version-check --quiet faster-whisper sounddevice numpy keyboard pyperclip httpx nvidia-cublas-cu12 nvidia-cudnn-cu12
if errorlevel 1 (
    echo [voice] ERROR: dependency installation failed
    exit /b 1
)

:run
"%VENV_PY%" "%~dp0voice.py"
endlocal
