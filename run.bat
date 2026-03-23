@echo off
REM Facial Expression Detection - Quick Start
REM This script launches the emotion detection system

echo.
echo ╔═════════════════════════════════════════════════════╗
echo ║  Facial Expression Detection - OpenCV Project      ║
echo ║  Emotions: Fearful, Sad, Serious, Happy, etc.      ║
echo ╚═════════════════════════════════════════════════════╝
echo.

REM Check if virtual environment exists
if not exist ".venv" (
    echo ⚠️  Creating virtual environment...
    python -m venv .venv
)

REM Activate virtual environment
call .venv\Scripts\activate.bat

REM Install dependencies if needed
pip install -q -r requirements_lite.txt

echo.
echo 🎯 Choose an option:
echo.
echo   1) Real-time webcam detection
echo   2) Process single image
echo   3) Process directory of images
echo   4) Run tests
echo   5) Exit
echo.

setlocal enabledelayedexpansion
set /p choice="Enter choice (1-5): "

if "%choice%"=="1" (
    echo.
    echo 📹 Starting webcam emotion detection...
    echo    Controls: Press 'q' to quit, 's' to save frame
    echo.
    python emotions_lite.py
) else if "%choice%"=="2" (
    echo.
    set /p image_path="Enter image path: "
    python emotions_lite.py "!image_path!"
) else if "%choice%"=="3" (
    echo.
    set /p dir_path="Enter directory path: "
    set /p output_dir="Enter output directory [results]: "
    if "!output_dir!"=="" set output_dir=results
    python image_detection_lite.py --directory "!dir_path!" --output "!output_dir!"
) else if "%choice%"=="4" (
    echo.
    echo 🧪 Running system tests...
    echo.
    python test_lite.py
) else (
    echo Exiting...
)

pause
