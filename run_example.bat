@echo off
setlocal
cd /d "%~dp0"
title Tobacco Vision v4.6 - Leaf QA and Review

REM Photos are stored beside this batch file.
set "PHOTO_DIR=%~dp0Tray Imaging Project"
set "OUTPUT_DIR=%~dp0batch_results"

where python >nul 2>&1
if errorlevel 1 (
    echo ERROR: The python command was not found on PATH.
    echo Install Python and select Add Python to PATH, then try again.
    pause
    exit /b 1
)

if not exist "%PHOTO_DIR%\" (
    echo ERROR: The photo folder was not found:
    echo "%PHOTO_DIR%"
    echo Put the "Tray Imaging Project" folder next to run_example.bat.
    pause
    exit /b 1
)

if not exist "%~dp0requirements.txt" (
    echo ERROR: requirements.txt is missing from the project folder.
    pause
    exit /b 1
)

REM Install missing packages before processing any photos.
python -c "import cv2, numpy, openpyxl, skimage" >nul 2>&1
if errorlevel 1 (
    echo A required Python library is missing. Installing dependencies...
    python -m pip install -r "%~dp0requirements.txt"
    if errorlevel 1 (
        echo.
        echo ERROR: Python dependency installation failed.
        echo Try: python -m pip install -r requirements.txt
        pause
        exit /b 1
    )
)

REM Confirm that the active Python environment has everything needed.
python -c "import cv2, numpy, openpyxl, skimage"
if errorlevel 1 (
    echo.
    echo ERROR: One or more required libraries are still missing.
    echo Check that pip and python use the same Python environment.
    pause
    exit /b 1
)

echo.
echo Tobacco Vision v4.6: processing images from:
echo "%PHOTO_DIR%"
echo.
python batch_run.py "%PHOTO_DIR%" --output-dir "%OUTPUT_DIR%"
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" (
    echo.
    echo Some photos were not processed. Check the errors above.
) else (
    echo.
    echo Done! Outputs are in "%OUTPUT_DIR%"
)
pause
exit /b %RESULT%
