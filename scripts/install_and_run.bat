@echo off
cd /d "%~dp0.."
python --version >nul 2>&1
if errorlevel 1 (
    echo Python 3 was not found. Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
    pause
    exit /b 1
)
python -c "import tkinter" >nul 2>&1
if errorlevel 1 (
    echo This Python has no Tk. Run the Python installer again, choose Modify, and tick "tcl/tk and IDLE".
    pause
    exit /b 1
)
python -c "import numpy, matplotlib" >nul 2>&1
if errorlevel 1 (
    echo Installing numpy and matplotlib ^(one-time download, about 60 MB^)...
    python -m pip install --disable-pip-version-check --prefer-binary -r requirements.txt
    if errorlevel 1 (
        echo Install failed. Check your internet connection and run this file again.
        pause
        exit /b 1
    )
)
echo Starting QubitLab...
python qubit_lab.py
pause
