@echo off
rem One-click launcher for the X-ray Enhancement GUI.
rem Double-click this file. It starts the Streamlit app and opens it in your
rem browser. Leave this black window open while you use the app; closing it
rem stops the app.

rem Jump to this script's own folder, so double-clicking works from anywhere.
cd /d "%~dp0"

set "STREAMLIT=.venv\Scripts\streamlit.exe"

if not exist "%STREAMLIT%" (
    echo.
    echo ERROR: Could not find %STREAMLIT%
    echo The virtual environment seems to be missing.
    echo From this folder, create it and install deps, then try again.
    echo.
    pause
    exit /b 1
)

echo Starting the X-ray Enhancement app...
echo A browser tab will open at http://localhost:8501
echo Keep this window open while using the app. Press Ctrl+C here to stop it.
echo.

"%STREAMLIT%" run app.py

rem If Streamlit exits (or errors), keep the window open so the message is readable.
echo.
echo The app has stopped.
pause
