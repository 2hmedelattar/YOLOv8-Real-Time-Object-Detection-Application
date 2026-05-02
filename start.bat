@echo off
echo ================================================
echo   Car Detection Dashboard - Windows Setup
echo ================================================

:: Create venv if missing
if not exist venv (
    echo Creating virtual environment...
    python -m venv venv
)

:: Activate
call venv\Scripts\activate

:: Install packages
echo Installing dependencies...
pip install ultralytics opencv-python flask numpy -q

echo.
echo Setup complete!
echo Starting dashboard at http://localhost:5000
echo Press Ctrl+C to stop
echo.

python app.py
pause
