@echo off
cd /d "%~dp0"
if not exist .venv (
    echo Creating virtual environment...
    python -m venv .venv
)
call .venv\Scripts\activate
echo Installing requirements...
python -m pip install -r requirements.txt
echo.
echo Starting app at http://localhost:5000  (press Ctrl+C to stop)
python app.py
pause
