@echo off
setlocal
set "python=%~dp0..\.venv\Scripts\python.exe"
if not exist "%python%" (
  echo The project Python environment is missing. See Instaflow-ui\README.md for setup.
  pause
  exit /b 1
)
echo Open http://127.0.0.1:8000 after the server reports that startup is complete.
"%python%" -m uvicorn app:app --app-dir "%~dp0backend" --host 127.0.0.1 --port 8000
if errorlevel 1 pause
