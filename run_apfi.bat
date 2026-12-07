@echo off
title APFI - Personal Finance Agents
cd /d "%~dp0"
echo.
echo === APFI launcher ===
echo Project folder: %CD%
echo.
py -3.13 --version >nul 2>&1
if errorlevel 1 (
  echo Python 3.13 was not found. Install it from python.org, then run this file again.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo [1/4] Creating a private Python 3.13 environment in .venv ...
  py -3.13 -m venv .venv
  if errorlevel 1 ( echo Could not create the environment. & pause & exit /b 1 )
)
set "VPY=%CD%\.venv\Scripts\python.exe"
if not exist ".venv\installed_core.flag" (
  echo [2/4] Installing the core libraries - first run only, a few minutes ...
  "%VPY%" -m pip install --upgrade pip
  "%VPY%" -m pip install -r requirements.txt
  if errorlevel 1 ( echo Core install failed - see the messages above. & pause & exit /b 1 )
  echo done> ".venv\installed_core.flag"
)
if not exist ".venv\installed_ai.flag" (
  echo [3/4] Installing the local AI libraries - optional, about 200 MB ...
  "%VPY%" -m pip install -r requirements-ai.txt
  if errorlevel 1 (
    echo Local AI libraries could not be installed. The app will still run with template advice and no voice.
  ) else (
    echo done> ".venv\installed_ai.flag"
  )
)
echo [4/4] Starting the app. Your browser will open at http://localhost:8501
echo Keep this window open while you use the app. Close it to stop the app.
start "" cmd /c "timeout /t 8 >nul & start http://localhost:8501"
"%VPY%" -m streamlit run app\streamlit_app.py --server.headless true --browser.gatherUsageStats false
pause
