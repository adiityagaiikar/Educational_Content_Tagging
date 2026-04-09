@echo off
setlocal

set PROJECT_DIR=%~dp0
set VENV_PYTHON=C:\Users\adity\venv\Scripts\python.exe

echo ⚡ Enterprise AI Engine — LITE BOOTSTRAP
echo ────────────────────────────────────────────────────────
echo.

:: 1. Verify VENV
if not exist "%VENV_PYTHON%" (
    echo [ERROR] Virtual environment not found at C:\Users\adity\venv
    exit /b 1
)

:: 2. Start Lite Backend
echo [1/2] Launching LITE Backend (Port 8000)...
start "ContentIQ-Backend-LITE" /D "%PROJECT_DIR%" "%VENV_PYTHON%" -m uvicorn backend.main_lite:app --host 0.0.0.0 --port 8000 --reload

:: 3. Start Frontend (Pointing to port 8000)
echo [2/2] Launching Dashboard (Port 8501)...
timeout /t 5 >nul
start "ContentIQ-Frontend" /D "%PROJECT_DIR%" streamlit run frontend/app.py --server.port 8501

echo.
echo ────────────────────────────────────────────────────────
echo ✅ Lite Startup Complete!
echo Mode: BYPASS (ML Models Mocked)
echo Dashboard: http://localhost:8501
echo ────────────────────────────────────────────────────────
pause
