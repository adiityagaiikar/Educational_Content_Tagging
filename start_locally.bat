@echo off
setlocal

set PROJECT_DIR=%~dp0
set VENV_PYTHON=C:\Users\adity\venv\Scripts\python.exe
set DATA_DIR=%PROJECT_DIR%data

echo 🧠 Enterprise AI Engine — Local Startup Script
echo ────────────────────────────────────────────────────────
echo.

:: 1. Verify VENV
if not exist "%VENV_PYTHON%" (
    echo [ERROR] Virtual environment not found at C:\Users\adity\venv
    echo Please ensure the venv is correctly created.
    exit /b 1
)

:: 2. Ensure Data directory exists
if not exist "%DATA_DIR%" (
    echo [INFO] Creating data directory...
    mkdir "%DATA_DIR%"
)

:: 3. Install Dependencies (Fast check)
echo [1/3] Verifying core dependencies...
"%VENV_PYTHON%" -m pip install -r "%PROJECT_DIR%requirements.txt" --quiet
if %ERRORLEVEL% neq 0 (
    echo [WARNING] Dependency check failed. Continuing anyway...
)

:: 4. Start Backend
echo [2/3] Launching FastAPI Backend (Port 8000)...
start "ContentIQ-Backend" /D "%PROJECT_DIR%" "%VENV_PYTHON%" -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

:: 5. Start Frontend
echo [3/3] Launching Streamlit Frontend (Port 8501)...
timeout /t 5 >nul
set PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
start "ContentIQ-Frontend" /D "%PROJECT_DIR%" streamlit run frontend/app.py --server.port 8501

echo.
echo ────────────────────────────────────────────────────────
echo ✅ Startup commands sent! 
echo Dashboard: http://localhost:8501
echo API Docs: http://localhost:8000/docs
echo ────────────────────────────────────────────────────────
echo Keep the new terminal windows open to keep the services running.
pause
