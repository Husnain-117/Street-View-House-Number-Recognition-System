@echo off
echo ============================================
echo SVHN Recognition Demo
echo ============================================
echo.

REM Activate virtual environment if exists
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
)

echo Starting Streamlit demo...
echo Open http://localhost:8501 in your browser
echo.

streamlit run app\demo.py --server.port 8501

pause
