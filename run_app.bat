@echo off
rem Launch the Streamlit measurement app with the project venv (has OpenCV, ultralytics, etc.).
cd /d "%~dp0"
if not exist ".venv-measure\Scripts\python.exe" (
    echo .venv-measure not found. Create it with:
    echo   python -m venv .venv-measure
    echo   .venv-measure\Scripts\python.exe -m pip install -r requirements.txt
    exit /b 1
)
".venv-measure\Scripts\python.exe" -m streamlit run app.py %*
