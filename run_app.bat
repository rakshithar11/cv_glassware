@echo off
rem Launch the Streamlit measurement app with the project venv (has OpenCV, ultralytics, etc.).
cd /d "%~dp0"
if not exist ".venv-measure\Scripts\python.exe" (
    echo .venv-measure not found. Create it with:
    echo   python -m venv .venv-measure
    echo   .venv-measure\Scripts\python.exe -m pip install opencv-python ultralytics streamlit pandas numpy scipy openpyxl
    exit /b 1
)
".venv-measure\Scripts\python.exe" -m streamlit run app.py %*
