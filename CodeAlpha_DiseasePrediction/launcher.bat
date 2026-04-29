@echo off
REM Check if streamlit is available
pip show streamlit > nul 2>&1
if errorlevel 1 (
    echo Installing required packages...
    pip install -r requirements.txt
)
streamlit run app.py
pause