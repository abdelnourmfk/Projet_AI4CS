@echo off
SET PORT=%1
IF "%PORT%"=="" SET PORT=8502
IF EXIST .venv\Scripts\activate.bat (
  call .venv\Scripts\activate.bat
)
echo Starting Streamlit on port %PORT%...
streamlit run src\streamlit_app.py --server.port %PORT% --server.address 0.0.0.0