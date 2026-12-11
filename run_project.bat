@echo off
setlocal
cd /d "%~dp0"
echo Aircraft Engine Predictive Maintenance - Windows launcher
echo 1. Train/evaluate FD001 pipeline
echo 2. Launch Streamlit dashboard (requires generated artifacts)
echo 3. Launch Jupyter notebooks
echo 4. Generate report and interview PDFs
echo 5. Exit
set /p choice=Select an option [1-5]: 
if "%choice%"=="1" goto pipeline
if "%choice%"=="2" goto dashboard
if "%choice%"=="3" goto notebooks
if "%choice%"=="4" goto pdfs
goto end
:pipeline
if not exist .venv\Scripts\python.exe (echo Create environment first: py -3.11 -m venv .venv ^&^& .venv\Scripts\python -m pip install -r requirements.txt & goto end)
.venv\Scripts\python.exe -m src.run_pipeline --subset FD001
goto end
:dashboard
.venv\Scripts\streamlit.exe run dashboard\app.py
goto end
:notebooks
.venv\Scripts\jupyter.exe notebook
goto end
:pdfs
.venv\Scripts\python.exe reports\generate_pdfs.py
goto end
:end
endlocal
