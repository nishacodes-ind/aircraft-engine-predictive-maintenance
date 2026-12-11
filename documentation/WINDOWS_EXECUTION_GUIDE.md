# Windows 11 execution guide

## 1. Install Python and VS Code

Install a current 64-bit Python 3.10 or 3.11 distribution and VS Code. In VS Code, open the project folder, install Microsoft's Python extension, then open **Terminal > New Terminal** (PowerShell).

## 2. Create an isolated environment

```powershell
cd "C:\path\to\Aircraft_Engine_Predictive_Maintenance"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If the `py` launcher is missing, use `python -m venv .venv`. If script activation is blocked, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate.

## 3. Place NASA data

Download and extract the C-MAPSS archive from the NASA PCoE Data Repository or its NASA-owned [Zenodo deposit](https://zenodo.org/records/15346912). Put `train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt` into `dataset\raw`. Repeat for any other subset. The program prints an explicit list of missing files if placement is incomplete.

## 4. Train and evaluate

```powershell
python -m src.run_pipeline --subset FD001
```

The pipeline prints engine-disjoint validation scores and official test scores, then writes CSVs under `processed_data` and model artifacts under `models`. Re-run for the selected dashboard subset. It does not download data automatically.

## 5. Run notebooks

```powershell
jupyter notebook
```

Run notebooks 01 through 04 in order. Select the `.venv` interpreter/kernel in VS Code if prompted.

## 6. Start dashboard

```powershell
streamlit run dashboard\app.py
```

Streamlit prints a local URL, usually `http://localhost:8501`. Keep the terminal open while using it. Stop with Ctrl+C.

## Common errors

- **Missing dataset file:** check exact spelling, subset suffix, and that extracted `.txt` files are directly in `dataset\raw`.
- **RUL row count mismatch:** use the RUL file from the same subset as `test_FDxxx.txt`.
- **Module not found:** activate `.venv` and run `pip install -r requirements.txt` with internet access.
- **PowerShell activation policy:** use the process-only policy command above; it does not change the machine policy.
- **Dashboard says artifacts missing:** run `python -m src.run_pipeline --subset FD001` from the project root first.
- **Short signal filter error:** very short test-engine traces may not satisfy the filter's minimum length or window; choose a shorter Savitzky-Golay window or inspect a longer trace.
- **Different results:** keep the same subset, feature window, package versions and random seed. These are simulated benchmark results and not operational prognoses.
