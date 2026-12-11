# AI-Based Aircraft Turbofan Engine Health Monitoring

An educational ECE project using the NASA C-MAPSS simulated turbofan dataset to demonstrate sensor trend processing, cycle-domain DSP, regression-based remaining useful life (RUL) prediction, and anomaly screening.

> This is a research/learning prototype. It is not certified for aircraft operation or maintenance decisions. The C-MAPSS readings are simulated operating-cycle measurements, not raw vibration waveforms.

This repository is a complete ECE portfolio project: preprocessing, cycle-domain DSP, engine-wise RUL modeling, anomaly screening, an interactive dashboard, four notebooks, a project report, and interview preparation. It includes NASA's C-MAPSS data files and a trained FD001 model so the dashboard can run after installing dependencies.

[Project report (PDF)](reports/ECE_Project_Report.pdf) | [Interview preparation (PDF)](reports/Interview_Preparation.pdf) | [Windows execution guide](documentation/WINDOWS_EXECUTION_GUIDE.md) | [Dataset notes](documentation/DATASET.md)

## Quick start (Windows 11 PowerShell)

```powershell
cd "C:\path\to\Aircraft_Engine_Predictive_Maintenance"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal, then activate again.

The delivered ZIP includes the NASA C-MAPSS archive and extracted text files from the [NASA PCoE Zenodo deposit](https://zenodo.org/records/15346912), with attribution in [dataset/ATTRIBUTION.txt](dataset/ATTRIBUTION.txt). Alternatively, download it from the [NASA PCoE Data Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/). Extracted files are already in `dataset/raw/`. See [documentation/DATASET.md](documentation/DATASET.md).

## Run the pipeline

From the project root:

```powershell
python -m src.run_pipeline --subset FD001
```

It creates processed labeled data, engine-disjoint validation metrics, an official-test prediction table and metrics, a saved Random Forest model, and an Isolation Forest detector. To run another subset, replace `FD001` with `FD002`, `FD003`, or `FD004`. The dashboard loads these files and never retrains at startup.

```powershell
streamlit run dashboard/app.py
```

## Notebook order

1. `notebooks/01_Data_Understanding.ipynb`
2. `notebooks/02_Preprocessing_and_DSP.ipynb`
3. `notebooks/03_Machine_Learning_Development.ipynb`
4. `notebooks/04_Testing_and_Evaluation.ipynb`

Start Jupyter with `jupyter notebook`. The notebooks call the same `src` modules as the command-line pipeline.

## Dataset columns

Two identifiers (`engine_id`, `cycle`), three operating-setting columns, and 21 numbered sensor columns are read from the NASA whitespace-delimited files. NASA's numbered columns do not provide a per-column physical transducer mapping in the distributed files; this project does not invent one. The original rows contain no header.

## Methods and limits

- Training target: each engine's final training cycle minus the current cycle. Optional RUL clipping is available as an explicit modeling choice but defaults off.
- Test target: official NASA RUL at the final observed test row, extended backward by cycles within each engine for evaluation.
- Features: trailing-window sensor mean, standard deviation and linear slope, plus current operating settings. They use only current and previous rows within each engine.
- Validation: an engine-group split keeps all cycles of an engine on one side of the split.
- DSP: moving average, zero-phase Butterworth low-pass and Savitzky-Golay smoothing; FFT assumes equally spaced cycle samples. Its frequency axis is in cycles^-1 and must not be interpreted as vibration frequency.
- Status thresholds and Isolation Forest flags are configurable exploratory labels, not certified limits or proof of a physical fault.

## Project structure

`src/` contains preprocessing, filters, features, prediction and anomaly modules. `dashboard/` contains Streamlit. `notebooks/` contains the four workflow notebooks. `documentation/` contains detailed execution, architecture and interview material. `reports/` contains PDF generation sources and final PDFs (generated locally).

## Reproducibility and outputs

Use `run_project.bat` for setup guidance or invoke the commands above. The repository includes the NASA source files, processed FD001 tables, trained model artifacts and measured metrics. Running the pipeline for another subset creates its corresponding outputs. The report generator labels results as pending if no local run outputs exist.

### FD001 run in this delivered project

The included run used a 20-cycle trailing window, Random Forest with 250 trees, and seed 42. The engine-disjoint training validation scores were: Linear Regression MAE 28.480 / RMSE 35.975 cycles; Random Forest MAE 22.838 / RMSE 32.284 cycles. On the 100 official FD001 test engines, Random Forest scored MAE 22.613 / RMSE 31.314 cycles. These are this project's computed results, not operational accuracy claims.

![FD001 terminal test-engine actual versus predicted RUL](reports/actual_vs_predicted.png)

Generate the two PDFs from the project root with `python reports/generate_pdfs.py`. The report embeds the locally generated FD001 test plot and metrics when present; otherwise it explicitly says results are pending. Re-run the generator after running the pipeline to update the report.

## References

1. NASA Prognostics Center of Excellence, “Turbofan Engine Degradation Simulation Data Set,” [NASA Data Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/).
2. A. Saxena et al., “Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation,” *International Conference on Prognostics and Health Management*, 2008.
3. R. B. Randall, *Vibration-based Condition Monitoring*, Wiley, 2011 (general DSP reference; this project does not treat C-MAPSS cycles as vibration).
4. SciPy documentation, `scipy.signal` and NumPy FFT documentation.
