"""Interactive engine health dashboard; requires the pipeline artifacts first."""
from pathlib import Path
import sys
import inspect
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocessing import SENSOR_COLS
from src.features import make_features, FEATURE_COLS
from src.signal_processing import moving_average, butterworth_lowpass, savitzky_golay, fft_spectrum

def wide(render, *args, **kwargs):
    """Use Streamlit's current width API while retaining older-version support."""
    if "width" in inspect.signature(render).parameters:
        kwargs["width"] = "stretch"
    else:
        kwargs["use_container_width"] = True
    return render(*args, **kwargs)

st.set_page_config(page_title="Turbofan Health Monitor", layout="wide")
st.title("AI-Based Turbofan Engine Health Monitoring")
st.caption("NASA C-MAPSS simulated cycle data | Educational prototype, not a certified maintenance tool")
model_path = ROOT / "models/rul_model.joblib"
if not model_path.exists(): st.error("Model artifacts missing. Run `python -m src.run_pipeline` from the project root first."); st.stop()
artifact = joblib.load(model_path); model = artifact["model"]
subset = st.sidebar.selectbox("Subset", ["FD001", "FD002", "FD003", "FD004"])
if artifact.get("subset", "FD001") != subset:
    st.error(f"The saved model is for {artifact.get('subset', 'FD001')}. Run `python -m src.run_pipeline --subset {subset}` to train and prepare this subset.")
    st.stop()
data_path = ROOT / f"processed_data/test_{subset}_labeled.csv"
pred_path = ROOT / f"processed_data/test_{subset}_predictions.csv"
if not data_path.exists() or not pred_path.exists(): st.error(f"Missing processed {subset} data. Run the pipeline for this subset."); st.stop()
data = pd.read_csv(data_path); preds = pd.read_csv(pred_path)
st.markdown("### Project overview")
st.write("A cycle-based prognostics demonstration using trailing sensor statistics, engine-disjoint validation, a Random Forest regressor, and exploratory Isolation Forest outlier screening.")
st.info("The dataset contains simulated measurements. Cycle trends are not raw high-frequency vibration. Health thresholds below are configurable project labels, not aircraft maintenance limits.")
tab1, tab2, tab3, tab4 = st.tabs(["Engine monitor", "DSP explorer", "Evaluation", "Dataset"])
with tab1:
    engine = st.selectbox("Test engine", sorted(data.engine_id.unique()))
    g = data[data.engine_id == engine].sort_values("cycle"); p = preds[preds.engine_id == engine].iloc[0]
    critical = st.sidebar.number_input("Critical threshold (cycles)", 0, 200, 15)
    warning = st.sidebar.number_input("Warning threshold (cycles)", 1, 300, 30)
    status = "Critical" if p.predicted_rul <= critical else "Warning" if p.predicted_rul <= warning else "Healthy"
    c1,c2,c3 = st.columns(3); c1.metric("Predicted RUL", f"{p.predicted_rul:.1f} cycles"); c2.metric("NASA actual RUL", f"{p.actual_rul:.0f} cycles"); c3.metric("Project status", status)
    sensor = st.selectbox("Sensor channel", SENSOR_COLS)
    wide(st.plotly_chart, px.line(g, x="cycle", y=sensor, title=f"Engine {engine}: {sensor} across observed cycles"))
    wide(st.plotly_chart, px.line(g, x="cycle", y=SENSOR_COLS, title="Sensor trend overview"))
    st.warning("Maintenance review alert: predicted RUL entered the configured project warning band." if status != "Healthy" else "No project threshold alert. This is not an operational maintenance decision.")
    anomaly_path = ROOT / "models/anomaly_detector.joblib"
    if anomaly_path.exists():
        detector = joblib.load(anomaly_path)
        engine_features = make_features(g, artifact["window"])
        flags = detector.predict(engine_features[FEATURE_COLS])
        latest_flag = int(flags[-1])
        if latest_flag == -1:
            st.warning("Isolation Forest: latest feature vector is flagged as unusual. This is an exploratory outlier flag, not a diagnosed fault.")
        else:
            st.success("Isolation Forest: latest feature vector is not flagged as unusual.")
        wide(st.plotly_chart, px.scatter(x=g.cycle, y=flags, color=(flags == -1), labels={"x":"Cycle","y":"Isolation Forest label","color":"Outlier"}, title="Exploratory anomaly flags (-1 = unusual)"))
with tab2:
    engine = st.selectbox("DSP engine", sorted(data.engine_id.unique()), key="dsp_engine")
    g = data[data.engine_id == engine].sort_values("cycle"); sensor = st.selectbox("DSP sensor", SENSOR_COLS, key="dsp_sensor")
    filt = st.selectbox("Filter", ["Moving average", "Butterworth low-pass", "Savitzky-Golay"])
    window = st.slider("Window / filter order", 3, min(25, max(3, len(g) if len(g)%2 else len(g)-1)), 5, step=2)
    x = g[sensor].to_numpy(float)
    try:
        y = moving_average(x, min(window, len(x))) if filt == "Moving average" else butterworth_lowpass(x) if filt == "Butterworth low-pass" else savitzky_golay(x, min(window if window%2 else window-1, len(x) if len(x)%2 else len(x)-1))
        fig = go.Figure(); fig.add_scatter(x=g.cycle,y=x,name="Original"); fig.add_scatter(x=g.cycle,y=y,name="Filtered"); fig.update_layout(title="Original versus filtered cycle trend",xaxis_title="Cycle",yaxis_title=sensor); wide(st.plotly_chart, fig)
        freq, amp = fft_spectrum(x); wide(st.plotly_chart, px.line(x=freq,y=amp,labels={"x":"Frequency (cycles^-1)","y":"Amplitude"},title="Single-sided FFT of uniformly indexed cycle trend"))
        st.caption("Frequency axis assumes one equally spaced sample per operating cycle. It cannot be interpreted as vibration frequency.")
    except ValueError as e: st.warning(str(e))
with tab3:
    wide(st.plotly_chart, px.scatter(preds,x="actual_rul",y="predicted_rul",hover_data=["engine_id"],title="NASA test: actual versus predicted RUL"))
    wide(st.plotly_chart, px.bar(preds.sort_values("engine_id"),x="engine_id",y=["actual_rul","predicted_rul"],barmode="group",title="Per-engine terminal RUL"))
    metric_file=ROOT/f"processed_data/test_metrics_{subset}.csv"
    validation_file=ROOT/f"processed_data/validation_metrics_{subset}.csv"
    if metric_file.exists(): st.markdown("**Official test metrics (cycles)**"); wide(st.dataframe, pd.read_csv(metric_file))
    if validation_file.exists(): st.markdown("**Engine-disjoint validation metrics (cycles)**"); wide(st.dataframe, pd.read_csv(validation_file))
    if hasattr(model, "feature_importances_"):
        importance = pd.DataFrame({"feature": artifact["feature_columns"], "importance": model.feature_importances_}).nlargest(15, "importance")
        wide(st.plotly_chart, px.bar(importance.sort_values("importance"), x="importance", y="feature", orientation="h", title="Top Random Forest feature importances"))
with tab4:
    st.write(f"Rows: {len(data):,} | Engines: {data.engine_id.nunique()} | Columns: {len(data.columns)}")
    wide(st.dataframe, data.head(30))
    st.write("2 identifiers, 3 operational settings, and 21 sensor channels. NASA’s public files provide numbered channels; undocumented physical mappings are intentionally not guessed.")
