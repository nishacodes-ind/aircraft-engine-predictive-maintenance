"""Generate the project report and interview handbook PDFs.

Run from project root after `pip install -r requirements.txt`:
    python reports/generate_pdfs.py
When predictions exist, their actual graphs and scores are incorporated. Otherwise
the report explicitly labels results pending and makes no performance claim.
"""
from pathlib import Path
import sys
import re
import pandas as pd
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, PageBreak,
    Table, TableStyle, Image, KeepTogether, Preformatted)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"; OUT.mkdir(exist_ok=True)
NAVY = colors.HexColor("#17324D"); TEAL = colors.HexColor("#167D8D")
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="Title2", parent=styles["Title"], fontSize=25, leading=31, textColor=NAVY, alignment=TA_CENTER, spaceAfter=18))
styles.add(ParagraphStyle(name="H1x", parent=styles["Heading1"], fontSize=16, leading=20, textColor=NAVY, spaceBefore=10, spaceAfter=8))
styles.add(ParagraphStyle(name="H2x", parent=styles["Heading2"], fontSize=11, leading=14, textColor=TEAL, spaceBefore=7, spaceAfter=4))
styles.add(ParagraphStyle(name="Smallx", parent=styles["BodyText"], fontSize=8, leading=11))
styles.add(ParagraphStyle(name="Qx", parent=styles["BodyText"], fontSize=8.4, leading=11, spaceAfter=5))

def footer(canvas, doc):
    canvas.saveState(); w,h=A4
    canvas.setStrokeColor(TEAL); canvas.line(18*mm, 15*mm, w-18*mm, 15*mm)
    canvas.setFont("Helvetica",8); canvas.setFillColor(NAVY)
    canvas.drawString(18*mm,10*mm,"AI-Based Turbofan Health Monitoring | Educational prototype")
    canvas.drawRightString(w-18*mm,10*mm,f"{doc.page}"); canvas.restoreState()

def P(text, style="BodyText"): return Paragraph(text, styles[style])
def table(data, widths=None):
    t=Table([[P(str(c),"Smallx") for c in row] for row in data], colWidths=widths, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),NAVY),("TEXTCOLOR",(0,0),(-1,0),colors.white),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#EEF4F7")]),
        ("GRID",(0,0),(-1,-1),0.35,colors.HexColor("#B8C7D1")),("VALIGN",(0,0),(-1,-1),"TOP"),
        ("LEFTPADDING",(0,0),(-1,-1),6),("RIGHTPADDING",(0,0),(-1,-1),6),
        ("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5)])); return t

def architecture_image(path):
    fig,ax=plt.subplots(figsize=(10,3.1)); ax.axis("off")
    boxes=[("NASA files",.03), ("Validate +\nlabel RUL",.21), ("Trailing-window\nfeatures",.40), ("Engine-wise\nvalidation",.60), ("Saved model +\ntest evaluation",.79)]
    for label,x in boxes:
        ax.text(x+.075,.56,label,ha="center",va="center",fontsize=9,color="#17324D",
            bbox=dict(boxstyle="round,pad=.65",fc="#EAF4F6",ec="#167D8D",lw=1.4),transform=ax.transAxes)
    for i in range(len(boxes)-1): ax.annotate("",xy=(boxes[i+1][1]+.01,.56),xytext=(boxes[i][1]+.145,.56),xycoords="axes fraction",arrowprops=dict(arrowstyle="->",lw=1.5,color="#167D8D"))
    ax.text(.5,.13,"DSP trends and FFT | Isolation Forest screening | Streamlit dashboard",ha="center",fontsize=9,color="#17324D",transform=ax.transAxes)
    fig.tight_layout(); fig.savefig(path,dpi=180,bbox_inches="tight"); plt.close(fig)

def report_story():
    story=[Spacer(1,22*mm),P("AI-Based Aircraft Turbofan Engine Health Monitoring and Predictive Maintenance System","Title2"),
        P("Using Digital Signal Processing and Machine Learning","Heading2"),Spacer(1,12*mm),
        P("B.Tech Electronics and Communication Engineering Project Report","Heading2"),Spacer(1,7*mm),
        P("Student: ____________________  |  Institution: ____________________  |  Academic year: __________","BodyText"),Spacer(1,12*mm),
        P("Dataset: NASA C-MAPSS simulated turbofan benchmark. Intended for education and research only; not for operational aircraft maintenance.","Smallx"),PageBreak()]
    sections=[
      ("Abstract","This project implements an end-to-end software demonstration for turbofan health monitoring using the NASA C-MAPSS simulated degradation benchmark. It combines data integrity checks, remaining useful life (RUL) labeling, cycle-trend signal processing, trailing-window statistics, engine-wise model validation, test-engine prediction, exploratory anomaly detection, and a Streamlit dashboard. The implementation compares Linear Regression and Random Forest using MAE and RMSE. No numerical performance result is stated here unless generated locally from the official dataset; the current report records results as pending when those outputs do not exist."),
      ("1. Introduction","Aircraft propulsion health monitoring uses measurements and models to support engineering assessment. Prognostics estimates future degradation or remaining life from observed data. A student software benchmark makes signal processing and machine learning concepts accessible without physical engine hardware."),
      ("2. Problem statement","Given simulated cycle-level measurements for run-to-failure training engines and truncated unseen test engines, estimate RUL and expose trends in an understandable dashboard while preventing engine-level leakage."),
      ("3. Objectives","(1) Load and validate NASA C-MAPSS text data. (2) Compute train and test RUL correctly. (3) Demonstrate moving average, Butterworth, Savitzky-Golay, FFT and time-domain statistics. (4) Compare baseline regression and Random Forest with an engine-wise split. (5) Evaluate on the supplied test RUL labels. (6) Present findings and exploratory alerts in a dashboard."),
      ("4. Literature review","C-MAPSS originated as a model-based turbofan simulation benchmark used in prognostics research. Early PHM work describes engine degradation trajectories and prognostic modeling. Standard digital-signal-processing references establish discrete-time filtering and Fourier analysis; these are applied here to uniformly indexed operating-cycle trends. Random Forests provide a nonlinear ensemble regression baseline, while MAE and RMSE are standard error summaries."),
      ("5. Existing and proposed system","An offline manual workflow may inspect data separately from model predictions. The proposed modular workflow shares one data schema and feature generation path across training and testing. Saved artifacts separate model building from dashboard use. This improves repeatability but does not establish airworthiness or an operational maintenance process."),
      ("6. System architecture",None),
      ("7. Dataset description","Each row contains 26 values: engine identifier, cycle, three operating settings and 21 numbered sensor channels. Training trajectories end at simulated run-to-failure. Test trajectories are truncated; a separate NASA file provides one RUL value per test engine at its last recorded cycle. The project does not guess physical sensor mappings, units or components not documented by the distributed files."),
      ("8. Sensor and instrumentation theory","An instrumentation channel represents a measurement signal associated with a simulated engine state. In general, sensing, conditioning, conversion and sampling affect measured values; however, C-MAPSS channel numbers alone do not define an exact transducer, calibration or unit. Therefore plots use channel identifiers such as sensor_2 and dataset units without unsupported physical interpretation."),
      ("9. Digital signal processing theory","For a discrete sequence x[n], a moving average of length M is y[n]=(1/M) sum(i=0..M-1) x[n-i]. A Butterworth low-pass has a maximally flat passband magnitude; the normalized cutoff supplied to SciPy is relative to Nyquist. Savitzky-Golay filtering fits a local polynomial over a specified odd window. The discrete Fourier transform is X[k]=sum(n=0..N-1) x[n] exp(-j*2*pi*k*n/N), computed efficiently by FFT."),
      ("DSP sampling assumption and limitations","Rows are sampled by operating cycle. The FFT assumes equally spaced cycle-index samples; frequency is reported in cycles per operating cycle. There is no physical sampling rate in seconds, so frequency cannot be stated in Hz. Cycle trends are not raw high-frequency vibration. Forward-backward Butterworth filtering is zero-phase and offline, and uses data on both sides of a point; it is not a causal real-time filter."),
      ("10. Data preprocessing","Whitespace-separated files are loaded against an explicit ordered 26-column schema. The loader checks missing/invalid identifiers and test engine/RUL count alignment. Constant and near-constant channel summaries support exploratory sensor review. Training and test transforms share the same column naming and feature code."),
      ("11. RUL calculation","For training engine e with terminal training cycle T_e, RUL(e,t)=T_e-t. For a test engine with final observed cycle C_e and NASA terminal label R_e, row-level evaluation RUL(e,t)=R_e+(C_e-t). The model is evaluated on each test engine's final observed row. Labels are cycles, not calendar time."),
      ("12. Machine-learning methodology","Each cycle uses a trailing window (default 20 cycles) and extracts sensor mean, population standard deviation and linear slope, plus current operating settings. Features are built per engine in cycle order and never use future rows. GroupShuffleSplit divides engines into training and validation groups. Linear Regression uses standardization; Random Forest uses 250 trees and fixed random seed. The final RF is refit on all training-engine rows after validation comparison."),
      ("13. Fault detection and anomaly screening","Isolation Forest is fitted to standardized training feature vectors. A value of -1 indicates an unusual vector under this unsupervised model. There are no supervised anomaly labels, so the result must not be called fault-detection accuracy or diagnosis. Status thresholds are adjustable educational display bands, not certified aircraft maintenance limits."),
      ("14. Dashboard implementation","The Streamlit app loads saved model and processed CSVs without training. It provides engine selection, sensor trends, filter comparison, trend FFT, actual/predicted RUL, project-defined health status, and dataset inspection. Plotly supplies interactive plots. Pipeline outputs are created before dashboard launch."),
      ("15. Results and observations",None),
      ("16. Performance evaluation","MAE=mean(|y_i-yhat_i|) and RMSE=sqrt(mean((y_i-yhat_i)^2)). Both are expressed in cycles. Validation metrics refer to a held-out group of training engines; test metrics refer to official NASA test RUL. These populations must remain separately labeled. No fabricated or literature-derived score is substituted for this project's run."),
      ("17. Limitations","C-MAPSS is simulated and may not reflect real flight data. Numbered channel mappings and units are not supplied in the files used here. RUL estimates depend on the subset and modeling choices. The benchmark does not model sensor faults, interventions, uncertainty, fleet operations or certification. Project-defined thresholds are not regulatory or manufacturer limits."),
      ("18. Future scope","Add uncertainty intervals and calibration; conduct cross-subset and cross-condition robustness studies; use authoritative instrumentation metadata; compare temporal models under engine-wise validation; optimize maintenance-aware cost functions; and assess deployment constraints only with domain-owner oversight and suitable real-world validation."),
      ("19. Conclusion","The project provides a runnable and explainable ECE-oriented workflow connecting cycle-level instrumentation data, DSP, regression, anomaly screening and interactive visualization. Its reproducible split and explicit dataset limitations make it suitable as a learning portfolio project. It is not an aircraft maintenance system."),
      ("References","[1] NASA Prognostics Center of Excellence, “Turbofan Engine Degradation Simulation Data Set,” NASA Data Repository. https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/\n[2] NASA Diagnostics and Prognostics Group, PCoE Turbofan Engine Degradation Simulation, Zenodo, 2025, DOI: 10.5281/zenodo.15346912.\n[3] A. Saxena et al., “Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation,” International Conference on Prognostics and Health Management, 2008.\n[4] R. B. Randall, Vibration-based Condition Monitoring, Wiley, 2011.\n[5] SciPy Signal Processing and NumPy FFT documentation.\n[6] L. Breiman, “Random Forests,” Machine Learning, vol. 45, pp. 5-32, 2001.")]
    for title,body in sections:
        if title in ("6. System architecture", "References"): story.append(PageBreak())
        story.append(P(title,"H1x"))
        if title=="6. System architecture":
            img=OUT/"architecture.png"; architecture_image(img); story += [Image(str(img),width=170*mm,height=54*mm),P("Figure 1. Processing and presentation flow. DSP and anomaly analysis are supporting branches; dashboard status labels are educational only.","Smallx")]
        elif title=="15. Results and observations":
            pred=ROOT/"processed_data/test_FD001_predictions.csv"; metric=ROOT/"processed_data/test_metrics_FD001.csv"
            if pred.exists() and metric.exists():
                df=pd.read_csv(pred); m=pd.read_csv(metric).iloc[0]
                story += [table([["Test engines","MAE (cycles)","RMSE (cycles)"],[len(df),f"{m.MAE:.3f}",f"{m.RMSE:.3f}"]]),Spacer(1,5*mm)]
                fig,ax=plt.subplots(figsize=(6,4)); ax.scatter(df.actual_rul,df.predicted_rul,alpha=.7); hi=max(df.actual_rul.max(),df.predicted_rul.max()); ax.plot([0,hi],[0,hi],'--',color='black'); ax.set(xlabel="NASA actual RUL (cycles)",ylabel="Predicted RUL (cycles)",title="FD001 terminal test-engine RUL"); fig.tight_layout(); chart=OUT/"actual_vs_predicted.png"; fig.savefig(chart,dpi=180); plt.close(fig); story += [Image(str(chart),width=145*mm,height=96*mm),P("Figure 2. Locally generated test output from processed_data/test_FD001_predictions.csv.","Smallx")]
                sensor_file=ROOT/"processed_data/test_FD001_labeled.csv"
                if sensor_file.exists():
                    trace=pd.read_csv(sensor_file); eid=int(df.engine_id.iloc[0]); trace=trace[trace.engine_id==eid].sort_values("cycle")
                    if len(trace):
                        fig,ax=plt.subplots(figsize=(6,3)); ax.plot(trace.cycle,trace.sensor_2,color="#167D8D"); ax.set(xlabel="Operating cycle",ylabel="sensor_2 value",title=f"Test engine {eid}: sensor_2 cycle trend"); fig.tight_layout(); trend=OUT/"sensor_trend.png"; fig.savefig(trend,dpi=180); plt.close(fig)
                        story += [Image(str(trend),width=145*mm,height=72*mm),P(f"Figure 3. Actual processed NASA test trace for engine {eid}; sensor identity remains the distributed channel number.","Smallx")]
                val_file=ROOT/"processed_data/validation_metrics_FD001.csv"
                if val_file.exists():
                    val=pd.read_csv(val_file); story += [Spacer(1,4*mm),P("Engine-disjoint training validation (separate from the official test set):","Smallx"),table([list(val.columns)]+val.round(3).astype(str).values.tolist())]
            else: story.append(P("RESULTS PENDING: the official NASA dataset has not been processed in this project folder. No experimental scores or output plots are claimed. Run the documented pipeline; regenerate this report to insert actual test metrics and graph.","BodyText"))
        elif title=="References":
            for line in body.split("\n"): story.append(P(line.replace("&","&amp;"),"Smallx")); story.append(Spacer(1,3))
        else:
            for para in body.split("\n"):
                story.append(P(para.replace("&","&amp;"),"BodyText")); story.append(Spacer(1,4))
    return story

def make_report():
    doc=SimpleDocTemplate(str(OUT/"ECE_Project_Report.pdf"),pagesize=A4,rightMargin=20*mm,leftMargin=20*mm,topMargin=18*mm,bottomMargin=20*mm,title="Turbofan Health Monitoring Project Report")
    doc.build(report_story(),onFirstPage=footer,onLaterPages=footer)

def make_interview():
    md=(ROOT/"documentation/interview_preparation.md").read_text(encoding="utf-8")
    story=[Spacer(1,8*mm),P("Interview Preparation Handbook","Title2")]
    for raw in md.splitlines():
        line=raw.strip()
        if not line or line.startswith("# Interview preparation"): continue
        if line.startswith("## "): story += [Spacer(1,3*mm),P(line[3:],"H1x")]
        elif line[:1].isdigit() and ". **" in line:
            match=re.match(r"(\d+)\. \*\*(.+?)\*\*\s*(.*)",line)
            if match:
                number,question,answer=match.groups()
                story.append(P(f"<b>{number}. {question.replace('&','&amp;')}</b> {answer.replace('&','&amp;')}","Qx"))
        elif line.startswith("- **"):
            story.append(P("- "+line[2:].replace("**","").replace("&","&amp;"),"Qx"))
        else: story.append(P(line.replace("&","&amp;"),"BodyText")); story.append(Spacer(1,4))
    doc=SimpleDocTemplate(str(OUT/"Interview_Preparation.pdf"),pagesize=A4,rightMargin=19*mm,leftMargin=19*mm,topMargin=17*mm,bottomMargin=20*mm,title="Project Interview Preparation")
    doc.build(story,onFirstPage=footer,onLaterPages=footer)

if __name__=="__main__":
    make_report(); make_interview(); print("Generated reports/ECE_Project_Report.pdf and reports/Interview_Preparation.pdf")
