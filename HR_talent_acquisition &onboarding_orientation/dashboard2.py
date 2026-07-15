import os
import math
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import requests
DATA_DIR = "datasets"
FLASK_HOST = "http://127.0.0.1:5000"
st.set_page_config(layout="wide", page_title="HR Analytics Dashboard - v5")
st.title("📊 HR Analytics Dashboard")
datasets_info = {
    "Applicant_Tracking_Metrics": {
        "file": "Applicant_Tracking_Metrics.csv",
        "targets": ["Funnel_Stage_Conversion", "Interview_Result", "Application_Status"],
        "kpis": ["Total Applications", "Processed Applications", "Funnel Drop (%)", "Avg Days to Interview", "Avg Funnel Conversion"]},
    "Cost_Per_Hire_Analysis": {
        "file": "Cost_Per_Hire_Analysis.csv",
        "targets": ["Total_Cost_Per_Hire", "Recruitment_ROI"],
        "kpis": ["Avg Cost Per Hire", "Max Cost Per Hire", "Min Cost Per Hire", "Avg ROI", "Total Cost"]},
    "Offer_Acceptance_Rate": {
        "file": "Offer_Acceptance_Rate.csv",
        "targets": ["Time_to_Offer_Response", "Offer_Acceptance_Flag"],
        "kpis": ["Total Offers", "Accepted Offers", "Acceptance Rate (%)", "Avg Response Time", "Max Response Time"]},
    "Resume_Screening_Automation": {
        "file": "Resume_Screening_Automation.csv",
        "targets": ["Resume_Score", "Shortlisted_Flag"],
        "kpis": ["Total Resumes", "Shortlisted Count", "Shortlist Rate (%)", "Avg Resume Score", "Max Resume Score"]},
    "Time_to_Hire_Analysis": {
        "file": "Time_to_Hire_Analysis.csv",
        "targets": ["Time_to_Hire", "Time_to_Fill"],
        "kpis": ["Avg Time to Hire", "Avg Time to Fill", "Max Time to Hire", "Min Time to Hire", "Open Positions"] },
    "Compliance_Training_Completion": {
        "file": "Compliance_Training_Completion.csv",
        "targets": ["Completion_Rate", "Completion_Status"],
        "kpis": ["Total Assigned", "Completed Trainings", "Completion Rate (%)", "Avg Duration", "Pending Trainings"]},
    "First_90_Day_Attrition_Tracking": {
        "file": "First_90_Day_Attrition_Tracking.csv",
        "targets": ["Attrition_within_90Days", "Attrition_Flag"],
        "kpis": ["Total Employees", "Attrition Count", "Attrition Rate (%)", "Avg Tenure Days", "Early Attrition Count"]},
    "New_Hire_Completion_Rates": {
        "file": "New_Hire_Completion_Rates.csv",
        "targets": ["Overall_Completion_Rate"],
        "kpis": ["Total New Hires", "Avg Completion Rate (%)", "Max Completion Rate", "Min Completion Rate", "Incomplete Count"]},
    "Onboarding_Satisfaction_Index": {
        "file": "Onboarding_Satisfaction_Index.csv",
        "targets": ["Satisfaction_Score", "Onboarding_Satisfaction_Index"],
        "kpis": ["Avg Satisfaction", "Max Score", "Min Score", "Survey Count", "Dept Coverage"]},
    "Time_to_Productivity_Analysis": {
        "file": "Time_to_Productivity_Analysis.csv",
        "targets": ["Time_to_Productivity", "Productivity_vs_Cost_Index"],
        "kpis": ["Avg Time to Productivity", "Max Productivity Index", "Min Productivity Index", "Total Employees", "Avg Cost Index"]}}
def safe_read_csv(path):
    try:
        return pd.read_csv(path)
    except Exception as e:
        st.error(f"Failed loading {path}: {e}")
        return pd.DataFrame()
def clean_numeric_like(df):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object:
            s = df[c].astype(str).str.strip()
            s = s.replace({"": None, "nan": None, "None": None})
            if s.str.contains("%").any():
                tmp = s.str.replace("%", "", regex=False).str.replace(",", "", regex=False)
                coerced = pd.to_numeric(tmp, errors="coerce")
                if coerced.notna().sum() > 0:
                    df[c] = coerced
                    continue
            tmp2 = s.str.replace(",", "", regex=False)
            coerced2 = pd.to_numeric(tmp2, errors="coerce")
            if coerced2.notna().sum() > 0:
                df[c] = coerced2
    return df
def collapse_top(series, top_k=8):
    if series.dtype == object or series.dtype.name == "category":
        top = series.value_counts().nlargest(top_k).index.tolist()
        return series.where(series.isin(top), other="Other")
    return series
def kpi_card(col, title, subtitle=None, bg="#B5EAEA"):
    col.markdown(
        f"<div style='background:{bg};padding:14px;border-radius:8px;border:2px solid black;text-align:center;'>"
        f"<div style='font-size:12px;color:#333'>{title}</div>"
        f"<div style='font-size:18px;font-weight:700;margin-top:6px'>{subtitle}</div>"
        f"</div>", unsafe_allow_html=True)
def compute_kpi(kpi_name, df, target_col):
    """
    Robust KPI computation with explicit handling for acceptance-like KPIs.
    Returns a display string (percent, numeric, 'N/A', or counts).
    """
    name = (kpi_name or "").strip().lower()
    def is_accepted_val(x):
        if pd.isna(x):
            return False
        if isinstance(x, (int, np.integer, float, np.floating)):
            try:
                return float(x) > 0  # treat >0 as accepted
            except:
                return False
        s = str(x).strip().lower()
        return s in {"accepted", "accept", "yes", "y", "true", "1", "offer accepted", "accepted_offer", "acceptedoffer", "accepted_yes", "accepted_flag"}
    try:
        if "accept" in name or "acceptance" in name:
            offer_cands = [c for c in df.columns if any(tok in c.lower() for tok in
                                                       ["offer_accept", "offer_status", "accept", "accepted", "offer_flag", "offer_result", "offer_acceptance", "acceptance"])]
            if not offer_cands:
                offer_cands = [c for c in df.columns if any(tok in c.lower() for tok in ["status", "flag", "result", "outcome"])]
            for c in offer_cands:
                col = df[c].dropna()
                if col.empty:
                    continue
                if np.issubdtype(col.dtype, np.number):
                    accepted = (col.astype(float) > 0).sum()
                    total = len(col)
                    if total > 0:
                        return f"{round(100.0 * accepted / total, 2):.2f}%"
                else:
                    accepted_count = col.apply(lambda v: is_accepted_val(v)).sum()
                    total = len(col)
                    if total > 0:
                        return f"{round(100.0 * accepted_count / total, 2):.2f}%"

        if "%" in kpi_name or "rate" in name or "percent" in name:
            cand = [c for c in df.columns if any(tok in c.lower() for tok in ["rate", "percent", "completion", "acceptance", "accept"])]
            if cand:
                c = cand[0]
                meanv = df[c].dropna().mean()
                if meanv is None or (isinstance(meanv, float) and math.isnan(meanv)):
                    return "N/A"
                if 0 <= meanv <= 1:
                    return f"{round(100*meanv,2):.2f}%"
                return f"{round(meanv,2)}"
            if target_col and target_col in df.columns and not np.issubdtype(df[target_col].dtype, np.number):
                vc = df[target_col].value_counts(normalize=True)
                if not vc.empty:
                    return f"{round(100*vc.iloc[0],2):.2f}%"
            total = len(df)
            nonnull = df.notna().all(axis=1).sum()
            return f"{round(100 * nonnull/total,2):.2f}%"
        if "avg" in name or "mean" in name:
            words = [w for w in name.replace("(", " ").replace(")", " ").split() if w.isalpha()]
            numeric_candidates = df.select_dtypes(include=np.number).columns.tolist()
            for w in words:
                for c in numeric_candidates:
                    if w in c.lower():
                        meanv = df[c].dropna().mean()
                        return f"{round(meanv,2)}"
            if target_col and target_col in df.columns and np.issubdtype(df[target_col].dtype, np.number):
                return f"{round(df[target_col].dropna().mean(),2)}"
            if numeric_candidates:
                return f"{round(df[numeric_candidates[0]].dropna().mean(),2)}"
            return "N/A"
        if "max" in name or "min" in name:
            numeric_candidates = df.select_dtypes(include=np.number).columns.tolist()
            if numeric_candidates:
                if "max" in name:
                    return f"{round(df[numeric_candidates[0]].max(),2)}"
                else:
                    return f"{round(df[numeric_candidates[0]].min(),2)}"
        if kpi_name in df.columns:
            c = kpi_name
            if np.issubdtype(df[c].dtype, np.number):
                return f"{round(df[c].dropna().mean(),2)}"
            else:
                return f"{df[c].nunique():,} unique"
        if target_col and target_col in df.columns:
            return f"{df[target_col].notna().sum():,}"
    except Exception:
        return "N/A"
    return "N/A"
def summarize_predictions(preds):
    """Return a human-friendly summary:
       - if numeric: mean (rounded)
       - if non-numeric: (mode, percent)
       - if empty: 'N/A'
    """
    if not preds:
        return "N/A"
    try:
        arr = np.array(preds, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return "N/A"
        return round(float(np.nanmean(arr)), 6)
    except Exception:
        s = pd.Series(preds)
        if s.empty:
            return "N/A"
        mode = s.mode()
        if mode.empty:
            return "N/A"
        m = mode.iloc[0]
        prop = (s == m).mean()
        return f"{m} ({round(100*prop,2)}%)"
dataset_keys = list(datasets_info.keys())
if not dataset_keys:
    st.error("No datasets configured.")
    st.stop()
dataset_choice = st.selectbox("Select dataset", options=dataset_keys, index=0)
info = datasets_info[dataset_choice]
csv_path = os.path.join(DATA_DIR, info["file"])
if not os.path.exists(csv_path):
    st.warning(f"CSV not found: {csv_path}")
    st.stop()
raw = safe_read_csv(csv_path)
if raw.empty:
    st.warning("CSV loads but has no rows.")
    st.stop()
raw = raw.applymap(lambda x: x.strip() if isinstance(x, str) else x)
df = clean_numeric_like(raw)
df_plot = df.fillna(0)
exclude_id_cols = [c for c in df_plot.columns if c.lower().endswith("id") or c.lower().startswith("id") or "_id" in c.lower()]
dept_col = None
for cand in ["Department", "department", "Dept", "dept", "Team", "team", "Business_Unit"]:
    if cand in df_plot.columns:
        dept_col = cand
        break
numeric_targets = [t for t in info.get("targets", []) if t in df_plot.columns and np.issubdtype(df_plot[t].dtype, np.number)]
categorical_targets = [t for t in info.get("targets", []) if t in df_plot.columns and not np.issubdtype(df_plot[t].dtype, np.number)]
if numeric_targets:
    target_col = numeric_targets[0]
    target_type = "regression"
elif categorical_targets:
    target_col = categorical_targets[0]
    target_type = "classification"
else:
    numeric_cols = [c for c in df_plot.select_dtypes(include=np.number).columns if c not in exclude_id_cols]
    target_col = max(numeric_cols, key=lambda c: df_plot[c].var() if not df_plot[c].isna().all() else -1) if numeric_cols else None
    target_type = "regression" if target_col else None
st.markdown(f"**Dataset:** {dataset_choice} • rows: {len(df_plot):,} • auto-target: **{target_col}** ({target_type})")
st.subheader("📈 Key Performance Indicators")
kpi_cols = st.columns(5)
kpi_hints = info.get("kpis", [])
display_kpis = (kpi_hints + [""]*5)[:5]
for i, kpi_name in enumerate(display_kpis):
    if not kpi_name:
        kpi_card(kpi_cols[i], "", subtitle="", bg="#FFFFFF")
        continue
    val = compute_kpi(kpi_name, df, target_col)
    kpi_card(kpi_cols[i], kpi_name, subtitle=val, bg=["#F6BDC0","#B5EAEA","#FFE0AC","#C1E1C1","#D7BDE2"][i%5])
st.subheader("🔍 Exploratory Data Analysis (department-wise when possible)")
eda_top_left, eda_top_right = st.columns([1,1])
eda_bot_left, eda_bot_right = st.columns([1,1])
def plot_hist(container, data, col, nbins=25, title=None):
    fig = px.histogram(data, x=col, nbins=nbins, title=title or f"{col} distribution")
    fig.update_traces(marker_line_color='black', marker_line_width=1.5)
    fig.update_layout(plot_bgcolor='white', paper_bgcolor='white')
    container.plotly_chart(fig, use_container_width=True)
def plot_bar_container(container, series, title=None):
    counts = series.value_counts().reset_index()
    counts.columns = [series.name, "count"]
    fig = px.bar(counts, x=series.name, y="count", color=series.name, title=title or f"{series.name} counts")
    fig.update_traces(marker_line_color='black', marker_line_width=1.5)
    fig.update_layout(plot_bgcolor='white', paper_bgcolor='white')
    container.plotly_chart(fig, use_container_width=True)
if dept_col:
    plot_bar_container(eda_top_left, collapse_top(df_plot[dept_col]), title=f"{dept_col} (top groups)")
else:
    cats = [c for c in df_plot.select_dtypes(include="object").columns if c not in exclude_id_cols]
    if cats:
        plot_bar_container(eda_top_left, collapse_top(df_plot[cats[0]]), title=f"{cats[0]} (top groups)")
    else:
        eda_top_left.info("No categorical column for bar chart")
if dept_col and target_col:
    if np.issubdtype(df_plot[target_col].dtype, np.number):
        dept_mean = df_plot.groupby(dept_col)[target_col].mean().reset_index()
        fig = px.bar(dept_mean, x=dept_col, y=target_col, color=dept_col, title=f"{target_col} (avg) by {dept_col}")
        fig.update_traces(marker_line_color='black', marker_line_width=1.5)
        eda_top_right.plotly_chart(fig, use_container_width=True)
    else:
        stacked = df_plot.groupby([dept_col, target_col]).size().reset_index(name="count")
        fig = px.bar(stacked, x=dept_col, y="count", color=target_col, title=f"{target_col} by {dept_col} (stacked)")
        fig.update_traces(marker_line_color='black', marker_line_width=1.0)
        eda_top_right.plotly_chart(fig, use_container_width=True)
else:
    nums = [c for c in df_plot.select_dtypes(include=np.number).columns if c not in exclude_id_cols]
    if nums:
        plot_hist(eda_top_right, df_plot, nums[0], nbins=25, title=f"{nums[0]} distribution")
    else:
        eda_top_right.info("No data for dept-target panel")
numeric_cols = [c for c in df_plot.select_dtypes(include=np.number).columns if c not in exclude_id_cols]
if len(numeric_cols) >= 2:
    if target_col and np.issubdtype(df_plot[target_col].dtype, np.number) and target_col in numeric_cols:
        xcol = [c for c in numeric_cols if c != target_col][0]
        ycol = target_col
    else:
        xcol, ycol = numeric_cols[0], numeric_cols[1]
    fig = px.scatter(df_plot, x=xcol, y=ycol, color=collapse_top(df_plot[dept_col]) if dept_col else None, title=f"{xcol} vs {ycol}")
    fig.update_traces(marker_line_color='black', marker_line_width=1)
    eda_bot_left.plotly_chart(fig, use_container_width=True)
else:
    eda_bot_left.info("Not enough numeric columns for scatter")
if len(numeric_cols) >= 2:
    corr = df_plot[numeric_cols].corr()
    fig = px.imshow(corr, text_auto=True, title="Correlation Heatmap", color_continuous_scale="RdBu_r")
    eda_bot_right.plotly_chart(fig, use_container_width=True)
else:
    eda_bot_right.info("Not enough numeric columns for correlation")
st.subheader("🧠 ML & DL Prediction Summary (Averages)")
df_for_api = df.copy()
for c in df_for_api.columns:
    if df_for_api[c].dtype == object:
        s = df_for_api[c].astype(str)
        if s.str.contains("%").any():
            try:
                df_for_api[c] = s.str.replace("%", "", regex=False).str.replace(",", "", regex=False).astype(float)
            except:
                pass
records = []
for r in df_for_api.to_dict(orient="records"):
    rec = {}
    for k, v in r.items():
        if isinstance(v, (np.integer,)):
            rec[k] = int(v)
        elif isinstance(v, (np.floating,)):
            rec[k] = float(v) if math.isfinite(v) else None
        elif pd.isna(v):
            rec[k] = None
        else:
            rec[k] = v
    records.append(rec)
ml_pred, dl_pred = [], []
api_ok = False
api_error_msg = ""
try:
    resp = requests.post(f"{FLASK_HOST}/predict/{dataset_choice}", json=records, timeout=25)
    resp.raise_for_status()
    data = resp.json()
    ml_pred = data.get("ml_prediction", []) or []
    dl_pred = data.get("dl_prediction", []) or []
    api_ok = True
except Exception as e:
    api_ok = False
    api_error_msg = str(e)
    st.warning(f"Could not fetch predictions from Flask API (using safe fallbacks): {api_error_msg}")
    # fallback
    if target_col and np.issubdtype(df_plot[target_col].dtype, np.number):
        meanv = df_plot[target_col].dropna().mean() if not df_plot[target_col].dropna().empty else 0.0
        medianv = df_plot[target_col].dropna().median() if not df_plot[target_col].dropna().empty else meanv
        ml_pred = [float(meanv)] * len(df_plot)
        dl_pred = [float(medianv)] * len(df_plot)
    elif target_col and not np.issubdtype(df_plot[target_col].dtype, np.number):
        mode_series = df_plot[target_col].dropna()
        if not mode_series.empty:
            m = mode_series.mode().iloc[0]
            ml_pred = [m] * len(df_plot)
            dl_pred = [m] * len(df_plot)
        else:
            ml_pred = []
            dl_pred = []
    else:
        ml_pred = [0] * len(df_plot)
        dl_pred = [0] * len(df_plot)
def avg_or_mode_summary(preds):
    if not preds:
        return "N/A"
    try:
        arr = np.array(preds, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return "N/A"
        return round(float(np.nanmean(arr)), 6)
    except Exception:
        s = pd.Series(preds)
        if s.empty:
            return "N/A"
        mode = s.mode()
        if mode.empty:
            return "N/A"
        m = mode.iloc[0]
        prop = (s == m).mean()
        return f"{m} ({round(100*prop,2)}%)"
ml_summary = avg_or_mode_summary(ml_pred)
dl_summary = avg_or_mode_summary(dl_pred)
col_a, col_b = st.columns(2)
kpi_card(col_a, "ML Avg Prediction", subtitle=ml_summary, bg="#C1E1C1")
kpi_card(col_b, "DL Avg Prediction", subtitle=dl_summary, bg="#FFD580")
if not api_ok:
    st.info("Note: Flask predict API failed; displayed averages are baseline fallbacks (mean/median or mode). Check server logs to fix real predictions.")
if target_col and np.issubdtype(df_plot[target_col].dtype, np.number) and ml_pred and dl_pred:
    st.subheader("📉 Actual vs Predicted")
    n = min(len(ml_pred), len(dl_pred), len(df_plot))
    y_true = df_plot[target_col].values[:n]
    try:
        ml_arr = np.array(ml_pred, dtype=float)[:n]
        dl_arr = np.array(dl_pred, dtype=float)[:n]
        c1, c2 = st.columns(2)
        fig_ml = go.Figure()
        fig_ml.add_trace(go.Scatter(y=y_true, mode='lines', name='Actual', line=dict(color='black')))
        fig_ml.add_trace(go.Scatter(y=ml_arr, mode='lines', name='ML Predicted', line=dict(color='royalblue')))
        fig_ml.update_layout(title=f"ML: Actual vs Predicted ({target_col})", plot_bgcolor='white', paper_bgcolor='white')
        c1.plotly_chart(fig_ml, use_container_width=True)
        fig_dl = go.Figure()
        fig_dl.add_trace(go.Scatter(y=y_true, mode='lines', name='Actual', line=dict(color='black')))
        fig_dl.add_trace(go.Scatter(y=dl_arr, mode='lines', name='DL Predicted', line=dict(color='firebrick')))
        fig_dl.update_layout(title=f"DL: Actual vs Predicted ({target_col})", plot_bgcolor='white', paper_bgcolor='white')
        c2.plotly_chart(fig_dl, use_container_width=True)
    except Exception as e:
        st.error(f"Could not render Actual vs Predicted: {e}")
else:
    st.info("Actual vs Predicted requires a numeric target and returned predictions (fallbacks used if API failed).")