import os
import json
import hashlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sqlalchemy import create_engine, text
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# -------------------------------------------------------------------
# Crowdfunding Donation Fraud Detection System
# New professional version | Streamlit + Scikit-learn + SQLAlchemy
# -------------------------------------------------------------------

st.set_page_config(
    page_title="CrowdGuard | Donation Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #f4f7fb; }
    [data-testid="stSidebar"] { background: #101c33; }
    [data-testid="stSidebar"] * { color: #edf3ff !important; }
    .brand {font-family:'Manrope',sans-serif;font-size:25px;font-weight:800;color:#ffffff;padding:8px 0 2px;}
    .brand-sub {font-size:11px;letter-spacing:2px;color:#9eb2d3;margin-bottom:25px;}
    .page-title {font-family:'Manrope',sans-serif;font-size:29px;font-weight:800;color:#14213d;margin:2px 0 3px;}
    .page-sub {color:#66758c;font-size:14px;margin-bottom:20px;}
    .metric-card {background:#ffffff;border:1px solid #e5ebf3;border-radius:14px;padding:18px 18px 15px;box-shadow:0 3px 12px rgba(25,45,80,.04);}
    .metric-label {font-size:12px;color:#718096;font-weight:600;text-transform:uppercase;letter-spacing:.7px;}
    .metric-value {font-family:'Manrope',sans-serif;font-size:27px;color:#14213d;font-weight:800;margin-top:7px;}
    .metric-note {font-size:11px;color:#7c8ba1;margin-top:3px;}
    .panel {background:white;border:1px solid #e5ebf3;border-radius:14px;padding:18px;margin-bottom:14px;}
    .pill {display:inline-block;padding:5px 10px;border-radius:20px;font-size:11px;font-weight:700;}
    .pill-green {background:#e4f7ed;color:#147d49;}
    .pill-orange {background:#fff1dc;color:#a85d00;}
    .pill-red {background:#ffe6e6;color:#b42318;}
    div.stButton > button {border-radius:9px;font-weight:700;min-height:42px;}
    .stTabs [data-baseweb="tab-list"] {gap:8px;}
    .stTabs [data-baseweb="tab"] {background:white;border-radius:8px 8px 0 0;padding:10px 16px;}
    footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

# Database: SQLite is the default; DATABASE_URL can point to PostgreSQL.
@st.cache_resource
def get_engine():
    db_url = os.getenv("DATABASE_URL", "")
    if not db_url:
        try:
            db_url = st.secrets.get("DATABASE_URL", "")
        except Exception:
            db_url = ""
    if not db_url:
        db_url = "sqlite:///crowdguard_history.db"
    if db_url.startswith("postgres://"):
        db_url = db_url.replace("postgres://", "postgresql://", 1)
    connect_args = {"check_same_thread": False} if db_url.startswith("sqlite") else {}
    return create_engine(db_url, pool_pre_ping=True, connect_args=connect_args)

def init_database():
    engine = get_engine()
    id_definition = "BIGSERIAL PRIMARY KEY" if engine.dialect.name == "postgresql" else "INTEGER PRIMARY KEY AUTOINCREMENT"
    with engine.begin() as conn:
        conn.execute(text(f"""
            CREATE TABLE IF NOT EXISTS analysis_history (
                id {id_definition},
                created_at TEXT NOT NULL,
                filename TEXT,
                total_records INTEGER,
                suspicious_records INTEGER,
                suspicious_rate REAL,
                model_name TEXT,
                results_json TEXT
            )
        """))

def save_history(filename, result_df, model_name):
    init_database()
    suspicious = int((result_df["risk_level"] == "High").sum())
    payload = result_df.head(500).to_json(orient="records", date_format="iso")
    with get_engine().begin() as conn:
        conn.execute(text("""
            INSERT INTO analysis_history
            (created_at, filename, total_records, suspicious_records, suspicious_rate, model_name, results_json)
            VALUES (:created_at, :filename, :total, :suspicious, :rate, :model, :results)
        """), {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "filename": filename,
            "total": int(len(result_df)),
            "suspicious": suspicious,
            "rate": round((suspicious / len(result_df) * 100) if len(result_df) else 0, 2),
            "model": model_name,
            "results": payload,
        })

def load_history():
    init_database()
    with get_engine().connect() as conn:
        return pd.read_sql(text("SELECT id, created_at, filename, total_records, suspicious_records, suspicious_rate, model_name FROM analysis_history ORDER BY id DESC LIMIT 100"), conn)

def money(value):
    return f"₦{value:,.2f}" if pd.notna(value) else "—"

def make_demo_data(n=500, seed=42):
    rng = np.random.default_rng(seed)
    amounts = rng.lognormal(mean=8.2, sigma=0.8, size=n)
    ages = rng.integers(1, 900, n)
    campaigns = rng.integers(1, 80, n)
    hours = rng.integers(0, 24, n)
    repeat = rng.integers(0, 8, n)
    data = pd.DataFrame({
        "donation_id": [f"DON-{10001+i}" for i in range(n)],
        "amount": np.round(amounts, 2),
        "donor_age_days": ages,
        "campaign_id": [f"CMP-{x:03d}" for x in campaigns],
        "donation_hour": hours,
        "previous_donations": repeat,
    })
    # Synthetic labels are only for demonstrating supervised learning.
    risk_probability = (
        (data["amount"] > data["amount"].quantile(.985)).astype(float) * .45
        + (data["donor_age_days"] < 5).astype(float) * .20
        + (data["donation_hour"].isin([0, 1, 2, 3])).astype(float) * .10
        + (data["previous_donations"] == 0).astype(float) * .10
    )
    data["fraud_label"] = (rng.random(n) < risk_probability).astype(int)
    return data

def prepare_features(df):
    work = df.copy()
    numeric = work.select_dtypes(include=[np.number]).columns.tolist()
    numeric = [c for c in numeric if c.lower() not in {
        "fraud_label", "is_fraud", "label", "target", "risk_level",
        "anomaly", "is_anomaly", "fraud"
    }]
    if not numeric:
        raise ValueError("Your dataset needs at least one numeric column, such as amount or donor_age_days.")
    features = work[numeric].replace([np.inf, -np.inf], np.nan)
    features = features.dropna(axis=1, how="all")
    if features.shape[1] == 0:
        raise ValueError("No usable numeric columns were found.")
    return features, list(features.columns)

def detect_anomalies(df, contamination=0.05):
    features, columns = prepare_features(df)
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    x = pipeline.fit_transform(features)
    # Isolation Forest identifies records that differ from normal patterns.
    iso = IsolationForest(
        n_estimators=250,
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    iso_pred = iso.fit_predict(x)
    iso_score = -iso.score_samples(x)
    # LOF provides a second, independent view of local unusual behaviour.
    if len(df) >= 10:
        neighbors = min(20, len(df) - 1)
        lof = LocalOutlierFactor(n_neighbors=neighbors, contamination=contamination)
        lof_pred = lof.fit_predict(x)
        lof_score = -lof.negative_outlier_factor_
        lof_flag = (lof_pred == -1).astype(int)
        lof_norm = (lof_score - lof_score.min()) / (np.ptp(lof_score) + 1e-9)
    else:
        lof_flag = np.zeros(len(df), dtype=int)
        lof_norm = np.zeros(len(df))
    iso_flag = (iso_pred == -1).astype(int)
    iso_norm = (iso_score - iso_score.min()) / (np.ptp(iso_score) + 1e-9)
    vote = iso_flag + lof_flag
    combined_score = ((iso_norm + lof_norm) / 2) * 100
    # Risk uses both model agreement and relative anomaly score.
    high = (vote == 2) | ((vote >= 1) & (combined_score >= 65))
    medium = (~high) & ((vote >= 1) | (combined_score >= 45))
    result = df.copy()
    result["anomaly_score"] = np.round(combined_score, 1)
    result["model_votes"] = vote
    result["risk_level"] = np.select([high, medium], ["High", "Medium"], default="Low")
    result["is_suspicious"] = (result["risk_level"] != "Low")
    reasons = []
    for i in range(len(result)):
        row_reasons = []
        for col in columns:
            series = features[col]
            val = features.iloc[i][col]
            if pd.notna(val) and series.std() > 0:
                z = abs((val - series.mean()) / (series.std() + 1e-9))
                if z >= 3:
                    row_reasons.append(f"{col} is unusually far from the dataset average")
        if vote[i] == 2:
            row_reasons.append("both anomaly models flagged this record")
        elif vote[i] == 1:
            row_reasons.append("one anomaly model flagged this record")
        if not row_reasons:
            row_reasons.append("no strong unusual pattern detected")
        reasons.append("; ".join(row_reasons[:3]))
    result["explanation"] = reasons
    return result, columns

def train_supervised_if_possible(df):
    label_col = next((c for c in df.columns if c.lower() in
                      ["fraud_label", "is_fraud", "label", "target", "fraud"]), None)
    if not label_col:
        return None, "No fraud-label column found. Supervised model training was skipped."
    y = pd.to_numeric(df[label_col], errors="coerce")
    valid = y.notna()
    data = df.loc[valid].copy()
    y = y.loc[valid].astype(int)
    if y.nunique() < 2 or len(y) < 20:
        return None, "The label column needs at least 20 usable rows and two classes (for example 0 = normal, 1 = fraud)."
    x_df, _ = prepare_features(data.drop(columns=[label_col]))
    if len(x_df) != len(y):
        return None, "Could not align labelled records with numeric features."
    x_train, x_test, y_train, y_test = train_test_split(
        x_df, y, test_size=0.25, random_state=42, stratify=y
    )
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("forest", RandomForestClassifier(
            n_estimators=250, class_weight="balanced", random_state=42
        )),
    ])
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "report": classification_report(y_test, predictions, zero_division=0),
        "matrix": confusion_matrix(y_test, predictions).tolist(),
        "features": list(x_df.columns),
    }
    return (model, metrics), "Supervised Random Forest trained using the dataset's existing labels."

def set_page_title(title, subtitle):
    st.markdown(f'<div class="page-title">{title}</div><div class="page-sub">{subtitle}</div>', unsafe_allow_html=True)

def metric_card(label, value, note=""):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True
    )

def get_admin_status():
    try:
        username = st.secrets.get("ADMIN_USERNAME", "")
        password = st.secrets.get("ADMIN_PASSWORD", "")
    except Exception:
        username, password = "", ""
    return username, password

# Sidebar / navigation
with st.sidebar:
    st.markdown('<div class="brand">🛡️ CrowdGuard</div><div class="brand-sub">DONATION INTELLIGENCE</div>', unsafe_allow_html=True)
    page = st.radio(
        "NAVIGATION",
        ["Overview", "Analyse Donations", "Dataset Explorer", "Model Lab", "History", "About"],
        label_visibility="visible",
    )
    st.markdown("---")
    st.caption("MACHINE LEARNING MONITORING")
    st.markdown('<span class="pill pill-green">● SYSTEM READY</span>', unsafe_allow_html=True)
    st.caption("Crowdfunding Fraud Prevention")
    st.caption("Version 2.0 • Research prototype")

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None
if "source_name" not in st.session_state:
    st.session_state.source_name = "Demo dataset"

# Load data for this session
if "source_df" not in st.session_state:
    st.session_state.source_df = make_demo_data()

df = st.session_state.source_df

# -------------------------------------------------------------------
# OVERVIEW
# -------------------------------------------------------------------
if page == "Overview":
    set_page_title("Donation Intelligence Overview", "Monitor donation activity, investigate unusual patterns and review risk signals.")
    if st.session_state.analysis_result is not None:
        result = st.session_state.analysis_result
    else:
        try:
            result, _ = detect_anomalies(df)
            st.session_state.analysis_result = result
        except Exception as exc:
            st.error(f"Could not analyse the current data: {exc}")
            result = df.copy()
            result["risk_level"] = "Low"
            result["anomaly_score"] = 0
            result["is_suspicious"] = False
    total = len(result)
    high = int((result["risk_level"] == "High").sum())
    medium = int((result["risk_level"] == "Medium").sum())
    normal = total - high - medium
    rate = (high + medium) / total * 100 if total else 0
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Total donations", f"{total:,}", "Records currently loaded")
    with c2: metric_card("High risk", f"{high:,}", "Requires priority review")
    with c3: metric_card("Medium risk", f"{medium:,}", "Needs further investigation")
    with c4: metric_card("Flagged rate", f"{rate:.1f}%", "High + medium risk")
    st.write("")
    left, right = st.columns([1.5, 1])
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("Donation risk distribution")
        counts = result["risk_level"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0).reset_index()
        counts.columns = ["Risk level", "Donations"]
        fig = px.bar(counts, x="Risk level", y="Donations", color="Risk level",
                     color_discrete_map={"Low":"#16a36a","Medium":"#f2a93b","High":"#dc5252"})
        fig.update_layout(height=310, margin=dict(l=10,r=10,t=10,b=10), plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("Risk summary")
        fig2 = px.pie(counts, names="Risk level", values="Donations", hole=.65,
                      color="Risk level", color_discrete_map={"Low":"#16a36a","Medium":"#f2a93b","High":"#dc5252"})
        fig2.update_layout(height=310, margin=dict(l=5,r=5,t=10,b=5), showlegend=True)
        st.plotly_chart(fig2, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    st.markdown("#### Latest flagged donations")
    flagged = result[result["risk_level"] != "Low"].sort_values("anomaly_score", ascending=False)
    if flagged.empty:
        st.success("No medium- or high-risk records were found in this analysis.")
    else:
        st.dataframe(flagged.head(8), use_container_width=True, hide_index=True)
    st.caption("Important: A risk flag is an investigation signal, not proof that a donor committed fraud.")

# -------------------------------------------------------------------
# ANALYSE DONATIONS
# -------------------------------------------------------------------
elif page == "Analyse Donations":
    set_page_title("Analyse Donations", "Run anomaly detection on an uploaded dataset or the built-in demonstration data.")
    uploaded = st.file_uploader("Upload donation data (CSV)", type=["csv"], help="Include numeric fields such as amount, donor_age_days, donation_hour or previous_donations.")
    if uploaded is not None:
        try:
            new_df = pd.read_csv(uploaded)
            st.session_state.source_df = new_df
            st.session_state.source_name = uploaded.name
            df = new_df
            st.success(f"Loaded {len(new_df):,} records from {uploaded.name}.")
        except Exception as exc:
            st.error(f"Could not read this CSV file: {exc}")
    a, b = st.columns([1, 1])
    with a:
        contamination = st.slider("Expected unusual-record proportion", 0.01, 0.20, 0.05, 0.01)
    with b:
        st.info("The proportion is a model setting, not the actual fraud rate.")
    st.write("")
    if st.button("Run fraud-risk analysis", type="primary", use_container_width=True):
        try:
            with st.spinner("Training anomaly models and scoring donations..."):
                analysed, used_columns = detect_anomalies(st.session_state.source_df, contamination)
                st.session_state.analysis_result = analysed
                st.session_state.model_columns = used_columns
            st.success(f"Analysis completed using {len(used_columns)} numeric feature(s).")
        except Exception as exc:
            st.error(str(exc))
    result = st.session_state.analysis_result
    if result is not None:
        st.markdown("#### Analysis results")
        st.dataframe(result.sort_values("anomaly_score", ascending=False), use_container_width=True, hide_index=True)
        st.download_button("Download analysis as CSV", result.to_csv(index=False).encode("utf-8"),
                           file_name="crowdguard_analysis.csv", mime="text/csv")
        if st.button("Save analysis to history"):
            try:
                save_history(st.session_state.source_name, result, "Isolation Forest + Local Outlier Factor")
                st.success("Analysis saved to the database.")
            except Exception as exc:
                st.error(f"Could not save history: {exc}")

# -------------------------------------------------------------------
# DATASET EXPLORER
# -------------------------------------------------------------------
elif page == "Dataset Explorer":
    set_page_title("Dataset Explorer", "Inspect the uploaded donation records before running a model.")
    uploaded = st.file_uploader("Choose a CSV dataset", type=["csv"], key="explorer_upload")
    if uploaded is not None:
        try:
            st.session_state.source_df = pd.read_csv(uploaded)
            st.session_state.source_name = uploaded.name
            df = st.session_state.source_df
            st.success("Dataset loaded.")
        except Exception as exc:
            st.error(f"Unable to read dataset: {exc}")
    df = st.session_state.source_df
    c1, c2, c3 = st.columns(3)
    with c1: metric_card("Rows", f"{len(df):,}")
    with c2: metric_card("Columns", f"{len(df.columns):,}")
    with c3: metric_card("Missing cells", f"{int(df.isna().sum().sum()):,}")
    st.markdown("#### Data preview")
    st.dataframe(df.head(100), use_container_width=True, hide_index=True)
    st.markdown("#### Column information")
    info = pd.DataFrame({
        "Column": df.columns,
        "Data type": [str(x) for x in df.dtypes],
        "Missing values": [int(df[c].isna().sum()) for c in df.columns],
        "Unique values": [int(df[c].nunique(dropna=True)) for c in df.columns],
    })
    st.dataframe(info, use_container_width=True, hide_index=True)
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    if numeric_cols:
        selected = st.selectbox("Explore numeric column", numeric_cols)
        fig = px.histogram(df, x=selected, nbins=30, title=f"Distribution of {selected}")
        fig.update_layout(height=320, plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)

# -------------------------------------------------------------------
# MODEL LAB
# -------------------------------------------------------------------
elif page == "Model Lab":
    set_page_title("Model Laboratory", "Compare anomaly detection with supervised learning when verified labels are available.")
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("Unsupervised anomaly detection")
    st.write("Isolation Forest and Local Outlier Factor look for unusual donation patterns without requiring a pre-labelled fraud column.")
    st.markdown('</div>', unsafe_allow_html=True)
    if st.button("Run model comparison", type="primary"):
        try:
            result, cols = detect_anomalies(st.session_state.source_df)
            st.session_state.analysis_result = result
            st.success(f"Isolation Forest and Local Outlier Factor completed using: {', '.join(cols)}")
            st.metric("Records flagged medium/high", int((result["risk_level"] != "Low").sum()))
        except Exception as exc:
            st.error(str(exc))
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("Supervised Random Forest")
    st.write("This model is only trained when your dataset contains verified labels, such as `fraud_label` (0 = normal, 1 = confirmed fraud). Do not treat synthetic demo labels as real-world evidence.")
    st.markdown('</div>', unsafe_allow_html=True)
    if st.button("Train Random Forest if labels exist"):
        try:
            trained, message = train_supervised_if_possible(st.session_state.source_df)
            st.info(message)
            if trained:
                model, metrics = trained
                st.metric("Test accuracy", f"{metrics['accuracy']*100:.1f}%")
                st.text("Classification report")
                st.code(metrics["report"])
                st.write("Confusion matrix")
                st.dataframe(pd.DataFrame(metrics["matrix"], index=["Actual 0","Actual 1"], columns=["Predicted 0","Predicted 1"]))
        except Exception as exc:
            st.error(f"Training could not be completed: {exc}")

# -------------------------------------------------------------------
# HISTORY
# -------------------------------------------------------------------
elif page == "History":
    set_page_title("Analysis History", "Review previously saved analysis runs.")
    username, password = get_admin_status()
    if username and password:
        if "admin_logged_in" not in st.session_state:
            st.session_state.admin_logged_in = False
        if not st.session_state.admin_logged_in:
            with st.form("admin_login"):
                st.subheader("Administrator sign in")
                entered_user = st.text_input("Username")
                entered_pass = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Sign in")
                if submitted:
                    if entered_user == username and hashlib.sha256(entered_pass.encode()).hexdigest() == hashlib.sha256(password.encode()).hexdigest():
                        st.session_state.admin_logged_in = True
                        st.rerun()
                    else:
                        st.error("Incorrect username or password.")
            st.stop()
    else:
        st.warning("Admin credentials are not configured. Add ADMIN_USERNAME and ADMIN_PASSWORD in Streamlit Secrets to protect the history page.")
    try:
        history = load_history()
        if history.empty:
            st.info("No saved analysis runs yet. Run an analysis and choose Save analysis to history.")
        else:
            st.dataframe(history, use_container_width=True, hide_index=True)
    except Exception as exc:
        st.error(f"Database connection problem: {exc}")

# -------------------------------------------------------------------
# ABOUT
# -------------------------------------------------------------------
elif page == "About":
    set_page_title("About CrowdGuard", "A research prototype for identifying unusual crowdfunding donation activity.")
    st.markdown("""
    <div class="panel">
    <h3>Project objective</h3>
    CrowdGuard applies machine-learning anomaly detection to donation records to help platform administrators
    identify transactions that may deserve additional review.
    <hr>
    <h3>How the system works</h3>
    <ol>
      <li>Donation records are loaded from a CSV file or the demonstration dataset.</li>
      <li>Numeric donation features are cleaned, imputed and scaled.</li>
      <li>Isolation Forest and Local Outlier Factor identify unusual patterns.</li>
      <li>The system combines model signals into a risk score and risk category.</li>
      <li>An administrator can review results and save an analysis run to the database.</li>
    </ol>
    <h3>Research and ethical limitation</h3>
    An anomaly is not automatically fraud. The system supports human investigation and should not make
    final accusations or automatically block donors. Model quality depends on representative, reliable data.
    </div>
    """, unsafe_allow_html=True)
    st.markdown("**Developer note:** For a valid supervised evaluation, use a dataset with verified fraud labels and evaluate precision, recall, F1-score and the confusion matrix.")
