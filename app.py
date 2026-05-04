import json
import re
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import nltk
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag


# ─────────────────────────────────────────
# Page config  (MUST be first Streamlit call)
# ─────────────────────────────────────────
st.set_page_config(
    page_title="MindLens · Mental Health NLP Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

ARTIFACT_DIR = Path("streamlit_artifacts")

# ─────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Root variables ── */
:root {
    --bg:        #0D1117;
    --surface:   #161B22;
    --surface2:  #1C2230;
    --border:    #30363D;
    --primary:   #2EA8A8;
    --primary2:  #1A6B6B;
    --accent:    #58D4D4;
    --text:      #E6EDF3;
    --text-muted:#8B949E;
    --success:   #3FB950;
    --warning:   #D29922;
    --danger:    #F85149;
    --font:      'Outfit', sans-serif;
    --mono:      'JetBrains Mono', monospace;
}

/* ── Global ── */
html, body, [class*="css"] {
    font-family: var(--font) !important;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

/* ── Force dark mode on Streamlit's containers regardless of user theme ── */
/* Belt-and-braces backup for .streamlit/config.toml — covers cases where
   the config isn't deployed (e.g. Streamlit Cloud rebuild without secrets). */
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stMain"],
section.main,
div.main {
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

/* All headings & body text default to light, no matter the underlying theme */
h1, h2, h3, h4, h5, h6,
.stMarkdown, .stMarkdown p, .stMarkdown li, .stMarkdown span,
[data-testid="stMarkdownContainer"],
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] span {
    color: var(--text) !important;
}

/* Inputs, text areas, code blocks — dark surfaces with light text */
.stTextInput input, .stTextArea textarea, .stNumberInput input,
.stSelectbox div[data-baseweb="select"] > div,
.stMultiSelect div[data-baseweb="select"] > div {
    background-color: var(--surface) !important;
    color: var(--text) !important;
    border-color: var(--border) !important;
}
[data-testid="stTextArea"] textarea::placeholder,
[data-testid="stTextInput"] input::placeholder {
    color: var(--text-muted) !important;
}

/* Streamlit's data tables in dark mode */
[data-testid="stDataFrame"], [data-testid="stTable"] {
    background-color: var(--surface) !important;
    color: var(--text) !important;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 1.5rem 2rem 3rem 2rem !important; max-width: 1400px; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #0D1B2A 0%, #0D1117 100%) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] .stRadio label {
    font-size: 0.9rem !important;
    padding: 0.55rem 0.9rem !important;
    border-radius: 8px !important;
    transition: all 0.2s ease !important;
    color: var(--text-muted) !important;
}
[data-testid="stSidebar"] .stRadio label:hover {
    background: rgba(46,168,168,0.12) !important;
    color: var(--accent) !important;
}

/* ── Cards ── */
.card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
    transition: box-shadow 0.2s ease;
}
.card:hover { box-shadow: 0 0 0 1px var(--primary2), 0 4px 20px rgba(0,0,0,0.4); }

/* ── Metric cards ── */
.metric-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.2rem 1.5rem;
    text-align: center;
}
.metric-card .metric-value {
    font-size: 2rem;
    font-weight: 700;
    color: var(--accent);
    line-height: 1.1;
}
.metric-card .metric-label {
    font-size: 0.78rem;
    font-weight: 500;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 0.3rem;
}
.metric-card .metric-sub {
    font-size: 0.8rem;
    color: var(--text-muted);
    margin-top: 0.2rem;
}

/* ── Page title ── */
.page-title {
    font-size: 1.75rem;
    font-weight: 700;
    color: var(--text);
    margin-bottom: 0.25rem;
    letter-spacing: -0.02em;
}
.page-subtitle {
    font-size: 0.9rem;
    color: var(--text-muted);
    margin-bottom: 1.6rem;
}

/* ── Section headers ── */
.section-header {
    font-size: 1rem;
    font-weight: 600;
    color: var(--text);
    text-transform: uppercase;
    letter-spacing: 0.06em;
    border-bottom: 1px solid var(--border);
    padding-bottom: 0.5rem;
    margin: 1.5rem 0 1rem 0;
}

/* ── Label badges ── */
.label-badge {
    display: inline-block;
    padding: 0.25rem 0.75rem;
    border-radius: 20px;
    font-size: 0.82rem;
    font-weight: 600;
    letter-spacing: 0.03em;
}
.badge-anxiety         { background:#2D1F04; color:#F0A500; border:1px solid #5C3D00; }
.badge-bipolar         { background:#1D0A2E; color:#C084F5; border:1px solid #5B2D8E; }
.badge-depression      { background:#051A30; color:#58A6FF; border:1px solid #1F4F80; }
.badge-normal          { background:#0A2517; color:#3FB950; border:1px solid #1A5C32; }
.badge-personality     { background:#2A0A0A; color:#F85149; border:1px solid #7A1C1C; }
.badge-stress          { background:#2A1500; color:#FF9F45; border:1px solid #7A3800; }
.badge-suicidal        { background:#1F0305; color:#FF6B6B; border:1px solid #7A1520; }

/* ── Prediction result box ── */
.pred-result-box {
    background: linear-gradient(135deg, var(--surface) 0%, var(--surface2) 100%);
    border: 1px solid var(--primary2);
    border-radius: 14px;
    padding: 1.4rem 1.8rem;
    margin: 1rem 0;
    box-shadow: 0 0 20px rgba(46,168,168,0.08);
}
.pred-result-box .pred-label {
    font-size: 1.4rem;
    font-weight: 700;
    margin-top: 0.4rem;
}
.pred-result-box .pred-title {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--primary);
}

/* ── Confidence bar ── */
.conf-row {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin: 0.3rem 0;
    font-size: 0.84rem;
}
.conf-label { width: 140px; color: var(--text); font-weight: 500; flex-shrink: 0; }
.conf-track { flex: 1; background: var(--border); border-radius: 6px; height: 8px; overflow: hidden; }
.conf-fill  { height: 100%; border-radius: 6px; }
.conf-pct   { width: 46px; text-align: right; color: var(--text-muted); font-family: var(--mono); font-size: 0.78rem; }

/* ── Info/warning boxes ── */
.info-box {
    background: rgba(46,168,168,0.07);
    border-left: 3px solid var(--primary);
    border-radius: 0 8px 8px 0;
    padding: 0.8rem 1rem;
    margin: 0.6rem 0;
    font-size: 0.88rem;
    color: var(--text-muted);
}

/* ── Code block ── */
.stCode { font-family: var(--mono) !important; }

/* ── Dataframe ── */
[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }

/* ── Inputs ── */
.stTextArea textarea {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
    font-family: var(--font) !important;
    font-size: 0.93rem !important;
}
.stTextArea textarea:focus {
    border-color: var(--primary) !important;
    box-shadow: 0 0 0 3px rgba(46,168,168,0.15) !important;
}

/* ── Button ── */
.stButton button {
    background: linear-gradient(135deg, var(--primary) 0%, var(--primary2) 100%) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    padding: 0.55rem 1.8rem !important;
    letter-spacing: 0.03em !important;
    transition: opacity 0.2s !important;
}
.stButton button:hover { opacity: 0.85 !important; }

/* ── Divider ── */
hr { border-color: var(--border) !important; }

/* ── Sidebar brand ── */
.sidebar-brand {
    text-align: center;
    padding: 0.8rem 0 1.2rem 0;
}
.sidebar-brand .brand-name {
    font-size: 1.4rem;
    font-weight: 700;
    color: var(--accent);
    letter-spacing: -0.02em;
}
.sidebar-brand .brand-sub {
    font-size: 0.72rem;
    color: var(--text-muted);
    letter-spacing: 0.1em;
    text-transform: uppercase;
}

/* ── Topic card ── */
.topic-card {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.6rem;
}
.topic-card .topic-id {
    font-size: 0.72rem;
    font-weight: 700;
    color: var(--primary);
    text-transform: uppercase;
    letter-spacing: 0.08em;
}
.topic-card .topic-words {
    font-size: 0.88rem;
    color: var(--text);
    margin-top: 0.25rem;
    font-family: var(--mono);
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ─────────────────────────────────────────
# NLTK setup
# ─────────────────────────────────────────
@st.cache_resource
def ensure_nltk():
    for pkg, path in [
        ("punkt",      "tokenizers/punkt"),
        ("punkt_tab",  "tokenizers/punkt_tab"),
        ("stopwords",  "corpora/stopwords"),
        ("wordnet",    "corpora/wordnet"),
        ("omw-1.4",    "corpora/omw-1.4"),
        ("averaged_perceptron_tagger",     "taggers/averaged_perceptron_tagger"),
        ("averaged_perceptron_tagger_eng", "taggers/averaged_perceptron_tagger_eng"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)

ensure_nltk()
STOP_WORDS  = set(stopwords.words("english"))
LEMMATIZER  = WordNetLemmatizer()

# ─────────────────────────────────────────
# Label config
# ─────────────────────────────────────────
LABEL_COLORS = {
    "Anxiety":              ("#F0A500", "#2D1F04"),
    "Bipolar":              ("#C084F5", "#1D0A2E"),
    "Depression":           ("#58A6FF", "#051A30"),
    "Normal":               ("#3FB950", "#0A2517"),
    "Personality disorder": ("#F85149", "#2A0A0A"),
    "Stress":               ("#FF9F45", "#2A1500"),
    "Suicidal":             ("#FF6B6B", "#1F0305"),
}

BADGE_CLASSES = {
    "Anxiety":              "badge-anxiety",
    "Bipolar":              "badge-bipolar",
    "Depression":           "badge-depression",
    "Normal":               "badge-normal",
    "Personality disorder": "badge-personality",
    "Stress":               "badge-stress",
    "Suicidal":             "badge-suicidal",
}

def label_badge(label: str) -> str:
    cls = BADGE_CLASSES.get(label, "badge-normal")
    return f'<span class="label-badge {cls}">{label}</span>'


# ─────────────────────────────────────────
# Load resources
# ─────────────────────────────────────────
@st.cache_resource(show_spinner="Loading models…")
def load_resources():
    model        = joblib.load(ARTIFACT_DIR / "best_deploy_model.pkl")
    tfidf_model  = joblib.load(ARTIFACT_DIR / "tfidf_model.pkl")
    encoder      = joblib.load(ARTIFACT_DIR / "label_encoder.pkl")
    lda_model    = joblib.load(ARTIFACT_DIR / "lda_model.pkl")
    lda_vec      = joblib.load(ARTIFACT_DIR / "lda_vectorizer.pkl")
    with open(ARTIFACT_DIR / "metadata.json") as f:
        meta = json.load(f)
    return model, tfidf_model, encoder, lda_model, lda_vec, meta


@st.cache_data(show_spinner=False)
def load_tables():
    all_results_df       = pd.read_csv(ARTIFACT_DIR / "all_model_results.csv")
    lda_candidate_results= pd.read_csv(ARTIFACT_DIR / "lda_candidate_results.csv")
    lda_topics_df        = pd.read_csv(ARTIFACT_DIR / "lda_topics_top_words.csv")
    lda_topic_dist       = pd.read_csv(ARTIFACT_DIR / "lda_topic_distribution.csv")

    shap_global = ARTIFACT_DIR / "shap_global_importance.csv"
    shap_local  = ARTIFACT_DIR / "shap_local_explanation_sample.csv"
    shap_global_df = pd.read_csv(shap_global) if shap_global.exists() else None
    shap_local_df  = pd.read_csv(shap_local)  if shap_local.exists()  else None

    return all_results_df, lda_candidate_results, lda_topics_df, lda_topic_dist, shap_global_df, shap_local_df


model, tfidf_model, encoder, lda_model, lda_vec, meta = load_resources()
all_results_df, lda_cand_df, lda_topics_df, lda_topic_dist, shap_global_df, shap_local_df = load_tables()


# ─────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _wordnet_pos(treebank_tag: str) -> str:
    """Map Penn Treebank POS tag to a WordNet POS tag for the lemmatizer."""
    if treebank_tag.startswith("J"):
        return "a"   # adjective
    if treebank_tag.startswith("V"):
        return "v"   # verb
    if treebank_tag.startswith("R"):
        return "r"   # adverb
    return "n"       # default to noun


def preprocess_text(text: str) -> str:
    text   = clean_text(text)
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in STOP_WORDS and len(w) > 1]
    # POS-aware lemmatization — must match NB1 so vocab aligns with the saved vectorizers
    if tokens:
        tagged = pos_tag(tokens)
        tokens = [LEMMATIZER.lemmatize(w, _wordnet_pos(p)) for w, p in tagged]
    return " ".join(tokens)


# ─────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────
def get_prediction_scores(clf, X_vec):
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X_vec)[0]
    if hasattr(clf, "decision_function"):
        scores = clf.decision_function(X_vec)
        if scores.ndim == 1:
            scores = np.vstack([-scores, scores]).T
        exp = np.exp(scores - scores.max(axis=1, keepdims=True))
        return (exp / exp.sum(axis=1, keepdims=True))[0]
    return None


def infer_topic(processed_text: str):
    dtm          = lda_vec.transform([processed_text])
    topic_probs  = lda_model.transform(dtm)[0]
    dominant     = int(np.argmax(topic_probs))
    score        = float(np.max(topic_probs))
    row          = lda_topics_df[lda_topics_df["Topic"] == f"Topic {dominant}"]
    top_words    = row["Top Words"].values[0] if not row.empty else "N/A"
    return dominant, score, top_words, topic_probs


def get_top_tfidf_terms(processed_text: str, top_n: int = 12):
    x       = tfidf_model.transform([processed_text])
    names   = np.array(tfidf_model.get_feature_names_out())
    vals    = x.toarray()[0]
    idx     = np.where(vals > 0)[0]
    if not len(idx):
        return pd.DataFrame(columns=["Feature", "TF-IDF"])
    return (
        pd.DataFrame({"Feature": names[idx], "TF-IDF": vals[idx]})
        .sort_values("TF-IDF", ascending=False)
        .head(top_n)
    )


def plotly_dark_layout(**overrides):
    """Default dark Plotly layout. Pass keyword overrides to deep-merge into axis dicts.

    Example: plotly_dark_layout(yaxis=dict(autorange="reversed"))
    will merge {"autorange": "reversed"} into the default yaxis dict
    instead of replacing it entirely.
    """
    base = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor ="rgba(0,0,0,0)",
        font=dict(family="Outfit, sans-serif", color="#E6EDF3"),
        xaxis=dict(gridcolor="#30363D", zerolinecolor="#30363D"),
        yaxis=dict(gridcolor="#30363D", zerolinecolor="#30363D"),
        margin=dict(l=10, r=10, t=40, b=10),
    )
    for key, val in overrides.items():
        if key in ("xaxis", "yaxis") and isinstance(val, dict):
            merged = dict(base[key])
            merged.update(val)
            base[key] = merged
        else:
            base[key] = val
    return base


# ─────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <div style="font-size:2rem">🧠</div>
        <div class="brand-name">MindLens</div>
        <div class="brand-sub">Mental Health NLP</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    page = st.radio(
        "Navigation",
        ["🏠  Overview", "📊  Model Comparison", "📝  Live Prediction",
         "🧩  Topic Modelling", "🔍  Explainability"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown(
        f'<div class="info-box">🤖 Deployed model<br>'
        f'<strong style="color:#58D4D4">{meta["deploy_model_name"]}</strong></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div style="font-size:0.75rem;color:#8B949E;text-align:center;margin-top:1.5rem">'
        f'APU FYP · Data Analytics · 2025</div>',
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────
# ── PAGE: OVERVIEW ──────────────────────
# ─────────────────────────────────────────
if page == "🏠  Overview":
    st.markdown('<div class="page-title">Mental Health Social Media Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">NLP-powered classification, topic modelling, and explainability dashboard</div>', unsafe_allow_html=True)

    # ── Top metrics ──
    best_row = all_results_df.iloc[0]
    c1, c2, c3, c4 = st.columns(4)

    for col, val, lbl, sub in [
        (c1, meta["deploy_model_name"],        "Deployed Model",    "Best performing"),
        (c2, f"{len(meta['label_names'])} classes",  "Mental Health Labels", "Multi-class"),
        (c3, f"{meta['num_topics']} topics",    "LDA Topics",        "Discovered themes"),
        (c4, f"{best_row['Accuracy']:.1%}",     "Best Accuracy",     best_row["Model"]),
    ]:
        col.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{val}</div>
            <div class="metric-label">{lbl}</div>
            <div class="metric-sub">{sub}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("")

    # ── Labels grid ──
    col_left, col_right = st.columns([1.6, 1])

    with col_left:
        st.markdown('<div class="section-header">Mental Health Categories</div>', unsafe_allow_html=True)
        badges = " &nbsp; ".join(label_badge(l) for l in meta["label_names"])
        st.markdown(f'<div class="card" style="line-height:2.4">{badges}</div>', unsafe_allow_html=True)

        st.markdown('<div class="section-header">Top Model Results</div>', unsafe_allow_html=True)
        display_df = all_results_df.head(8).copy()
        for col_name in ["Accuracy", "Precision (Macro)", "Recall (Macro)", "F1-score (Macro)"]:
            if col_name in display_df.columns:
                display_df[col_name] = display_df[col_name].apply(lambda x: f"{x:.4f}")
        st.dataframe(display_df, use_container_width=True, hide_index=True)

    with col_right:
        st.markdown('<div class="section-header">F1-Score Overview</div>', unsafe_allow_html=True)
        top5 = all_results_df.head(6).copy()
        colors = [LABEL_COLORS.get(l, ("#2EA8A8","#000"))[0] for l in ["Normal"]*len(top5)]
        fig = go.Figure(go.Bar(
            x=top5["F1-score (Macro)"],
            y=top5["Model"],
            orientation="h",
            marker=dict(
                color=top5["F1-score (Macro)"],
                colorscale=[[0,"#1A3A3A"],[0.5,"#2EA8A8"],[1,"#58D4D4"]],
                line=dict(width=0),
            ),
            text=[f"{v:.3f}" for v in top5["F1-score (Macro)"]],
            textposition="inside",
            textfont=dict(size=11, color="white"),
        ))
        fig.update_layout(
            height=280,
            **plotly_dark_layout(
                yaxis=dict(autorange="reversed", gridcolor="rgba(0,0,0,0)"),
                xaxis=dict(range=[0.3, 1.0]),
            ),
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown('<div class="section-header">About This Project</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="info-box">
        This dashboard presents results of an NLP-based mental health text
        classification study on social media posts. It covers model benchmarking,
        live inference, LDA topic discovery, and SHAP-based explainability.
        <br><br>Aligned with <strong style="color:#58D4D4">SDG 3 — Good Health & Well-Being</strong>.
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────
# ── PAGE: MODEL COMPARISON ───────────────
# ─────────────────────────────────────────
elif page == "📊  Model Comparison":
    st.markdown('<div class="page-title">Model Comparison</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Base vs tuned performance across all classifiers</div>', unsafe_allow_html=True)

    # ── Summary table ──
    st.markdown('<div class="section-header">Full Results Table</div>', unsafe_allow_html=True)
    fmt_df = all_results_df.copy()
    for c in ["Accuracy","Precision (Macro)","Recall (Macro)","F1-score (Macro)"]:
        if c in fmt_df.columns:
            fmt_df[c] = fmt_df[c].apply(lambda x: f"{x:.4f}")
    st.dataframe(fmt_df, use_container_width=True, hide_index=True)

    # ── Charts ──
    st.markdown('<div class="section-header">Visual Comparison</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)

    metrics = ["Accuracy", "F1-score (Macro)", "Precision (Macro)", "Recall (Macro)"]
    metrics = [m for m in metrics if m in all_results_df.columns]

    with c1:
        fig = go.Figure()
        palette = ["#2EA8A8","#58D4D4","#C084F5","#F0A500","#3FB950","#F85149"]
        for i, m in enumerate(metrics):
            fig.add_trace(go.Bar(
                name=m,
                x=all_results_df["Model"],
                y=all_results_df[m],
                marker_color=palette[i % len(palette)],
            ))
        fig.update_layout(
            title="All Metrics by Model",
            barmode="group",
            height=380,
            legend=dict(orientation="h", y=-0.25),
            **plotly_dark_layout(
                xaxis=dict(tickangle=-30),
            ),
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        if "F1-score (Macro)" in all_results_df.columns and "Accuracy" in all_results_df.columns:
            fig2 = px.scatter(
                all_results_df,
                x="Accuracy",
                y="F1-score (Macro)",
                text="Model",
                color="F1-score (Macro)",
                color_continuous_scale=["#1A3A3A","#2EA8A8","#58D4D4"],
                size_max=14,
            )
            fig2.update_traces(
                textposition="top center",
                textfont=dict(size=9),
                marker=dict(size=12),
            )
            fig2.update_layout(
                title="Accuracy vs Macro F1",
                height=380,
                coloraxis_showscale=False,
                **plotly_dark_layout(),
            )
            st.plotly_chart(fig2, use_container_width=True)

    # ── Best model callout ──
    best = all_results_df.iloc[0]
    st.markdown(f"""
    <div class="pred-result-box" style="margin-top:0.5rem">
        <div class="pred-title">🏆 Best Performing Model</div>
        <div class="pred-label">{best["Model"]}</div>
        <div style="display:flex;gap:2rem;margin-top:0.8rem;flex-wrap:wrap">
            <div><span style="color:#8B949E;font-size:0.78rem">ACCURACY</span><br>
                 <span style="font-size:1.1rem;font-weight:600;color:#3FB950">{best["Accuracy"]:.4f}</span></div>
            <div><span style="color:#8B949E;font-size:0.78rem">MACRO F1</span><br>
                 <span style="font-size:1.1rem;font-weight:600;color:#58D4D4">{best["F1-score (Macro)"]:.4f}</span></div>
            <div><span style="color:#8B949E;font-size:0.78rem">PRECISION</span><br>
                 <span style="font-size:1.1rem;font-weight:600;color:#C084F5">{best["Precision (Macro)"]:.4f}</span></div>
            <div><span style="color:#8B949E;font-size:0.78rem">RECALL</span><br>
                 <span style="font-size:1.1rem;font-weight:600;color:#F0A500">{best["Recall (Macro)"]:.4f}</span></div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────
# ── PAGE: LIVE PREDICTION ────────────────
# ─────────────────────────────────────────
elif page == "📝  Live Prediction":
    st.markdown('<div class="page-title">Live Text Prediction</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Enter a social media post and get a real-time mental health classification</div>', unsafe_allow_html=True)

    user_text = st.text_area(
        "Input text",
        height=160,
        placeholder="Paste or type a social media post here…",
        label_visibility="collapsed",
    )

    col_btn, _ = st.columns([1, 4])
    predict_clicked = col_btn.button("🔍  Analyse Text")

    if predict_clicked:
        if not user_text.strip():
            st.warning("⚠️ Please enter some text first.")
        else:
            processed = preprocess_text(user_text)

            if not processed.strip():
                st.warning("⚠️ The text became empty after preprocessing. Please try a longer input.")
            else:
                x_vec        = tfidf_model.transform([processed])
                pred_encoded = model.predict(x_vec)[0]
                pred_label   = encoder.inverse_transform([pred_encoded])[0]
                scores       = get_prediction_scores(model, x_vec)

                # ── Result + scores side by side ──
                left, right = st.columns([1, 1.3])

                with left:
                    badge = label_badge(pred_label)
                    color = LABEL_COLORS.get(pred_label, ("#2EA8A8","#000"))[0]
                    conf  = float(np.max(scores)) if scores is not None else 0.0
                    st.markdown(f"""
                    <div class="pred-result-box">
                        <div class="pred-title">Predicted Category</div>
                        <div class="pred-label">{badge}</div>
                        <div style="margin-top:1rem">
                            <div style="font-size:0.78rem;color:#8B949E;text-transform:uppercase;
                                        letter-spacing:0.08em;margin-bottom:0.4rem">Confidence</div>
                            <div style="font-size:1.8rem;font-weight:700;
                                        color:{color}">{conf:.1%}</div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    st.markdown('<div style="font-size:0.82rem;color:#8B949E;margin:0.8rem 0 0.3rem">Processed tokens</div>', unsafe_allow_html=True)
                    st.code(processed, language=None)

                with right:
                    if scores is not None:
                        st.markdown('<div class="section-header">Class Probabilities</div>', unsafe_allow_html=True)

                        label_names = meta["label_names"]
                        sorted_idx  = np.argsort(scores)[::-1]

                        bars_html = ""
                        for i in sorted_idx:
                            lname = label_names[i]
                            pct   = scores[i]
                            bar_color = LABEL_COLORS.get(lname, ("#2EA8A8","#000"))[0]
                            bars_html += f"""
                            <div class="conf-row">
                                <div class="conf-label">{lname}</div>
                                <div class="conf-track">
                                    <div class="conf-fill"
                                         style="width:{pct*100:.1f}%;background:{bar_color}"></div>
                                </div>
                                <div class="conf-pct">{pct:.1%}</div>
                            </div>"""
                        st.markdown(f'<div class="card">{bars_html}</div>', unsafe_allow_html=True)

                # ── TF-IDF terms + Topic ──
                st.markdown('<div class="section-header">Text Signals</div>', unsafe_allow_html=True)
                tc1, tc2 = st.columns(2)

                with tc1:
                    terms_df = get_top_tfidf_terms(processed)
                    if not terms_df.empty:
                        fig = go.Figure(go.Bar(
                            x=terms_df["TF-IDF"],
                            y=terms_df["Feature"],
                            orientation="h",
                            marker=dict(
                                color=terms_df["TF-IDF"],
                                colorscale=[[0,"#1A3A3A"],[1,"#58D4D4"]],
                            ),
                        ))
                        fig.update_layout(
                            title="Top TF-IDF Terms",
                            height=320,
                            **plotly_dark_layout(
                                yaxis=dict(autorange="reversed"),
                            ),
                        )
                        st.plotly_chart(fig, use_container_width=True)

                with tc2:
                    try:
                        dom_topic, dom_score, top_words, topic_probs = infer_topic(processed)
                        st.markdown(f"""
                        <div class="card">
                            <div style="font-size:0.78rem;color:#8B949E;text-transform:uppercase;
                                        letter-spacing:0.08em">Dominant Topic</div>
                            <div style="font-size:1.5rem;font-weight:700;color:#58D4D4;margin:0.3rem 0">
                                Topic {dom_topic}
                            </div>
                            <div style="font-size:0.82rem;color:#8B949E">Score: {dom_score:.4f}</div>
                            <div style="margin-top:0.8rem;font-size:0.82rem;color:#E6EDF3;
                                        font-family:'JetBrains Mono',monospace">{top_words}</div>
                        </div>
                        """, unsafe_allow_html=True)

                        fig_tp = go.Figure(go.Bar(
                            x=[f"T{i}" for i in range(len(topic_probs))],
                            y=topic_probs,
                            marker=dict(
                                color=topic_probs,
                                colorscale=[[0,"#1A3A3A"],[1,"#2EA8A8"]],
                            ),
                        ))
                        fig_tp.update_layout(
                            title="Topic Distribution",
                            height=200,
                            **plotly_dark_layout(),
                        )
                        st.plotly_chart(fig_tp, use_container_width=True)
                    except Exception:
                        st.info("Topic inference unavailable for this input.")


# ─────────────────────────────────────────
# ── PAGE: TOPIC MODELLING ────────────────
# ─────────────────────────────────────────
elif page == "🧩  Topic Modelling":
    st.markdown('<div class="page-title">LDA Topic Modelling</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Latent themes discovered from mental health social media posts</div>', unsafe_allow_html=True)

    # ── Candidate models ──
    st.markdown('<div class="section-header">Candidate LDA Models</div>', unsafe_allow_html=True)
    st.dataframe(lda_cand_df, use_container_width=True, hide_index=True)

    # ── Topics + distribution ──
    cl, cr = st.columns([1, 1.2])

    with cl:
        st.markdown('<div class="section-header">Topic Keywords</div>', unsafe_allow_html=True)
        for _, row in lda_topics_df.iterrows():
            st.markdown(f"""
            <div class="topic-card">
                <div class="topic-id">{row['Topic']}</div>
                <div class="topic-words">{row['Top Words']}</div>
            </div>""", unsafe_allow_html=True)

    with cr:
        st.markdown('<div class="section-header">Topic Distribution</div>', unsafe_allow_html=True)
        dist_df = lda_topic_dist.copy()
        if "Count" in dist_df.columns:
            fig = go.Figure(go.Bar(
                x=dist_df["Topic"],
                y=dist_df["Count"],
                marker=dict(
                    color=dist_df["Count"],
                    colorscale=[[0,"#1A3A3A"],[0.5,"#2EA8A8"],[1,"#58D4D4"]],
                    line=dict(width=0),
                ),
                text=dist_df["Count"],
                textposition="outside",
                textfont=dict(size=10),
            ))
            fig.update_layout(
                height=380,
                **plotly_dark_layout(),
                yaxis_title="Document Count",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.dataframe(dist_df, use_container_width=True, hide_index=True)

    # ── Custom text inference ──
    st.markdown('<div class="section-header">Inspect a Custom Text</div>', unsafe_allow_html=True)
    topic_text = st.text_area(
        "topic_input",
        height=130,
        placeholder="Enter any text to find its dominant topic…",
        label_visibility="collapsed",
        key="topic_text_input",
    )
    if st.button("🔎  Infer Topic"):
        if not topic_text.strip():
            st.warning("Please enter some text.")
        else:
            proc = preprocess_text(topic_text)
            if not proc.strip():
                st.warning("Input was empty after preprocessing.")
            else:
                dom, score, words, probs = infer_topic(proc)
                c1, c2 = st.columns([1, 2])
                c1.markdown(f"""
                <div class="pred-result-box">
                    <div class="pred-title">Dominant Topic</div>
                    <div class="pred-label" style="color:#58D4D4">Topic {dom}</div>
                    <div style="margin-top:0.5rem;font-size:0.85rem;color:#8B949E">Score: {score:.4f}</div>
                    <div style="margin-top:0.7rem;font-size:0.82rem;color:#E6EDF3;
                                font-family:'JetBrains Mono',monospace">{words}</div>
                </div>""", unsafe_allow_html=True)

                fig = go.Figure(go.Bar(
                    x=[f"Topic {i}" for i in range(len(probs))],
                    y=probs,
                    marker=dict(color=probs, colorscale=[[0,"#1A3A3A"],[1,"#2EA8A8"]]),
                ))
                fig.update_layout(height=260, **plotly_dark_layout())
                c2.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────
# ── PAGE: EXPLAINABILITY ─────────────────
# ─────────────────────────────────────────
elif page == "🔍  Explainability":
    st.markdown('<div class="page-title">Explainability</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">SHAP-based feature importance for model transparency</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
    SHAP (SHapley Additive exPlanations) quantifies each feature&#39;s contribution to a
    prediction. Global importance shows the most influential terms across the dataset;
    local explanations show why the model made a specific prediction.
    </div>
    """, unsafe_allow_html=True)

    if shap_global_df is not None:
        st.markdown('<div class="section-header">Global Feature Importance</div>', unsafe_allow_html=True)
        cl, cr = st.columns([1.2, 1])

        with cl:
            top_shap = shap_global_df.sort_values("MeanAbsSHAP", ascending=False).head(20)
            fig = go.Figure(go.Bar(
                x=top_shap["MeanAbsSHAP"],
                y=top_shap["Feature"],
                orientation="h",
                marker=dict(
                    color=top_shap["MeanAbsSHAP"],
                    colorscale=[[0,"#1A3A3A"],[0.5,"#2EA8A8"],[1,"#C084F5"]],
                    line=dict(width=0),
                ),
            ))
            fig.update_layout(
                title="Top 20 Features — Mean |SHAP|",
                height=500,
                **plotly_dark_layout(
                    yaxis=dict(autorange="reversed"),
                ),
            )
            st.plotly_chart(fig, use_container_width=True)

        with cr:
            st.markdown('<div style="margin-top:2.5rem"></div>', unsafe_allow_html=True)
            st.dataframe(
                shap_global_df.sort_values("MeanAbsSHAP", ascending=False).head(15),
                use_container_width=True,
                hide_index=True,
            )
    else:
        st.info("Global SHAP importance file not found in artifacts directory.")

    if shap_local_df is not None:
        st.markdown('<div class="section-header">Local Explanation Sample</div>', unsafe_allow_html=True)
        st.dataframe(shap_local_df, use_container_width=True, hide_index=True)
    else:
        st.info("Local SHAP explanation file not found in artifacts directory.")