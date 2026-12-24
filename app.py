from __future__ import annotations

import base64
import os
from html import escape
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = Path(
    os.environ.get("MODEL_PATH", Path(__file__).resolve().parent / "models" / "model.pkl")
).expanduser()
EXPECTED_FEATURES = ["Experience_Years", "Performance_Score"]
PROFILE_IMAGE_URL = "https://avatars.githubusercontent.com/u/112217726?v=4"
MAX_PROFILE_IMAGE_BYTES = 5 * 1024 * 1024
PROFILE_IMAGE_MIME_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}

st.set_page_config(
    page_title="Okezie | Promotion Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def load_model(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found at: {path}")
    model = joblib.load(path)
    if not hasattr(model, "predict"):
        raise ValueError("Loaded object does not implement predict().")
    return model


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in EXPECTED_FEATURES if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if df.empty:
        raise ValueError("The uploaded CSV has no employee records.")

    features = df[EXPECTED_FEATURES].apply(pd.to_numeric, errors="coerce")
    if features.isna().any().any():
        raise ValueError("Experience and performance values must all be numeric.")
    if not features["Experience_Years"].between(0, 60).all():
        raise ValueError("Experience_Years must be between 0 and 60.")
    if not features["Performance_Score"].between(0, 100).all():
        raise ValueError("Performance_Score must be between 0 and 100.")
    return features


def is_recommended(value) -> bool:
    return str(value).strip().casefold() in {"1", "true", "promoted", "yes", "recommended"}


def get_confidence(model, prediction, features: pd.DataFrame):
    if not hasattr(model, "predict_proba"):
        return None
    probabilities = model.predict_proba(features)[0]
    for model_class, probability in zip(model.classes_, probabilities):
        if model_class == prediction:
            return float(probability)
    return None


def apply_theme() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
        :root { color-scheme: light; }
        html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
        .stApp {
            background: radial-gradient(ellipse at 88% 0%, rgba(20, 125, 112, .09), transparent 28rem),
                        linear-gradient(180deg, #f9fbfc 0%, #eef3f6 100%);
            background-attachment: fixed;
            color: #172a3a;
        }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stToolbar"] { right: 1rem; }
        [data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid #e4e9ed; }
        [data-testid="stSidebar"] > div { padding-top: 1.4rem; }
        .block-container { max-width: 1320px; padding-top: 2rem; padding-bottom: 3rem; }
        .side-brand { color: #168b79; font-size: .72rem; font-weight: 800; letter-spacing: .15em; text-transform: uppercase; }
        .profile-card { display:flex; align-items:center; gap: .9rem; padding: 1rem 0 1.2rem; }
        .profile-photo { width: 76px; height: 76px; object-fit: cover; object-position: center 24%; border-radius: 50%; border: 3px solid #d6f0e9; box-shadow: 0 4px 14px #173b341c; }
        .profile-name { color:#172a3a; font-family:'Manrope',sans-serif; font-size:1.15rem; font-weight:800; line-height:1.2; }
        .profile-caption { color:#71818c; font-size:.78rem; margin-top:.3rem; }
        .hero-eyebrow { color:#168b79; font-size:.73rem; font-weight:800; letter-spacing:.15em; text-transform:uppercase; margin-bottom:.45rem; }
        .hero-title { color:#172a3a; font-family:'Manrope',sans-serif; font-size:clamp(2rem,4vw,3.2rem); font-weight:800; letter-spacing:-.045em; line-height:1.05; margin:0; }
        .hero-subtitle { color:#71818c; font-size:1rem; margin-top:.7rem; }
        .topbar { display:flex; justify-content:space-between; align-items:center; gap:1rem; margin-bottom:1.8rem; }
        .live-badge { display:inline-flex; align-items:center; gap:.5rem; background:#e8f7f2; color:#167a6d; border:1px solid #c9ebe1; border-radius:999px; padding:.5rem .8rem; font-size:.78rem; font-weight:700; white-space:nowrap; }
        .live-dot { width:7px; height:7px; border-radius:50%; background:#20a987; box-shadow:0 0 10px #20a98780; }
        .stTabs [data-baseweb="tab-list"] { gap:.35rem; background:#fff; border:1px solid #e4e9ed; border-radius:12px; padding:.35rem; }
        .stTabs [data-baseweb="tab"] { color:#71818c; border-radius:8px; height:42px; padding:0 1rem; }
        .stTabs [aria-selected="true"] { background:#e7f5f1; color:#147866; }
        .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { background:transparent; }
        [data-testid="stMetric"] { background:#fff; border:1px solid #e4e9ed; border-radius:14px; padding:1rem 1.1rem; box-shadow:0 5px 18px #1a344009; }
        [data-testid="stMetricLabel"] { color:#71818c; }
        [data-testid="stMetricValue"] { color:#172a3a; }
        [data-testid="stWidgetLabel"] p { color:#344b5b; font-size:.83rem; font-weight:650; }
        [data-testid="stNumberInput"] input, [data-testid="stTextInput"] input { background:#fff; border:1px solid #dce4e8; border-radius:9px; color:#172a3a; }
        [data-testid="stSelectbox"] div[data-baseweb="select"] > div { background:#fff; border-color:#dce4e8; border-radius:9px; }
        .stButton > button, .stFormSubmitButton > button { background:#147d70; border:0; border-radius:9px; color:#fff; min-height:44px; padding:0 1.25rem; font-weight:700; box-shadow:0 5px 14px #147d7025; }
        .stButton > button:hover, .stFormSubmitButton > button:hover { background:#0f6c61; color:#fff; border:0; }
        [data-testid="stFileUploader"] section { background:#fff; border:1px dashed #9ccfc3; border-radius:12px; }
        [data-testid="stDataFrame"] { border:1px solid #e4e9ed; border-radius:12px; overflow:hidden; }
        .section-title { color:#172a3a; font-family:'Manrope',sans-serif; font-size:1.05rem; font-weight:800; margin-bottom:.25rem; }
        .section-caption { color:#71818c; font-size:.84rem; margin-bottom:1rem; }
        .surface { background:#fff; border:1px solid #e4e9ed; border-radius:15px; padding:1.2rem 1.3rem; box-shadow:0 5px 18px #1a344009; }
        .result-card { background:linear-gradient(140deg,#eaf8f3,#fff 80%); border:1px solid #c9ebe1; border-radius:15px; padding:1.3rem; }
        .result-card.watch { background:linear-gradient(140deg,#fff7e8,#fff 80%); border-color:#f1dfb5; }
        .result-label { color:#71818c; font-size:.73rem; font-weight:800; letter-spacing:.11em; text-transform:uppercase; }
        .result-value { color:#172a3a; font-family:'Manrope',sans-serif; font-size:1.5rem; font-weight:800; margin:.4rem 0; }
        .confidence-track { background:#e4e9ed; border-radius:99px; height:8px; margin-top:.9rem; overflow:hidden; }
        .confidence-fill { background:linear-gradient(90deg,#22a887,#67c7a8); border-radius:99px; height:100%; }
        .privacy-note { color:#667986; font-size:.8rem; line-height:1.5; background:#f0f5f6; border-radius:10px; padding:.8rem .9rem; }
        @media (max-width: 700px) { .topbar { align-items:flex-start; flex-direction:column; } }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    apply_theme()
    try:
        model = load_model(MODEL_PATH)
    except (FileNotFoundError, ValueError, OSError, EOFError, ModuleNotFoundError) as exc:
        st.error(f"The promotion model could not be loaded: {exc}")
        st.stop()

    model_features = list(getattr(model, "feature_names_in_", EXPECTED_FEATURES))
    profile_image = PROFILE_IMAGE_URL

    with st.sidebar:
        st.markdown('<div class="side-brand">People intelligence</div>', unsafe_allow_html=True)
        uploaded_photo = st.file_uploader(
            "Profile photo",
            type=["jpg", "jpeg", "png", "webp"],
            help="Upload a portrait to show it on this dashboard. Maximum size: 5 MB.",
            label_visibility="collapsed",
        )
        if uploaded_photo is not None:
            photo_bytes = uploaded_photo.getvalue()
            if len(photo_bytes) > MAX_PROFILE_IMAGE_BYTES:
                st.error("Choose a profile photo smaller than 5 MB.")
            else:
                mime_type = PROFILE_IMAGE_MIME_TYPES.get(
                    Path(uploaded_photo.name).suffix.lower()
                )
                if mime_type is None:
                    st.error("Use a JPG, PNG, or WEBP image for the profile photo.")
                else:
                    profile_image = f"data:{mime_type};base64,{base64.b64encode(photo_bytes).decode('ascii')}"
        st.markdown(
            f'<div class="profile-card"><img class="profile-photo" src="{profile_image}" alt="Okezie profile photo"><div><div class="profile-name">Okezie</div><div class="profile-caption">People Analytics Lead</div></div></div>',
            unsafe_allow_html=True,
        )
        st.divider()
        st.markdown("**Model health**")
        st.caption("Live inference · decision support")
        st.metric("Algorithm", type(model).__name__)
        st.metric("Input signals", len(model_features))
        st.markdown("**Scored features**")
        for feature in model_features:
            st.code(feature, language=None)
        st.divider()
        st.caption("Recommendations are decision support—not an automatic promotion decision.")

    st.markdown(
        """
        <div class="topbar"><div>
            <div class="hero-eyebrow">Talent operations / Decision support</div>
            <h1 class="hero-title">Promotion intelligence</h1>
            <div class="hero-subtitle">A clearer, more thoughtful way to evaluate employee readiness.</div>
        </div><div class="live-badge"><span class="live-dot"></span>Model operational</div></div>
        """,
        unsafe_allow_html=True,
    )

    overview_tab, individual_tab, batch_tab = st.tabs(
        ["Overview", "Individual assessment", "Batch evaluation"]
    )
    assessments = st.session_state.setdefault("assessments", [])

    with overview_tab:
        total = len(assessments)
        recommended = sum(item["recommended"] for item in assessments)
        average_score = (
            sum(item["performance"] for item in assessments) / total if total else 0
        )
        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Assessments this session", f"{total:,}")
        metric2.metric("Ready for review", f"{recommended:,}")
        metric3.metric("Average performance score", f"{average_score:.1f}" if total else "—")

        left, right = st.columns([1.2, 0.8], gap="large")
        with left:
            st.markdown('<div class="section-title">Start with an employee profile</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-caption">Capture only the information needed for a consistent, model-supported assessment.</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="surface"><strong>Individual assessment</strong><br><span style="color:#71818c;font-size:.86rem">Enter employee context and the two model inputs, then review the recommendation and confidence.</span><br><br><strong>Batch evaluation</strong><br><span style="color:#71818c;font-size:.86rem">Upload a CSV to score a cohort in one pass and download the enriched results.</span></div>',
                unsafe_allow_html=True,
            )
            if assessments:
                st.markdown("#### Recent assessments")
                recent = pd.DataFrame(assessments[-5:][::-1])
                st.dataframe(
                    recent[["employee", "department", "experience", "performance", "decision"]],
                    use_container_width=True,
                    hide_index=True,
                )
        with right:
            st.markdown('<div class="section-title">Built for responsible use</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-caption">Keep people—not scores—at the center of every decision.</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="privacy-note"><strong>Human review required</strong><br>Use the model output as one signal in a broader review. Consider role expectations, growth opportunities, and documented evidence before acting.<br><br><strong>Focused inputs</strong><br>Only years of experience and performance score are sent to the model. Employee name and department are context for the reviewer, not prediction features.</div>',
                unsafe_allow_html=True,
            )

    with individual_tab:
        input_col, result_col = st.columns([1.1, 0.9], gap="large")
        with input_col:
            st.markdown('<div class="section-title">Employee profile</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-caption">Add the employee context and validated model inputs below.</div>', unsafe_allow_html=True)
            with st.form("individual_assessment"):
                employee_name = st.text_input("Employee name", placeholder="e.g. Alex Morgan")
                department = st.selectbox(
                    "Department",
                    ["Engineering", "Product", "Operations", "Sales", "Finance", "People", "Other"],
                )
                first, second = st.columns(2)
                with first:
                    experience_years = st.number_input(
                        "Years of experience", min_value=0.0, max_value=60.0, value=3.0, step=0.5
                    )
                with second:
                    performance_score = st.number_input(
                        "Performance score", min_value=0.0, max_value=100.0, value=75.0, step=0.5
                    )
                submitted = st.form_submit_button("Evaluate readiness", type="primary")

            if submitted:
                if not employee_name.strip():
                    st.error("Enter an employee name to create an assessment.")
                else:
                    features = pd.DataFrame(
                        [[experience_years, performance_score]], columns=EXPECTED_FEATURES
                    )
                    try:
                        prediction = model.predict(features)[0]
                        confidence = get_confidence(model, prediction, features)
                        ready = is_recommended(prediction)
                        assessment = {
                            "employee": employee_name.strip(),
                            "department": department,
                            "experience": experience_years,
                            "performance": performance_score,
                            "decision": "Ready for review" if ready else "Development recommended",
                            "recommended": ready,
                            "confidence": confidence,
                        }
                        st.session_state["assessments"].append(assessment)
                        st.session_state["latest_assessment"] = assessment
                    except (ValueError, TypeError, KeyError) as exc:
                        st.error(f"Assessment failed: {exc}")

        with result_col:
            assessment = st.session_state.get("latest_assessment")
            if assessment is None:
                st.markdown(
                    '<div class="surface"><div class="section-title">Assessment result</div><div class="section-caption">Your decision-support summary will appear here.</div><div style="height:8rem;display:flex;align-items:center;justify-content:center;border:1px dashed #dce4e8;border-radius:11px;color:#8a9aa4;font-size:.88rem">Awaiting employee profile</div></div>',
                    unsafe_allow_html=True,
                )
            else:
                ready = assessment["recommended"]
                confidence = assessment["confidence"]
                confidence_text = f"{confidence:.1%}" if confidence is not None else "Not provided by model"
                confidence_width = f"{confidence * 100:.1f}%" if confidence is not None else "0%"
                employee_display = escape(assessment["employee"])
                department_display = escape(assessment["department"])
                st.markdown(
                    f'<div class="result-card{"" if ready else " watch"}"><div class="result-label">Model recommendation · {employee_display}</div><div class="result-value">{"Ready for review" if ready else "Development recommended"}</div><div style="color:#71818c;font-size:.86rem">{department_display} · {assessment["experience"]:g} years experience · performance {assessment["performance"]:g}/100</div><div style="color:#71818c;font-size:.84rem;margin-top:.7rem">Model confidence <strong style="color:#172a3a">{confidence_text}</strong></div><div class="confidence-track"><div class="confidence-fill" style="width:{confidence_width}"></div></div></div>',
                    unsafe_allow_html=True,
                )
                st.info("Review this result alongside role requirements, manager feedback, and the employee's growth context.")

    with batch_tab:
        st.markdown('<div class="section-title">Evaluate an employee cohort</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-caption">Upload a CSV containing Experience_Years and Performance_Score. Other columns are preserved in the downloadable results.</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"], key="batch_upload")
        if uploaded_file is not None:
            try:
                raw_df = pd.read_csv(uploaded_file)
                features_df = prepare_features(raw_df)
                predictions = model.predict(features_df)
                result_df = raw_df.copy()
                result_df["prediction"] = predictions
                result_df["recommendation"] = [
                    "Ready for review" if is_recommended(value) else "Development recommended"
                    for value in predictions
                ]
                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(features_df)
                    for index, model_class in enumerate(model.classes_):
                        result_df[f"probability_{model_class}"] = probabilities[:, index].round(4)

                recommendation_count = sum(is_recommended(value) for value in predictions)
                metric1, metric2, metric3 = st.columns(3)
                metric1.metric("Employees evaluated", f"{len(result_df):,}")
                metric2.metric("Ready for review", f"{recommendation_count:,}")
                metric3.metric(
                    "Recommendation rate",
                    f"{recommendation_count / len(result_df):.1%}",
                )
                st.dataframe(result_df, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download evaluation results",
                    data=result_df.to_csv(index=False).encode("utf-8"),
                    file_name="promotion_evaluation.csv",
                    mime="text/csv",
                )
            except (pd.errors.ParserError, UnicodeDecodeError, ValueError, TypeError, KeyError) as exc:
                st.error(f"Batch evaluation failed: {exc}")


if __name__ == "__main__":
    main()
