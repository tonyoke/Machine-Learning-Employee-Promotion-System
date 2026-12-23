from pathlib import Path
import os

import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = Path(
    os.environ.get("MODEL_PATH", Path(__file__).resolve().parent / "models" / "model.pkl")
).expanduser()
EXPECTED_FEATURES = ["Experience_Years", "Performance_Score"]

st.set_page_config(
    page_title="People Intelligence | Promotion Analytics",
    page_icon="📊",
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

    features = df[EXPECTED_FEATURES].apply(pd.to_numeric, errors="coerce")
    if features.isna().any().any():
        raise ValueError("All feature values must be valid numeric values.")
    return features


def apply_theme() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Manrope:wght@700;800&display=swap');

        html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
        .stApp {
            background: linear-gradient(135deg, #07111f 0%, #0d1b2e 55%, #10243d 100%);
        }
        [data-testid="stSidebar"] {
            background: rgba(6, 17, 31, 0.96);
            border-right: 1px solid rgba(148, 163, 184, 0.12);
        }
        [data-testid="stSidebar"] * { color: #dbe7f5; }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stToolbar"] { right: 1.25rem; }
        .block-container {
            max-width: 1180px;
            padding-top: 2.25rem;
            padding-bottom: 3rem;
        }
        .brand-eyebrow {
            color: #7dd3fc;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            margin-bottom: 0.4rem;
        }
        .hero-title {
            color: #f8fafc;
            font-family: 'Manrope', sans-serif;
            font-size: clamp(2rem, 4vw, 3.25rem);
            font-weight: 800;
            letter-spacing: -0.04em;
            line-height: 1.05;
            margin: 0;
        }
        .hero-subtitle {
            color: #94a3b8;
            font-size: 1rem;
            margin-top: 0.75rem;
        }
        .topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 1.8rem;
        }
        .status-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            background: rgba(16, 185, 129, 0.1);
            border: 1px solid rgba(16, 185, 129, 0.25);
            color: #6ee7b7;
            border-radius: 999px;
            padding: 0.48rem 0.75rem;
            font-size: 0.78rem;
            font-weight: 700;
        }
        .status-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #34d399;
            box-shadow: 0 0 12px #34d399;
        }
        .panel {
            background: rgba(15, 31, 52, 0.88);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 16px;
            box-shadow: 0 18px 45px rgba(2, 8, 23, 0.24);
            padding: 1.35rem;
        }
        .panel-title {
            color: #f1f5f9;
            font-size: 1rem;
            font-weight: 700;
            margin-bottom: 0.15rem;
        }
        .panel-caption {
            color: #8fa3ba;
            font-size: 0.82rem;
            margin-bottom: 1.15rem;
        }
        [data-testid="stMetric"] {
            background: rgba(15, 31, 52, 0.88);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 14px;
            padding: 1rem 1.15rem;
        }
        [data-testid="stMetricLabel"] { color: #94a3b8; }
        [data-testid="stMetricValue"] { color: #f8fafc; }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.25rem;
            background: rgba(15, 31, 52, 0.7);
            border: 1px solid rgba(148, 163, 184, 0.12);
            border-radius: 12px;
            padding: 0.3rem;
            width: fit-content;
        }
        .stTabs [data-baseweb="tab"] {
            height: 42px;
            color: #94a3b8;
            border-radius: 8px;
            padding: 0 1rem;
        }
        .stTabs [aria-selected="true"] {
            background: #2563eb;
            color: #ffffff;
        }
        .stTabs [data-baseweb="tab-highlight"] { background: transparent; }
        .stTabs [data-baseweb="tab-border"] { background: transparent; }
        label[data-testid="stWidgetLabel"] p {
            color: #cbd5e1;
            font-size: 0.82rem;
            font-weight: 600;
        }
        [data-testid="stNumberInput"] input {
            background: #091728;
            color: #f8fafc;
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 10px;
        }
        .stButton > button {
            background: linear-gradient(135deg, #2563eb, #4f46e5);
            color: #fff;
            border: 0;
            border-radius: 10px;
            height: 44px;
            padding: 0 1.35rem;
            font-weight: 700;
            box-shadow: 0 10px 24px rgba(37, 99, 235, 0.22);
        }
        .stButton > button:hover {
            border: 0;
            background: linear-gradient(135deg, #3b82f6, #6366f1);
            color: #fff;
        }
        [data-testid="stFileUploader"] section {
            background: rgba(9, 23, 40, 0.75);
            border: 1px dashed rgba(125, 211, 252, 0.35);
            border-radius: 14px;
        }
        [data-testid="stDataFrame"] {
            border: 1px solid rgba(148, 163, 184, 0.12);
            border-radius: 12px;
            overflow: hidden;
        }
        .result-card {
            border-radius: 16px;
            padding: 1.35rem;
            margin-top: 0.4rem;
            border: 1px solid rgba(52, 211, 153, 0.24);
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.14), rgba(15, 31, 52, 0.72));
        }
        .result-card.watch {
            border-color: rgba(251, 191, 36, 0.28);
            background: linear-gradient(135deg, rgba(245, 158, 11, 0.13), rgba(15, 31, 52, 0.72));
        }
        .result-label {
            color: #94a3b8;
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            font-weight: 700;
        }
        .result-value {
            color: #f8fafc;
            font-family: 'Manrope', sans-serif;
            font-size: 1.65rem;
            font-weight: 800;
            margin: 0.25rem 0;
        }
        .confidence-track {
            height: 8px;
            border-radius: 999px;
            background: rgba(148, 163, 184, 0.16);
            overflow: hidden;
            margin-top: 0.85rem;
        }
        .confidence-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #10b981, #38bdf8);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


apply_theme()


def main() -> None:
    try:
        model = load_model(MODEL_PATH)
    except Exception as exc:
        st.error(f"Failed to load model: {exc}")
        st.stop()

    model_features = list(getattr(model, "feature_names_in_", EXPECTED_FEATURES))
    classes = list(getattr(model, "classes_", [0, 1]))

    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 0.15rem 0 1.35rem;">
                <div style="color:#60a5fa;font-size:.72rem;font-weight:800;letter-spacing:.14em;">PEOPLE OPS</div>
                <div style="color:#f8fafc;font-family:'Manrope',sans-serif;font-size:1.25rem;font-weight:800;margin-top:.25rem;">Talent Intelligence</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("### Model Governance")
        st.caption("Live inference environment")
        st.metric("Algorithm", type(model).__name__)
        st.metric("Decision Trees", getattr(model, "n_estimators", "N/A"))
        st.metric("Input Features", len(model_features))
        st.divider()
        st.markdown("**Input schema**")
        for feature in model_features:
            st.code(feature)
        st.divider()
        st.caption("Predictions support decisions; they do not replace manager review.")

    st.markdown(
        """
        <div class="topbar">
            <div>
                <div class="brand-eyebrow">People Analytics / Decision Support</div>
                <h1 class="hero-title">Promotion Readiness</h1>
                <div class="hero-subtitle">Employee performance classification and workforce insights</div>
            </div>
            <div class="status-badge"><span class="status-dot"></span>Model operational</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_single, tab_batch = st.tabs(["Individual Assessment", "Batch Evaluation"])

    with tab_single:
        col_input, col_result = st.columns([1.25, 0.75], gap="large")

        with col_input:
            st.markdown(
                '<div class="panel-title">Employee profile</div>'
                '<div class="panel-caption">Enter the validated factors used by the model.</div>',
                unsafe_allow_html=True,
            )
            input_col1, input_col2 = st.columns(2)
            with input_col1:
                experience_years = st.number_input(
                    "Years of experience",
                    min_value=0.0,
                    max_value=60.0,
                    value=3.0,
                    step=0.5,
                )
            with input_col2:
                performance_score = st.number_input(
                    "Performance score",
                    min_value=0.0,
                    max_value=100.0,
                    value=75.0,
                    step=0.5,
                )

            if st.button("Run assessment", type="primary", use_container_width=False):
                input_df = pd.DataFrame(
                    [[experience_years, performance_score]],
                    columns=EXPECTED_FEATURES,
                )
                prediction = model.predict(input_df)[0]
                st.session_state["prediction"] = prediction

                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(input_df)[0]
                    class_probabilities = dict(zip(classes, probabilities))
                    st.session_state["confidence"] = float(class_probabilities[prediction])
                else:
                    st.session_state["confidence"] = None

        with col_result:
            prediction = st.session_state.get("prediction")
            confidence = st.session_state.get("confidence")

            if prediction is None:
                st.markdown(
                    """
                    <div class="panel">
                        <div class="panel-title">Assessment result</div>
                        <div class="panel-caption">Run an assessment to generate a decision-ready result.</div>
                        <div style="height:7.5rem;display:flex;align-items:center;justify-content:center;border:1px solid rgba(148,163,184,.10);border-radius:12px;color:#64748b;font-size:.86rem;">
                            Awaiting employee profile
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                ready = str(prediction) in {"1", "True", "Promoted", "Yes"}
                label = "Promotion recommended" if ready else "Additional development"
                card_class = "result-card" if ready else "result-card watch"
                confidence_text = (
                    f"{confidence:.1%}" if confidence is not None else "Not available"
                )
                confidence_width = f"{confidence * 100:.1f}%" if confidence is not None else "0%"

                st.markdown(
                    f"""
                    <div class="{card_class}">
                        <div class="result-label">Model decision</div>
                        <div class="result-value">{label}</div>
                        <div style="color:#94a3b8;font-size:.82rem;">Confidence <strong style="color:#f8fafc;">{confidence_text}</strong></div>
                        <div class="confidence-track"><div class="confidence-fill" style="width:{confidence_width};"></div></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with tab_batch:
        st.markdown(
            '<div class="panel-title">Workforce batch evaluation</div>'
            '<div class="panel-caption">Upload a CSV with Experience_Years and Performance_Score columns.</div>',
            unsafe_allow_html=True,
        )
        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type=["csv"],
            label_visibility="collapsed",
        )

        if uploaded_file is not None:
            try:
                raw_df = pd.read_csv(uploaded_file)
                features_df = prepare_features(raw_df)
                predictions = model.predict(features_df)

                result_df = raw_df.copy()
                result_df["prediction"] = predictions

                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(features_df)
                    for index, cls in enumerate(classes):
                        result_df[f"probability_{cls}"] = probabilities[:, index].round(4)

                metric_col1, metric_col2, metric_col3 = st.columns(3)
                metric_col1.metric("Records evaluated", f"{len(result_df):,}")
                promoted_count = sum(
                    str(value) in {"1", "True", "Promoted", "Yes"}
                    for value in result_df["prediction"]
                )
                metric_col2.metric("Recommendations", f"{promoted_count:,}")
                metric_col3.metric(
                    "Recommendation rate",
                    f"{promoted_count / len(result_df):.1%}" if len(result_df) else "0%",
                )

                st.dataframe(result_df, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download evaluation",
                    data=result_df.to_csv(index=False).encode("utf-8"),
                    file_name="promotion_evaluation.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(f"Batch evaluation failed: {exc}")


if __name__ == "__main__":
    main()
