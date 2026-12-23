from pathlib import Path
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path(
    os.environ.get("MODEL_PATH", Path(__file__).resolve().parent / "models" / "model.pkl")
).expanduser()
EXPECTED_FEATURES = ["Experience_Years", "Performance_Score"]

st.set_page_config(
    page_title="Performance Classifier",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading model artifact...")
def load_model(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found at: {path}")
    model = joblib.load(path)
    if not hasattr(model, "predict"):
        raise ValueError("Loaded object does not implement predict().")
    return model


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    missing = [col for col in EXPECTED_FEATURES if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    features = df[EXPECTED_FEATURES].apply(pd.to_numeric, errors="coerce")
    if features.isna().any().any():
        raise ValueError("All feature values must be valid numeric values with no NaNs.")
    return features


def main() -> None:
    st.title("Employee Performance Classifier")
    st.caption("RandomForestClassifier inference app deployed with Streamlit.")

    try:
        model = load_model(MODEL_PATH)
    except Exception as exc:
        st.error(f"Failed to load model: {exc}")
        st.stop()

    model_features = list(getattr(model, "feature_names_in_", EXPECTED_FEATURES))
    classes = list(getattr(model, "classes_", [0, 1]))

    with st.sidebar:
        st.header("Model Metadata")
        st.write(f"**Estimator:** `{type(model).__name__}`")
        st.write(f"**Trees:** `{getattr(model, 'n_estimators', 'N/A')}`")
        st.write(f"**Features:** `{', '.join(model_features)}`")
        st.write(f"**Classes:** `{classes}`")

    tab_single, tab_batch = st.tabs(["Single Prediction", "Batch CSV Scoring"])

    with tab_single:
        col1, col2 = st.columns(2)
        with col1:
            experience_years = st.number_input(
                "Experience_Years",
                min_value=0.0,
                max_value=60.0,
                value=3.0,
                step=0.5,
            )
        with col2:
            performance_score = st.number_input(
                "Performance_Score",
                min_value=0.0,
                max_value=100.0,
                value=75.0,
                step=0.5,
            )

        if st.button("Predict", type="primary"):
            input_df = pd.DataFrame(
                [[experience_years, performance_score]],
                columns=EXPECTED_FEATURES,
            )
            prediction = model.predict(input_df)[0]
            st.success(f"Predicted Class: **{prediction}**")

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(input_df)[0]
                prob_df = pd.DataFrame(
                    {"Class": classes, "Probability": np.round(probs, 4)}
                )
                st.dataframe(prob_df, use_container_width=True, hide_index=True)

    with tab_batch:
        st.write(
            "Upload a CSV containing `Experience_Years` and `Performance_Score` columns."
        )
        uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

        if uploaded_file is not None:
            try:
                raw_df = pd.read_csv(uploaded_file)
                features_df = prepare_features(raw_df)
                preds = model.predict(features_df)

                result_df = raw_df.copy()
                result_df["prediction"] = preds

                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(features_df)
                    for idx, cls in enumerate(classes):
                        result_df[f"prob_{cls}"] = np.round(probs[:, idx], 4)

                st.dataframe(result_df, use_container_width=True, hide_index=True)
                st.download_button(
                    label="Download Predictions CSV",
                    data=result_df.to_csv(index=False).encode("utf-8"),
                    file_name="predictions.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(f"Batch scoring failed: {exc}")


if __name__ == "__main__":
    main()