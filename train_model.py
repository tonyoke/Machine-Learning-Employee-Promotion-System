import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier


RANDOM_STATE = 42
MODEL_PATH = Path(__file__).resolve().parent / "models" / "model.pkl"


def build_training_data() -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)
    experience = rng.integers(0, 31, size=1500)
    performance = rng.integers(40, 101, size=1500)

    promotion_score = (
        0.055 * experience
        + 0.018 * performance
        + rng.normal(0, 0.35, size=1500)
    )
    promoted = (promotion_score >= 2.25).astype(int)

    return pd.DataFrame(
        {
            "Experience_Years": experience,
            "Performance_Score": performance,
            "Promoted": promoted,
        }
    )


def main() -> None:
    training_data = build_training_data()
    features = ["Experience_Years", "Performance_Score"]

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        class_weight="balanced",
    )
    model.fit(training_data[features], training_data["Promoted"])

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
