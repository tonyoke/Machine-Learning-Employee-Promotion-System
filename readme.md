# Employee Performance Classifier (Streamlit)

An interactive Streamlit application for model-supported employee promotion readiness review. It serves a pre-trained scikit-learn classifier from `models/model.pkl` and presents results as decision support—not as an automatic employment decision.

## Features

- Responsive people analytics dashboard branded for Okezie, with a profile photo and optional portrait upload
- Overview of assessment activity for the current session
- Guided individual assessments with employee context, validated model inputs, and confidence when available
- Batch CSV scoring with input validation, recommendation summaries, and downloadable results
- Cached model loading and a compact model/input governance panel
- Human-review guidance throughout the workflow

The prediction model uses only `Experience_Years` and `Performance_Score`. Employee name and department are displayed for reviewer context and are not sent to the model.

## Local Setup

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py
```

The repository includes `models/model.pkl`. To regenerate it reproducibly:

```bash
python train_model.py
```

Set `MODEL_PATH` to load a model from another location:

```bash
MODEL_PATH=/absolute/path/to/model.pkl streamlit run app.py
```

For batch evaluation, upload a CSV containing `Experience_Years` and `Performance_Score` columns. The application accepts values from 0–60 years and 0–100 performance score; other columns are retained in the exported results.
