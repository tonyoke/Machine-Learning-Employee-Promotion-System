# Employee Performance Classifier (Streamlit)

Industry-ready Streamlit web application serving a pre-trained scikit-learn `RandomForestClassifier` (`models/model.pkl`).

## Features

- Professional, responsive People Analytics interface
- Executive-style model governance sidebar
- Individual promotion-readiness assessment with confidence indicator
- Cached model loading via `@st.cache_resource`
- Batch CSV scoring with downloadable results
- Schema and numeric validation prior to inference

## Local Setup

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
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