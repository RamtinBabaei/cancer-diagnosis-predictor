# 🩺 Breast Cancer Diagnosis Predictor

An end-to-end machine learning project: train a classifier, serve it through a
REST API, and interact with it through a web UI — the full path from raw data
to a usable application.

<p align="left">
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-blue.svg">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-green.svg">
</p>

## What it does

Given 30 measurements from a breast tumor biopsy (radius, texture, smoothness,
etc.), the model predicts whether the tumor is **benign** or **malignant**,
along with a confidence score. It's trained on the well-known
[Wisconsin Breast Cancer dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#breast-cancer-wisconsin-diagnostic-dataset)
(569 samples), reaching ~98% accuracy with a simple logistic regression model.

## Architecture

```
┌─────────────────┐      HTTP POST /predict      ┌──────────────────┐
│  Streamlit app   │ ────────────────────────────▶│   FastAPI backend │
│  (app/streamlit_  │◀──────────────────────────── │   (api/main.py)   │
│   app.py)         │        JSON response         │                   │
└─────────────────┘                              └────────┬──────────┘
                                                            │ loads
                                                            ▼
                                                  ┌──────────────────┐
                                                  │  Trained pipeline │
                                                  │  (models/model.   │
                                                  │   joblib)          │
                                                  └──────────────────┘
```

- **`src/train_model.py`** — loads the data, trains a scikit-learn pipeline
  (StandardScaler + LogisticRegression, or RandomForest), evaluates it, and
  saves the fitted pipeline + metrics to `models/`.
- **`api/main.py`** — a FastAPI service that loads the trained pipeline and
  exposes `/predict` and `/health` endpoints.
- **`app/streamlit_app.py`** — a browser UI with sliders for all 30 features
  that calls the API and displays the diagnosis.
- **`tests/`** — pytest tests for both the model logic and the API, with no
  manual setup required.

## Project structure

```
cancer-diagnosis-predictor/
├── src/
│   ├── train_model.py     # training pipeline
│   └── schemas.py         # shared Pydantic request/response models
├── api/
│   └── main.py            # FastAPI app
├── app/
│   └── streamlit_app.py   # Streamlit frontend
├── models/                # generated: model.joblib, metrics.json, feature_names.json
├── tests/
│   ├── test_train_model.py
│   └── test_api.py
├── requirements.txt
├── Dockerfile
└── README.md
```

## Running it on your own machine

You'll need **Python 3.10+**. These steps work the same on macOS, Linux, and
Windows (using `python` instead of `python3` on Windows, and `venv\Scripts\activate`
instead of `source venv/bin/activate`).

### 1. Clone the repo and set up a virtual environment

```bash
git clone https://github.com/<your-username>/cancer-diagnosis-predictor.git
cd cancer-diagnosis-predictor

python3 -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the model

This downloads nothing from the internet — the dataset ships with
scikit-learn — and takes a few seconds.

```bash
python src/train_model.py
```

You should see output like:

```
Training logistic_regression on 455 samples (30 features)...
Evaluation metrics: {'accuracy': 0.9825, 'precision': 0.9861, ...}
Artifacts saved to .../models
```

This creates `models/model.joblib`, `models/feature_names.json`, and
`models/metrics.json`.

### 4. Start the API (in one terminal)

```bash
uvicorn api.main:app --reload
```

Open **http://127.0.0.1:8000/docs** to see and try the interactive Swagger
documentation directly in your browser.

### 5. Start the Streamlit app (in a second terminal)

Keep the API running, open a **new terminal**, activate the same virtual
environment, and run:

```bash
streamlit run app/streamlit_app.py
```

This opens **http://localhost:8501** in your browser, where you can adjust
the sliders (or click "Load a random sample from the dataset" in the
sidebar) and click **Predict**.

### 6. Run the tests

```bash
pytest -v
```

## Running with Docker (API only)

```bash
docker build -t cancer-diagnosis-api .
docker run -p 8000:8000 cancer-diagnosis-api
```

Then visit http://localhost:8000/docs. (The Streamlit app still runs
separately with `streamlit run app/streamlit_app.py` and points at this API.)

## Notes

- This project is for **educational and portfolio purposes only** — it is
  not a medical device and should never be used for real diagnostic
  decisions.
- The dataset's features aren't raw images; they're numeric measurements
  already extracted from digitized biopsy images (radius, texture, etc.),
  which is why the model can work directly on tabular data.

## Possible extensions

- Add a second model (e.g. SVM or gradient boosting) and compare metrics
- Add SHAP or permutation-importance explanations to show *why* the model
  made a given prediction
- Containerize the Streamlit app as well, and orchestrate both services with
  `docker-compose`
- Add a GitHub Actions workflow to run `pytest` automatically on every push

## License

[MIT License](LICENSE)
