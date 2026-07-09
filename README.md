# 🩺 Breast Cancer Diagnosis Predictor

An end-to-end machine learning project: train a classifier, serve it, and
interact with it through a web UI — the full path from raw data to a usable
application.

<img width="1898" height="922" alt="image" src="https://github.com/user-attachments/assets/1654eead-0d11-45d3-abcf-e8f0560d690a" />


🔗 **Live demo:  https://cancer-diagnosis-predictor-procet.streamlit.app/

## What it does

Given 30 measurements from a breast tumor biopsy (radius, texture, smoothness,
etc.), the model predicts whether the tumor is **benign** or **malignant**,
along with a confidence score. It's trained on the well-known
[Wisconsin Breast Cancer dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#breast-cancer-wisconsin-diagnostic-dataset)
(569 samples), reaching ~98% accuracy with a simple logistic regression model.

## Two ways to run this project

This repo intentionally includes two versions of the app, to show two
different things:

| | `app/streamlit_standalone.py` | `app/streamlit_app.py` |
|---|---|---|
| **What it shows** | A simple, self-contained deployment | A proper client-server architecture |
| **How it works** | Trains the model in-process and predicts locally — no network calls | Calls a separate FastAPI backend over HTTP for every prediction |
| **What you need to run it** | Just Streamlit | Both the FastAPI server *and* Streamlit, running at the same time |
| **Where it's deployed** | ✅ This is the version behind the live demo link above | Local / self-hosted only |

The standalone version exists because deploying a separate backend service
usually requires a hosting provider that asks for phone/card verification,
which isn't accessible everywhere. The API version stays in the repo because
it's the more realistic, production-style architecture — a real REST API
with request validation, a `/health` endpoint, and Swagger docs.

## Architecture (API version)

```
┌─────────────────┐      HTTP POST /predict      ┌──────────────────┐
│  Streamlit app   │ ────────────────────────────▶│   FastAPI backend │
│  (streamlit_app.  │◀──────────────────────────── │   (api/main.py)   │
│   py)             │        JSON response         │                   │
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
- **`src/schemas.py`** — shared Pydantic request/response models for the API.
- **`api/main.py`** — a FastAPI service that loads the trained pipeline and
  exposes `/predict` and `/health` endpoints.
- **`app/streamlit_app.py`** — browser UI that calls the FastAPI backend.
- **`app/streamlit_standalone.py`** — browser UI that trains/predicts locally,
  no backend required. **This is what's deployed live.**
- **`tests/`** — pytest tests for both the model logic and the API.

## Project structure

```
cancer-diagnosis-predictor/
├── src/
│   ├── train_model.py         # training pipeline
│   └── schemas.py             # shared Pydantic request/response models
├── api/
│   └── main.py                # FastAPI app
├── app/
│   ├── streamlit_app.py       # frontend that calls the FastAPI backend
│   └── streamlit_standalone.py # self-contained frontend (used for the live demo)
├── models/                    # generated: model.joblib, metrics.json, feature_names.json
├── tests/
│   ├── test_train_model.py
│   └── test_api.py
├── requirements.txt
├── Dockerfile
├── LICENSE
└── README.md
```

## Running it on your own machine

You'll need **Python 3.10+**.

### 1. Clone the repo and set up a virtual environment

```bash
git clone https://github.com/RamtinBabaei/cancer-diagnosis-predictor.git
cd cancer-diagnosis-predictor

python -m venv venv
venv\Scripts\Activate.ps1        # Windows PowerShell
# source venv/bin/activate       # macOS/Linux
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3a. Run the standalone version (simplest)

```bash
streamlit run app/streamlit_standalone.py
```

That's it — opens at `http://localhost:8501`, no other setup needed.

### 3b. Or run the full API + frontend version

Train the model first (creates `models/model.joblib`):

```bash
python src/train_model.py
```

Then, in **one terminal**, start the API:

```bash
uvicorn api.main:app --reload
```

Open **http://127.0.0.1:8000/docs** to try the interactive Swagger docs.

In a **second terminal** (same virtual environment), start the frontend:

```bash
streamlit run app/streamlit_app.py
```

Both must stay running at the same time for this version to work.

### 4. Run the tests

```bash
pytest -v
```

## Running the API with Docker

```bash
docker build -t cancer-diagnosis-api .
docker run -p 8000:8000 cancer-diagnosis-api
```

Then visit http://localhost:8000/docs.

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
- Add a GitHub Actions workflow to run `pytest` automatically on every push
- Containerize the Streamlit app as well and orchestrate both services with
  `docker-compose`, for anyone who does have access to a backend host

## License

[MIT License](LICENSE)
