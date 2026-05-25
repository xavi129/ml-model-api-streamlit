# ML Model API Streamlit

End-to-end machine learning project with training code and a Streamlit interface for scoring churn risk. This repo is designed as the portfolio project that shows model development plus a usable product surface.

## Problem

Retention teams need a fast way to score a customer and decide whether outreach is worthwhile. This app trains a churn model and exposes a simple interactive UI for probability scoring.

## Approach

- Generate a reproducible customer churn dataset.
- Train a scikit-learn pipeline with preprocessing and classification.
- Save the model artifact locally.
- Serve predictions through a Streamlit app.

## Quickstart

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.train
streamlit run app.py
```

## Repository Structure

```text
.
├── data/
│   └── README.md
├── notebooks/
│   └── README.md
├── src/
│   ├── data.py
│   ├── predict.py
│   └── train.py
├── .gitignore
├── app.py
├── README.md
└── requirements.txt
```

## Interview Talking Points

- How the same preprocessing pipeline is used in training and inference.
- Why model artifacts are ignored by Git and regenerated from source.
- How to turn notebook work into a usable decision-support app.
- What would change for production deployment, monitoring, and retraining.

## Next Steps

- Add a FastAPI endpoint for batch scoring.
- Add model drift checks on new customer segments.
- Deploy the Streamlit app publicly.
