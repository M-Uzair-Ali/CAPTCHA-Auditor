# CAPTCHA Strength Auditor and Bot-vs-Human Detector

NUML Machine Learning Lab, Open Ended Lab (Fall 2026). Defensive use only: only self-generated
or user-uploaded CAPTCHAs are attacked.

## Run order (from the project root)
    pip install -r requirements.txt
    # Pipeline A - CAPTCHA auditor
    python -m src.make_dataset --n 2000
    python -m src.build_features
    python -m src.train_solvers
    python -m src.kaggle_data && python -m src.eval_kaggle     # third dataset (Kaggle)
    # Pipeline B - bot detector (needs data/raw/simple_features.csv + semantic_features.csv)
    python -m src.bot_data
    python -m src.plot_bot_eda
    python -m src.bot_features
    python -m src.train_bot_models
    # Evaluation
    python -m src.significance
    python -m src.error_analysis
    # Application
    python -m streamlit run app/streamlit_app.py

## Build status
1. [x] Generator  2. [x] Preprocessing / segmentation / features  3. [x] Solvers + strength score
4. [x] Bot data  5. [x] Feature selection + bot models  6a. [x] Significance + error analysis
6c. [ ] One-factor-at-a-time CAPTCHA sweep  7. [x] Streamlit app

Optional: set CLOUDFLARE_API_TOKEN (Radar read access) to load the dashboard's Radar trends.
