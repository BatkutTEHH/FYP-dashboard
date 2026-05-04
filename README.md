# MindLens — Mental Health Social Media Analysis

NLP-powered classification, topic modelling, and explainability dashboard for mental health social media posts. Built as an FYP project at Asia Pacific University.

## Live demo

Deployed on Streamlit Community Cloud: https://fyp-dashboard-aahbve57gmrlukhxsx8a5c.streamlit.app/

## Local setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Models

- **Deployed**: LinearSVC (calibrated) on TF-IDF features
- **Compared**: SVM, Naive Bayes, XGBoost, Sentence-BERT + Logistic Regression
- **Best macro F1**: 0.654 on a held-out test set

## Methodology

CRISP-DM pipeline:
1. `01_preprocessing_and_eda.ipynb` — data cleaning, POS-aware lemmatization, EDA
2. `02_modeling.ipynb` — 8 model variants (4 families × base/tuned), full evaluation
3. `03_topics_explainability_deployment.ipynb` — LDA topic modelling, SHAP explainability, deployment artifact bundling

## Dataset

Combined_Data.csv from the [Sentiment Analysis for Mental Health](https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health) Kaggle dataset.

## Limitations

- TF-IDF deployed model cannot handle out-of-vocabulary slang or censored profanity
- Class imbalance (Personality disorder = 2.3% of dataset) limits minority-class recall
- Labels reflect source subreddit, not clinical annotation — see Section 6.2 of the report
