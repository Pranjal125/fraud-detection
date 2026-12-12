# Real-Time Fraud Detection System

A machine learning system that detects fraudulent credit card transactions in real-time. Built to demonstrate an end-to-end ML pipeline — from data processing and model training to real-time scoring and deployment.

## Problem

Payment systems must decide in milliseconds whether a transaction is fraudulent. Missed fraud causes financial losses; false alarms block legitimate customers. The core challenge is **severe class imbalance** — fraud makes up only ~0.17% of transactions — which makes naive models (and metrics like accuracy) useless.

## What This Project Does

- Trains a fraud classification model that handles extreme class imbalance
- Evaluates it with appropriate metrics (Precision, Recall, PR-AUC — not accuracy)
- Serves the model for real-time transaction scoring
- (Planned) Streams transactions through Kafka to simulate live traffic

## Results

Trained an XGBoost model on ~228K transactions, evaluated on ~57K unseen transactions:

| Metric | Score |
|--------|-------|
| **Recall (fraud)** | 0.84 — catches 84% of actual fraud |
| **Precision (fraud)** | 0.88 — 88% of flagged transactions are truly fraud |
| **PR-AUC** | 0.88 |
| **ROC-AUC** | 0.97 |

> Accuracy was 99.8%, but that's misleading given the imbalance — the meaningful metrics are Recall, Precision, and PR-AUC.

## Tech Stack & Why Each Component

| Component | Why it's used |
|-----------|---------------|
| **XGBoost** | Fraud scoring is a tabular classification problem; gradient-boosted trees are the industry standard |
| **MLflow** | Tracks experiments and model versions across training runs |
| **FastAPI** | Serves the trained model as a real-time scoring API |
| **Kafka** *(planned)* | Transactions arrive continuously; fraud must be caught in real-time |
| **Spark Structured Streaming** *(planned)* | Computes real-time features from the transaction stream |
| **Docker** | Containerizes the application for reproducible deployment |

## Dataset

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — ~284,000 real anonymized transactions, with only 492 (0.17%) labeled as fraud. Features are PCA-anonymized (V1–V28) plus Time and Amount.

## Handling Class Imbalance

Fraud is extremely rare, so the project:
- Uses `scale_pos_weight` (~577) in XGBoost to weight the rare fraud class
- Evaluates with **PR-AUC, Precision, and Recall** instead of accuracy
- Stratifies the train/test split to preserve the fraud ratio

## Progress

### Phase 1 — Model Training & Serving (in progress)
- [x] Project setup (environment, structure, dependencies)
- [x] Data loading and exploration
- [x] Analyzed class imbalance (0.17% fraud)
- [x] Train/test split (stratified)
- [x] Train XGBoost model with imbalance handling
- [x] Evaluate with PR-AUC, Precision, Recall (PR-AUC: 0.88)
- [ ] Track experiments with MLflow
- [ ] Save trained model
- [ ] Serve model via FastAPI
- [ ] Simple dashboard

### Phase 2 — Streaming (planned)
- [ ] Kafka ingestion of transactions
- [ ] Spark Structured Streaming for real-time features
- [ ] Great Expectations for data validation

### Phase 3 — Deployment (planned)
- [ ] Dockerize the application
- [ ] Deploy to AWS with Terraform (IaC)

## Project Structure

```
fraud-detection/
├── data/            # dataset (gitignored — too large)
├── notebooks/       # data exploration
├── src/             # training and API code
├── models/          # trained models (gitignored)
├── requirements.txt
└── README.md
```

## Setup

1. Clone the repository
   ```bash
   git clone https://github.com/Pranjal125/fraud-detection.git
   cd fraud-detection
   ```

2. Create and activate a virtual environment
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```

4. Download the dataset from Kaggle and place `creditcard.csv` in the `data/` folder

5. Train the model
   ```bash
   python src/train.py
   ```

## Status

🚧 **In active development** — Phase 1 (model training complete; serving in progress).