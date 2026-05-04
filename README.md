# FraudGuard — Credit Card Fraud Detection System

I built this project to understand how real fraud detection systems work — not just train a model, but actually deploy it with a live dashboard that financial teams could use.

![Python](https://img.shields.io/badge/Python-3.10-blue) ![Flask](https://img.shields.io/badge/Flask-3.x-lightgrey) ![XGBoost](https://img.shields.io/badge/XGBoost-1.7.6-green) ![SHAP](https://img.shields.io/badge/Explainability-SHAP-orange)

---

## Dashboard

![FraudGuard Dashboard](dashboard.png)

---

## The Problem I Was Solving

Credit card fraud datasets are brutally imbalanced — only 0.17% of transactions are fraudulent. A naive model just predicts "legit" for everything and gets 99.8% accuracy while being completely useless. The real challenge is catching fraud without drowning analysts in false alarms.

That's what this project is actually about.

---

## What I Built

- Trained XGBoost on 284,000+ real anonymized transactions
- Used **SMOTE** to handle the class imbalance problem properly
- Built a **Flask REST API** so the model can serve predictions in real time
- Designed a **live fintech dashboard** that auto-refreshes every 10 seconds
- Added **SHAP explainability** — so you can see *why* a transaction was flagged, not just *that* it was flagged

---

## Model Performance

| Metric | Score |
|--------|-------|
| ROC-AUC | 0.9782 |
| F1 Score (fraud class) | 0.6515 |
| Precision | 0.5181 |
| Recall | **0.8776** |

I deliberately optimized for **recall** over precision. In fraud detection, missing a real fraud (false negative) is far more costly than flagging a legitimate transaction for review (false positive). The model catches ~88% of actual fraud cases.

---

## Project Structure

```
fraud-detection/
├── creditcard.csv          ← download from Kaggle (not in repo)
├── model.py                ← training pipeline + SHAP generation
├── app.py                  ← Flask API + live transaction engine
├── templates/
│   └── index.html          ← dark fintech dashboard
├── static/
│   └── shap_plot.png       ← generated after training
├── fraud_model.pkl         ← saved model (generated, not in repo)
├── scaler.pkl              ← feature scaler (generated, not in repo)
├── requirements.txt
└── README.md
```

---

## Running It Yourself

### 1. Clone & install dependencies

```bash
git clone https://github.com/YOUR_USERNAME/fraud-detection
cd fraud-detection
pip install -r requirements.txt
```

### 2. Download the dataset

Get `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and drop it in the project root.

### 3. Train the model

```bash
python model.py
```

This takes about 5–10 minutes. When done, you'll see F1/AUC printed and three files generated: `fraud_model.pkl`, `scaler.pkl`, `shap_plot.png`.

### 4. Launch the dashboard

```bash
# Windows
mkdir static
copy shap_plot.png static\

# Mac/Linux
mkdir -p static && cp shap_plot.png static/

python app.py
```

Open [http://localhost:5000](http://localhost:5000) and you'll see the live dashboard.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/predict` | Takes 28 V-features + Amount + Time, returns fraud probability |
| `GET` | `/transactions` | Returns last 20 transactions with fraud labels |
| `GET` | `/health` | Confirms model is loaded and ready |

### Sample prediction call

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [0.1, -1.2, 0.8, ..., 149.62]}'
```

```json
{
  "fraud": true,
  "probability": 0.91,
  "status": "FLAGGED"
}
```

---

## Dashboard Features

- **4 KPI cards** — transactions monitored, fraud detected, fraud rate, avg risk score
- **Risk gauge** — live doughnut chart showing current fraud probability
- **Transaction feed** — every row shows merchant, amount, risk score bar, and a color-coded CLEAR/FRAUD badge
- **SHAP feature importance** — shows which transaction features drive the model's decisions
- **Auto-refreshes every 10 seconds** — simulates a real monitoring environment

---

## What I Learned

The hardest part wasn't the model — it was understanding *why* SMOTE works, and why accuracy is a misleading metric for imbalanced problems. SHAP was the most interesting addition: being able to explain a fraud flag in terms of specific features is what makes a model actually useful in production, not just impressive on paper.

---

## Tech Stack

`Python` · `XGBoost 1.7.6` · `Scikit-learn` · `imbalanced-learn (SMOTE)` · `SHAP` · `Flask` · `Chart.js` · `HTML/CSS`

---

## Dataset

[Credit Card Fraud Detection — Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
Anonymized European cardholder transactions, September 2013. 284,807 transactions, 492 confirmed frauds.

---
