import os
import random
from datetime import datetime, timedelta

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

model  = None
scaler = None

def load_model():
    global model, scaler
    model_path  = os.environ.get('MODEL_PATH',  'fraud_model.pkl')
    scaler_path = os.environ.get('SCALER_PATH', 'scaler.pkl')
    try:
        model  = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        print(f"model loaded from {model_path}")
    except FileNotFoundError:
        print("no model found — run model.py first")

load_model()


MERCHANTS = [
    'Amazon', 'Walmart', 'Starbucks', 'Shell', 'Netflix',
    'Uber', 'Delta Airlines', 'Best Buy', 'Apple Store',
    'ATM Withdrawal', 'Foreign Transfer', 'Crypto Exchange',
]

# these are rough stats from the actual dataset
AMOUNT_MEAN = 88.35
AMOUNT_STD  = 250.12
TIME_MEAN   = 94813.0
TIME_STD    = 47488.0

def fake_transaction():
    # fraud transactions in this dataset tend to have extreme V1, V4, V11 values
    is_fraud = random.random() < 0.15

    if is_fraud:
        v = np.random.normal(0, 2.5, 28)
        v[0]  *= -2
        v[3]  *= 3
        v[10] *= -2
        amount = random.uniform(500, 5000)
    else:
        v = np.random.normal(0, 1.0, 28)
        amount = random.uniform(1, 300)

    time_val      = random.uniform(0, 172800)
    amount_scaled = (amount - AMOUNT_MEAN) / AMOUNT_STD
    time_scaled   = (time_val - TIME_MEAN) / TIME_STD

    feat = np.concatenate([v, [amount_scaled, time_scaled]]).reshape(1, -1)

    if model is not None:
        prob = float(model.predict_proba(feat)[0][1])
    else:
        prob = random.uniform(0.65, 0.95) if is_fraud else random.uniform(0.01, 0.2)

    ts = datetime.now() - timedelta(seconds=random.randint(0, 600))
    return {
        'id':          f'TXN{random.randint(100000, 999999)}',
        'timestamp':   ts.strftime('%Y-%m-%d %H:%M:%S'),
        'merchant':    random.choice(MERCHANTS),
        'amount':      round(amount, 2),
        'probability': round(prob, 4),
        'fraud': is_fraud,
        'status': 'FRAUD' if is_fraud else ('SUSPICIOUS' if prob > 0.2 else 'CLEAR'),
        'features':    feat.flatten().tolist(),
    }


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'model not loaded'}), 503

    body = request.get_json(force=True)
    if not body or 'features' not in body:
        return jsonify({'error': "expected json with 'features' key"}), 400

    feats = body['features']

    # allow passing 28 V-features + amount/time separately
    if len(feats) == 28:
        amount   = float(body.get('amount', 0))
        time_val = float(body.get('time',   0))
        feats    = feats + [
            (amount   - AMOUNT_MEAN) / AMOUNT_STD,
            (time_val - TIME_MEAN)   / TIME_STD,
        ]

    if len(feats) != 30:
        return jsonify({'error': f'need 30 features, got {len(feats)}'}), 400

    prob     = float(model.predict_proba(np.array(feats).reshape(1, -1))[0][1])
    is_fraud = prob > 0.5

    return jsonify({
        'fraud':       is_fraud,
        'probability': round(prob, 6),
        'status':      'FRAUD' if is_fraud else ('SUSPICIOUS' if prob > 0.3 else 'CLEAR'),
    })


@app.route('/transactions')
def transactions():
    n          = min(int(request.args.get('n', 20)), 100)
    fraud_only = 'fraud_only' in request.args

    txns = sorted(
        [fake_transaction() for _ in range(n)],
        key=lambda t: t['timestamp'],
        reverse=True
    )

    if fraud_only:
        txns = [t for t in txns if t['fraud']]

    fraud_count = sum(1 for t in txns if t['fraud'])
    avg_prob    = round(sum(t['probability'] for t in txns) / len(txns), 4) if txns else 0

    return jsonify({
        'transactions':    txns,
        'total':           len(txns),
        'fraud_count':     fraud_count,
        'fraud_rate':      round(fraud_count / len(txns), 4) if txns else 0,
        'avg_probability': avg_prob,
        'generated_at':    datetime.now().isoformat(),
    })


@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'model_loaded': model is not None})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)