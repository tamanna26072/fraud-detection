import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    roc_auc_score, classification_report, confusion_matrix
)
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import shap
import warnings
warnings.filterwarnings('ignore')

#1. LOAD DATA 
print("[1/6] Loading dataset...")
df = pd.read_csv("creditcard.csv")
print(f"      Shape: {df.shape}")
print(f"      Fraud rate: {df['Class'].mean()*100:.4f}%")
print(f"      Class counts:\n{df['Class'].value_counts()}\n")


#2. PREPROCESS 
print("[2/6] Preprocessing...")
# Scale Amount and Time (V1-V28 already PCA-transformed)
scaler = StandardScaler()
df['Amount_scaled'] = scaler.fit_transform(df[['Amount']])
df['Time_scaled']   = scaler.fit_transform(df[['Time']])
feature_cols = [f'V{i}' for i in range(1, 29)] + ['Amount_scaled', 'Time_scaled']
X = df[feature_cols].values
y = df['Class'].values
# Save scaler for API use
joblib.dump(scaler, 'scaler.pkl')
print(f"      Features: {X.shape[1]}")


#3. SPLIT 

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"      Train: {X_train.shape[0]} | Test: {X_test.shape[0]}\n")


#4. SMOTE 

print("[3/6] Applying SMOTE to handle class imbalance...")
sm = SMOTE(random_state=42, k_neighbors=5)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
print(f"      Before SMOTE: {np.bincount(y_train)}")
print(f"      After  SMOTE: {np.bincount(y_train_res)}\n")


#5. TRAIN XGBOOST 

print("[4/6] Training XGBoost classifier...")
model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    use_label_encoder=False,
    eval_metric='logloss',
    random_state=42,
    n_jobs=-1,
    tree_method='hist'   # fast on CPU
)
model.fit(
    X_train_res, y_train_res,
    eval_set=[(X_test, y_test)],
    verbose=False
)
print("      Training complete.\n")


#6. EVALUATE 

print("[5/6] Evaluating on test set...")
y_pred      = model.predict(X_test)
y_prob      = model.predict_proba(X_test)[:, 1]

f1        = f1_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall    = recall_score(y_test, y_pred)
roc_auc   = roc_auc_score(y_test, y_prob)

print(f"\n{'='*45}")
print(f"  {'Metric':<20} {'Score':>10}")
print(f"{'─'*45}")
print(f"  {'F1 Score':<20} {f1:>10.4f}")
print(f"  {'Precision':<20} {precision:>10.4f}")
print(f"  {'Recall':<20} {recall:>10.4f}")
print(f"  {'ROC-AUC':<20} {roc_auc:>10.4f}")
print(f"{'='*45}\n")

print("  Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Legit', 'Fraud']))

cm = confusion_matrix(y_test, y_pred)
print(f"  Confusion Matrix:\n{cm}\n")


#7. SAVE MODEL 
print("[6/6] Saving model and generating SHAP plot...")
joblib.dump(model, 'fraud_model.pkl')
print("      Saved: fraud_model.pkl")


#8. SHAP PLOT 

feature_names = [f'V{i}' for i in range(1, 29)] + ['Amount_scaled', 'Time_scaled']

# Use a sample for speed
sample_size = min(500, X_test.shape[0])
X_sample = X_test[:sample_size]

explainer   = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_sample)

plt.figure(figsize=(10, 8))
plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(10, 8))
fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#0d1117')

shap.summary_plot(
    shap_values,
    X_sample,
    feature_names=feature_names,
    plot_type="bar",
    show=False,
    color='#e63946'
)

plt.title("SHAP Feature Importance — Fraud Detection", 
          color='white', fontsize=14, pad=15)
plt.tight_layout()
plt.savefig('shap_plot.png', dpi=150, bbox_inches='tight',
            facecolor='#0d1117', edgecolor='none')
plt.close()
print("      Saved: shap_plot.png")

print("\n✓ Pipeline complete.")
print("  fraud_model.pkl  → load for inference")
print("  scaler.pkl       → preprocess Amount/Time")
print("  shap_plot.png    → embed in dashboard")