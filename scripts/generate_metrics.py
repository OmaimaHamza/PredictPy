import pandas as pd
import joblib
import json
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, roc_curve, roc_auc_score)

# --- CONFIGURATION ---
DATASET_PATH = 'data/processed/final_django_dataset.csv' # Update if your path is different
MODEL_PATH = 'models/django_bug_predictor_v1.pkl'
OUTPUT_JSON = 'frontend/metrics.json' # Save it where the frontend can read it

print("1. Loading data and model...")
df = pd.read_csv(DATASET_PATH)
model = joblib.load(MODEL_PATH)

# Separate features and target
X = df[['loc', 'complexity', 'functions', 'classes']]
y = df['defect']

print("2. Recreating the exact Train/Test split (80/20)...")
# IMPORTANT: We must use the EXACT same random_state used during training
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("3. Evaluating model on the 20% real test data...")
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("4. Calculating metrics...")
# 1. Basic Metrics
metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred),
    "recall": recall_score(y_test, y_pred),
    "f1_score": f1_score(y_test, y_pred),
    "roc_auc": roc_auc_score(y_test, y_prob)
}

# 2. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
metrics["confusion_matrix"] = cm.tolist()

# 3. ROC Curve Data (for plotting in the frontend)
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
# We sample it down slightly so the JSON file isn't too huge
metrics["roc_curve"] = {
    "fpr": [round(float(x), 4) for x in fpr[::5]], 
    "tpr": [round(float(x), 4) for x in tpr[::5]]
}

# 4. Feature Importances (Optional but very cool for the report)
if hasattr(model, "feature_importances_"):
    importances = model.feature_importances_
    metrics["feature_importance"] = {
        "features": ["loc", "complexity", "functions", "classes"],
        "importance": [round(float(x), 4) for x in importances]
    }

print("5. Saving metrics to JSON...")
with open(OUTPUT_JSON, 'w') as f:
    json.dump(metrics, f, indent=4)

print(f"\nSuccess! Metrics saved to {OUTPUT_JSON}")
print("\n--- Quick Summary ---")
print(f"Accuracy: {metrics['accuracy']:.2f}")
print(f"Recall (Buggy): {metrics['recall']:.2f}")
print(f"ROC-AUC: {metrics['roc_auc']:.2f}")