import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from imblearn.over_sampling import SMOTE
import joblib

# 1. Load the data
df = pd.read_csv('final_django_dataset.csv')

# 2. Separate features and target
# Drop the text columns (version, filepath) because the model only understands numbers
X = df[['loc', 'complexity', 'functions', 'classes']]
y = df['defect']

# 3. Split into Train and Test FIRST (80% train, 20% test)
# 'stratify=y' ensures the 71/28 ratio is kept in both sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 4. Apply SMOTE ONLY to the training data
print(f"Before SMOTE - Train set: {y_train.value_counts().to_dict()}")
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
print(f"After SMOTE - Train set: {y_train_resampled.value_counts().to_dict()}")

# 5. Train the Random Forest Model
# We set class_weight='balanced' as an extra safety measure
rf_model = RandomForestClassifier(n_estimators=100, max_depth=15, class_weight='balanced', random_state=42)
rf_model.fit(X_train_resampled, y_train_resampled)

# 6. Evaluate on the REAL Test set (Do NOT use SMOTE on the test set!)
y_pred = rf_model.predict(X_test)
y_prob = rf_model.predict_proba(X_test)[:, 1]

print("\n--- Evaluation on Real Test Data ---")
print(classification_report(y_test, y_pred))
print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 7. Save the model for Hajar's Flask backend
joblib.dump(rf_model, 'django_bug_predictor_v1.pkl')
print("\nModel saved as django_bug_predictor_v1.pkl")