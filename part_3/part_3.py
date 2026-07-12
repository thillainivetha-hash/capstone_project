# part3_models.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# --- Load dataset ---
df = pd.read_csv("cleaned_data.csv")
print("Dataset loaded with shape:", df.shape)

# --- Define classification target ---
y_clf = df["treatment"].map({"Yes":1, "No":0})  # binary target
X = df.drop(columns=["leave", "treatment"])

# --- Ordinal encoding for ordered categories ---
ordinal_maps = {
    "work_interfere": {"Never":0, "Rarely":1, "Sometimes":2, "Often":3, "Unknown":-1},
    "mental_health_consequence": {"No":0, "Maybe":1, "Yes":2, "Don't know":-1},
    "phys_health_consequence": {"No":0, "Maybe":1, "Yes":2, "Don't know":-1}
}
for col, mapping in ordinal_maps.items():
    if col in df.columns:
        df[col] = df[col].map(mapping)

# --- One-hot encode nominal features ---
X = pd.get_dummies(X, drop_first=True)

# --- Train-test split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y_clf, test_size=0.2, random_state=42
)

# --- Scaling ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- Task 1: Decision Tree Baseline ---
dt_baseline = DecisionTreeClassifier(random_state=42)  # unconstrained tree
dt_baseline.fit(X_train_scaled, y_train)

train_acc = dt_baseline.score(X_train_scaled, y_train)
test_acc = dt_baseline.score(X_test_scaled, y_test)

print("\n=== Decision Tree Baseline ===")
print("Training Accuracy:", train_acc)
print("Test Accuracy:", test_acc)

# --- Task 2: Controlled Decision Tree ---
dt_controlled = DecisionTreeClassifier(max_depth=5, min_samples_split=20, random_state=42)
dt_controlled.fit(X_train_scaled, y_train)

train_acc_ctrl = dt_controlled.score(X_train_scaled, y_train)
test_acc_ctrl = dt_controlled.score(X_test_scaled, y_test)

print("\n=== Controlled Decision Tree (max_depth=5, min_samples_split=20) ===")
print("Training Accuracy:", train_acc_ctrl)
print("Test Accuracy:", test_acc_ctrl)


# --- Task 3: Gini vs Entropy Comparison ---
from sklearn.tree import DecisionTreeClassifier

# Gini criterion
dt_gini = DecisionTreeClassifier(max_depth=5, criterion="gini", random_state=42)
dt_gini.fit(X_train_scaled, y_train)
test_acc_gini = dt_gini.score(X_test_scaled, y_test)

# Entropy criterion
dt_entropy = DecisionTreeClassifier(max_depth=5, criterion="entropy", random_state=42)
dt_entropy.fit(X_train_scaled, y_train)
test_acc_entropy = dt_entropy.score(X_test_scaled, y_test)

print("\n=== Gini vs Entropy Comparison ===")
print("Test Accuracy (Gini):", test_acc_gini)
print("Test Accuracy (Entropy):", test_acc_entropy)


# --- Task 4: Random Forest ---
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

rf_clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
rf_clf.fit(X_train_scaled, y_train)

train_acc_rf = rf_clf.score(X_train_scaled, y_train)
test_acc_rf = rf_clf.score(X_test_scaled, y_test)
roc_auc_rf = roc_auc_score(y_test, rf_clf.predict_proba(X_test_scaled)[:,1])

print("\n=== Random Forest Classifier ===")
print("Training Accuracy:", train_acc_rf)
print("Test Accuracy:", test_acc_rf)
print("ROC-AUC:", roc_auc_rf)

# Feature importance
importances = pd.Series(rf_clf.feature_importances_, index=X.columns)
top5 = importances.nlargest(5)
print("\nTop 5 Features by Importance:")
print(top5)


# --- Task 4a: Gradient Boosting ---
from sklearn.ensemble import GradientBoostingClassifier

gb_clf = GradientBoostingClassifier(
    n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42
)
gb_clf.fit(X_train_scaled, y_train)

train_acc_gb = gb_clf.score(X_train_scaled, y_train)
test_acc_gb = gb_clf.score(X_test_scaled, y_test)
roc_auc_gb = roc_auc_score(y_test, gb_clf.predict_proba(X_test_scaled)[:,1])

print("\n=== Gradient Boosting Classifier ===")
print("Training Accuracy:", train_acc_gb)
print("Test Accuracy:", test_acc_gb)
print("ROC-AUC:", roc_auc_gb)

# --- Task 4b: Feature Ablation Study ---
# Identify 5 lowest-importance features from the Random Forest
lowest5 = importances.nsmallest(5).index
print("\nLowest 5 Features by Importance:")
print(lowest5)

# Remove those features from train/test sets
X_train_reduced = X_train.drop(columns=lowest5)
X_test_reduced = X_test.drop(columns=lowest5)

# Scale again
X_train_reduced_scaled = scaler.fit_transform(X_train_reduced)
X_test_reduced_scaled = scaler.transform(X_test_reduced)

# Retrain Random Forest with same hyperparameters
rf_reduced = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
rf_reduced.fit(X_train_reduced_scaled, y_train)

roc_auc_full = roc_auc_rf
roc_auc_reduced = roc_auc_score(y_test, rf_reduced.predict_proba(X_test_reduced_scaled)[:,1])

print("\n=== Feature Ablation Study ===")
print("ROC-AUC (Full model):", roc_auc_full)
print("ROC-AUC (Reduced model):", roc_auc_reduced)

# --- Task 5: Cross-Validated Comparison ---
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

# Logistic Regression (baseline from Part 2)
log_reg = LogisticRegression(max_iter=1000, random_state=42)
scores_lr = cross_val_score(log_reg, X, y_clf, cv=5, scoring="roc_auc")

# Controlled Decision Tree
dt_ctrl = DecisionTreeClassifier(max_depth=5, min_samples_split=20, random_state=42)
scores_dt = cross_val_score(dt_ctrl, X, y_clf, cv=5, scoring="roc_auc")

# Random Forest
rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
scores_rf = cross_val_score(rf, X, y_clf, cv=5, scoring="roc_auc")

# Gradient Boosting
gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
scores_gb = cross_val_score(gb, X, y_clf, cv=5, scoring="roc_auc")

print("\n=== Cross-Validated ROC-AUC Comparison (5-fold) ===")
print("Logistic Regression:", scores_lr.mean())
print("Controlled Decision Tree:", scores_dt.mean())
print("Random Forest:", scores_rf.mean())
print("Gradient Boosting:", scores_gb.mean())

# --- Task 6: Hyperparameter Tuning with GridSearchCV ---
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold

# Build pipeline
pipeline = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    RandomForestClassifier(random_state=42)
)

# Define parameter grid
param_grid = {
    'randomforestclassifier__n_estimators': [50, 100, 200],
    'randomforestclassifier__max_depth': [5, 10, None],
    'randomforestclassifier__min_samples_leaf': [1, 5]
}

# GridSearchCV setup
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=cv,
    scoring="roc_auc",
    n_jobs=-1
)

# Fit on training data (unscaled — pipeline handles scaling)
grid_search.fit(X_train, y_train)

print("\n=== GridSearchCV Results ===")
print("Best Parameters:", grid_search.best_params_)
print("Best ROC-AUC Score:", grid_search.best_score_)


# --- Task 7: Manual Learning Curve Analysis ---
fractions = [0.2, 0.4, 0.6, 0.8, 1.0]
results = []

for f in fractions:
    n = int(f * len(X_train))
    X_subset = X_train.iloc[:n]
    y_subset = y_train.iloc[:n]
    
    # Fit best pipeline from Task 6 (GridSearchCV best_estimator_)
    best_pipeline = grid_search.best_estimator_
    best_pipeline.fit(X_subset, y_subset)
    
    # Training AUC on subset
    train_auc = roc_auc_score(y_subset, best_pipeline.predict_proba(X_subset)[:,1])
    
    # Test AUC on full test set
    test_auc = roc_auc_score(y_test, best_pipeline.predict_proba(X_test)[:,1])
    
    results.append((f, train_auc, test_auc))

# Print results as table
print("\n=== Manual Learning Curve ===")
print("Fraction | Training AUC | Test AUC")
for row in results:
    print(f"{row[0]:.1f}      | {row[1]:.3f}        | {row[2]:.3f}")


# --- Task 8: Model Serialization ---
import joblib

# Save the best pipeline from GridSearchCV
joblib.dump(grid_search.best_estimator_, "best_pipeline.pkl")

# Reload the pipeline
loaded_pipeline = joblib.load("best_pipeline.pkl")

# Test predictions on a couple of handcrafted rows
sample_rows = X_test.iloc[:2]
sample_preds = loaded_pipeline.predict(sample_rows)
sample_probs = loaded_pipeline.predict_proba(sample_rows)

print("\n=== Model Serialization Test ===")
print("Sample Predictions:", sample_preds)
print("Sample Probabilities:", sample_probs)


