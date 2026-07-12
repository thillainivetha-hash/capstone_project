import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

# --- Load dataset ---
df = pd.read_csv("cleaned_data.csv")
print("Dataset loaded with shape:", df.shape)
# --- Encode target variable (leave) ---
leave_map = {
    "Very easy": 0,
    "Somewhat easy": 1,
    "Somewhat difficult": 2,
    "Very difficult": 3,
    "Don't know": -1
}
# --- Ordinal encoding for ordered categories ---
ordinal_maps = {
    "work_interfere": {"Never":0, "Rarely":1, "Sometimes":2, "Often":3, "Unknown":-1},
    "mental_health_consequence": {"No":0, "Maybe":1, "Yes":2, "Don't know":-1},
    "phys_health_consequence": {"No":0, "Maybe":1, "Yes":2, "Don't know":-1}
}
for col, mapping in ordinal_maps.items():
    if col in df.columns:
        df[col] = df[col].map(mapping)
        print(f"Encoded {col} with ordinal mapping.")

df["leave"] = df["leave"].map(leave_map)
print("Leave column encoded. Unique values:", df["leave"].unique())

# --- Define regression target ---
y_reg = df["leave"]

# --- Define features (drop targets) ---
X = df.drop(columns=["leave", "treatment"])
print("Feature matrix shape:", X.shape)


# --- One-hot encode nominal features ---
X = pd.get_dummies(X, drop_first=True)
print("After one-hot encoding, feature matrix shape:", X.shape)

# --- Train-test split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)
print("Train set size:", X_train.shape[0], "Test set size:", X_test.shape[0])


# --- Scaling ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("Scaling applied to features.")

from sklearn.impute import SimpleImputer

imputer = SimpleImputer(strategy="median")
X_train_scaled = imputer.fit_transform(X_train_scaled)
X_test_scaled = imputer.transform(X_test_scaled)

# --- Linear Regression ---
lin_reg = LinearRegression().fit(X_train_scaled, y_train)
y_pred_lin = lin_reg.predict(X_test_scaled)
print("Linear Regression MSE:", mean_squared_error(y_test, y_pred_lin))
print("Linear Regression R²:", r2_score(y_test, y_pred_lin))

# --- Ridge Regression ---
ridge_reg = Ridge(alpha=1.0).fit(X_train_scaled, y_train)
y_pred_ridge = ridge_reg.predict(X_test_scaled)
print("Ridge Regression MSE:", mean_squared_error(y_test, y_pred_ridge))
print("Ridge Regression R²:", r2_score(y_test, y_pred_ridge))

# --- Coefficient analysis ---
coef_df = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": lin_reg.coef_
})
coef_df["AbsCoef"] = coef_df["Coefficient"].abs()
print("Top 3 features by absolute coefficient:\n", coef_df.nlargest(3, "AbsCoef"))

# --- Random Forest Regression ---
rf_reg = RandomForestRegressor(random_state=42).fit(X_train, y_train)
y_pred_rf = rf_reg.predict(X_test)
print("Random Forest Regression MSE:", mean_squared_error(y_test, y_pred_rf))
print("Random Forest Regression R²:", r2_score(y_test, y_pred_rf))

# --- Feature importance (Random Forest) ---
importances = pd.Series(rf_reg.feature_importances_, index=X.columns)
print("Top 5 features by importance:\n", importances.nlargest(5))

# --- Example prediction for a new person ---
# Suppose we have a new row of data (same columns as X)
new_person = X.iloc[[0]]  # just take the first row as an example
new_person_scaled = scaler.transform(new_person)

predicted_leave = rf_reg.predict(new_person)[0]
print("Predicted leave difficulty (Random Forest):", predicted_leave)

# Map back to label
reverse_leave_map = {0:"Very easy", 1:"Somewhat easy", 2:"Somewhat difficult", 3:"Very difficult", -1:"Don't know"}
print("Predicted leave level:", reverse_leave_map.get(round(predicted_leave), "Unknown"))
# --- Compare models side by side ---
results = pd.DataFrame({
    "Model": ["Linear Regression", "Ridge Regression", "Random Forest Regression"],
    "MSE": [
        mean_squared_error(y_test, y_pred_lin),
        mean_squared_error(y_test, y_pred_ridge),
        mean_squared_error(y_test, y_pred_rf)
    ],
    "R²": [
        r2_score(y_test, y_pred_lin),
        r2_score(y_test, y_pred_ridge),
        r2_score(y_test, y_pred_rf)
    ]
})



print("\n=== Model Comparison ===")
print(results)

# --- Interpretation helper ---
best_model = results.loc[results["R²"].idxmax()]
print(f"\nBest performing model: {best_model['Model']} "
      f"with R²={best_model['R²']:.3f} and MSE={best_model['MSE']:.3f}")

# --- Example prediction for a new person ---
new_person = X.iloc[[0]]  # example row
new_person_scaled = scaler.transform(new_person)

predicted_leave_rf = rf_reg.predict(new_person)[0]
reverse_leave_map = {0:"Very easy", 1:"Somewhat easy", 2:"Somewhat difficult", 3:"Very difficult", -1:"Don't know"}

print("\n=== Example Prediction ===")
print("Numeric prediction (Random Forest):", predicted_leave_rf)
print("Mapped leave difficulty:", reverse_leave_map.get(round(predicted_leave_rf), "Unknown"))



import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report

# --- Load dataset ---
df = pd.read_csv("cleaned_data.csv")
print("Dataset loaded with shape:", df.shape)

# --- Define classification target ---
y_clf = df["treatment"].map({"Yes":1, "No":0})  # binary target
print("Treatment column encoded. Unique values:", y_clf.unique())

# --- Define features (drop targets) ---
X = df.drop(columns=["leave", "treatment"])
print("Feature matrix shape:", X.shape)

# --- Ordinal encoding for ordered categories ---
ordinal_maps = {
    "work_interfere": {"Never":0, "Rarely":1, "Sometimes":2, "Often":3, "Unknown":-1},
    "mental_health_consequence": {"No":0, "Maybe":1, "Yes":2, "Don't know":-1},
    "phys_health_consequence": {"No":0, "Maybe":1, "Yes":2, "Don't know":-1}
}
for col, mapping in ordinal_maps.items():
    if col in df.columns:
        df[col] = df[col].map(mapping)
        print(f"Encoded {col} with ordinal mapping.")

# --- One-hot encode nominal features ---
X = pd.get_dummies(X, drop_first=True)
print("After one-hot encoding, feature matrix shape:", X.shape)

# --- Train-test split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y_clf, test_size=0.2, random_state=42
)
print("Train set size:", X_train.shape[0], "Test set size:", X_test.shape[0])

# --- Scaling ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("Scaling applied to features.")

# --- Logistic Regression (baseline) ---
log_reg = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(X_train_scaled, y_train)
y_pred_log = log_reg.predict(X_test_scaled)
y_prob_log = log_reg.predict_proba(X_test_scaled)[:,1]

print("\n=== Logistic Regression (Baseline) ===")
print(classification_report(y_test, y_pred_log))
print("AUC:", roc_auc_score(y_test, y_prob_log))
from sklearn.metrics import roc_curve
import matplotlib.pyplot as plt

# --- ROC Curve for Logistic Regression (baseline) ---
fpr, tpr, _ = roc_curve(y_test, y_prob_log)
auc_value = roc_auc_score(y_test, y_prob_log)

plt.plot(fpr, tpr, label=f"AUC = {auc_value:.3f}")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Logistic Regression (Baseline)")
plt.legend()
plt.savefig("plots/roc_log_reg_baseline.png")  # <-- save figure
plt.show()

# --- Logistic Regression (strong regularization) ---
log_reg_strong = LogisticRegression(C=0.01, max_iter=1000, random_state=42).fit(X_train_scaled, y_train)
y_pred_log_strong = log_reg_strong.predict(X_test_scaled)
y_prob_log_strong = log_reg_strong.predict_proba(X_test_scaled)[:,1]

print("\n=== Logistic Regression (Strong Regularization) ===")
print(classification_report(y_test, y_pred_log_strong))
print("AUC:", roc_auc_score(y_test, y_prob_log_strong))
# --- ROC Curve for Logistic Regression (C=0.01) ---
fpr_strong, tpr_strong, _ = roc_curve(y_test, y_prob_log_strong)
auc_value_strong = roc_auc_score(y_test, y_prob_log_strong)

plt.plot(fpr_strong, tpr_strong, label=f"AUC = {auc_value_strong:.3f}", color="orange")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Logistic Regression (C=0.01)")
plt.legend()
plt.savefig("plots/roc_log_reg_strong.png")  # <-- save figure
plt.show()

plt.figure()
plt.plot(fpr, tpr, label=f"C=1.0 (AUC={auc_value:.3f})")
plt.plot(fpr_strong, tpr_strong, label=f"C=0.01 (AUC={auc_value_strong:.3f})", color="orange")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison - Logistic Regression")
plt.legend()
plt.savefig("plots/roc_log_reg_comparison.png")  # <-- save figure
plt.close()
# --- Random Forest Classification ---
rf_clf = RandomForestClassifier(random_state=42).fit(X_train, y_train)
y_pred_rf = rf_clf.predict(X_test)
y_prob_rf = rf_clf.predict_proba(X_test)[:,1]

print("\n=== Random Forest Classification ===")
print(classification_report(y_test, y_pred_rf))
print("AUC:", roc_auc_score(y_test, y_prob_rf))

# --- Compare models side by side ---
results = pd.DataFrame({
    "Model": ["Logistic Regression (C=1.0)", "Logistic Regression (C=0.01)", "Random Forest"],
    "Accuracy": [
        accuracy_score(y_test, y_pred_log),
        accuracy_score(y_test, y_pred_log_strong),
        accuracy_score(y_test, y_pred_rf)
    ],
    "Precision (Yes)": [
        precision_score(y_test, y_pred_log),
        precision_score(y_test, y_pred_log_strong),
        precision_score(y_test, y_pred_rf)
    ],
    "Recall (Yes)": [
        recall_score(y_test, y_pred_log),
        recall_score(y_test, y_pred_log_strong),
        recall_score(y_test, y_pred_rf)
    ],
    "F1 (Yes)": [
        f1_score(y_test, y_pred_log),
        f1_score(y_test, y_pred_log_strong),
        f1_score(y_test, y_pred_rf)
    ],
    "AUC": [
        roc_auc_score(y_test, y_prob_log),
        roc_auc_score(y_test, y_prob_log_strong),
        roc_auc_score(y_test, y_prob_rf)
    ]
})

print("\n=== Model Comparison ===")
print(results)
from sklearn.metrics import precision_score, recall_score, f1_score

thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
rows = []
for th in thresholds:
    preds = (y_prob_log >= th).astype(int)
    rows.append([th,
                 precision_score(y_test, preds),
                 recall_score(y_test, preds),
                 f1_score(y_test, preds)])
threshold_df = pd.DataFrame(rows, columns=["Threshold","Precision","Recall","F1"])
print("\n=== Threshold Sensitivity ===")
print(threshold_df)

n_bootstrap = 500
diffs = []
for _ in range(n_bootstrap):
    idx = np.random.choice(len(y_test), size=len(y_test), replace=True)
    y_true_sample = y_test.iloc[idx]
    prob_base = y_prob_log[idx]
    prob_strong = y_prob_log_strong[idx]
    auc_base = roc_auc_score(y_true_sample, prob_base)
    auc_strong = roc_auc_score(y_true_sample, prob_strong)
    diffs.append(auc_base - auc_strong)

mean_diff = np.mean(diffs)
ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
print("\n=== Bootstrap Confidence Interval for AUC Difference ===")
print("Mean AUC difference:", mean_diff)
print("95% CI:", (ci_low, ci_high))


best_model = results.loc[results["AUC"].idxmax()]
print(f"\nBest performing model: {best_model['Model']} "
      f"with Accuracy={best_model['Accuracy']:.3f}, F1={best_model['F1 (Yes)']:.3f}, AUC={best_model['AUC']:.3f}")

# --- Example prediction for a new person ---
new_person = X.iloc[[0]]  # example row
new_person_scaled = scaler.transform(new_person)

predicted_prob = log_reg.predict_proba(new_person_scaled)[0][1]
predicted_class = log_reg.predict(new_person_scaled)[0]

print("\n=== Example Prediction (Logistic Regression) ===")
print("Predicted probability of treatment:", predicted_prob)
print("Predicted class (0=No, 1=Yes):", predicted_class)
