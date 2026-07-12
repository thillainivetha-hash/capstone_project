# Predictive Modeling on Mental Health Survey Data

## Dataset Overview
- Cleaned dataset: `cleaned_data.csv` with 1,259 rows and 27 columns.
- **Feature matrix (X)**: All columns except the targets (`leave`, `treatment`).
- **Regression label (y_reg)**: `leave` (ordinal, encoded as 0–3).
- **Classification label (y_clf)**: `treatment` (binary, Yes=1, No=0).

---

# Regression Analysis — Predicting Leave Difficulty

## Problem Definition
The regression task predicts **leave difficulty** (`leave` column), representing how easy or difficult it is for employees to take mental health leave.  
This is an ordinal variable (Very easy → Very difficult), encoded as integers (0–3).

---

## Models Used
- **Linear Regression**: Baseline model, interpretable coefficients.  
- **Ridge Regression**: Regularized linear model, stabilizes coefficients.  
- **Random Forest Regression**: Non-linear benchmark, captures complex interactions.

---

## Results

### Metrics
| Model                   | MSE   | R²    |
|--------------------------|-------|-------|
| Linear Regression        | 1.445 | 0.146 |
| Ridge Regression         | 1.441 | 0.149 |
| Random Forest Regression | 1.390 | 0.179 |

- **Linear Regression**: Explains ~14.6% of variance.  
- **Ridge Regression**: Slight improvement (~14.9%).  
- **Random Forest Regression**: Best performer, explaining ~18% of variance.

### Feature Insights
- **Linear/Ridge coefficients**:  
  - Top predictors: `mental_vs_physical_No`, `state_GA`, `benefits_No`.  
  - Positive coefficients → increase predicted leave difficulty.  

- **Random Forest importance**:  
  - Top predictors: `benefits_No`, `Age`, `mental_vs_physical_No`, `mental_health_consequence_Yes`, `no_employees_code`.  
  - Suggests company benefits, age, and perceptions of mental vs physical health strongly influence leave difficulty.

---

## Example Prediction
- Random Forest predicted **0.75 → “Somewhat easy”** for a sample individual.  
- Interpretation: Based on demographics and workplace factors, the model estimates they would find it somewhat easy to take leave.

---

## Interpretation
- All models struggle (low R²), showing unmeasured factors (e.g., company culture) matter.  
- Random Forest performs best but still explains only ~18% of variance.  
- Regression provides insights into workplace factors but limited predictive power.

---

# Classification Analysis — Predicting Treatment Status

## Problem Definition
The classification task predicts whether an individual has **undergone mental health treatment** (`treatment` column, Yes/No).  
This is a binary variable, making it a natural classification target.

---

## Models Used
- **Logistic Regression (C=1.0)**: Baseline linear model.  
- **Logistic Regression (C=0.01)**: Stronger regularization.  
- **Random Forest Classification**: Non-linear benchmark.

---

## Results

### Metrics
| Model                        | Accuracy | Precision (Yes) | Recall (Yes) | F1 (Yes) | AUC   |
|-------------------------------|----------|-----------------|--------------|----------|-------|
| Logistic Regression (C=1.0)   | 0.786    | 0.74            | 0.87         | 0.80     | 0.866 |
| Logistic Regression (C=0.01)  | 0.802    | 0.75            | 0.89         | 0.81     | 0.878 |
| Random Forest Classification  | 0.810    | 0.76            | 0.89         | 0.82     | 0.878 |

- **Baseline Logistic Regression**: Strong recall (0.87).  
- **Regularized Logistic Regression**: Slightly better balance, AUC=0.878.  
- **Random Forest**: Matches Logistic Regression, highest accuracy (0.81).

---

## Threshold Sensitivity
| Threshold | Precision | Recall | F1   |
|-----------|-----------|--------|------|
| 0.3       | 0.699     | 0.943  | 0.803 |
| 0.4       | 0.716     | 0.902  | 0.799 |
| 0.5       | 0.738     | 0.870  | 0.799 |
| 0.6       | 0.771     | 0.821  | 0.795 |
| 0.7       | 0.797     | 0.764  | 0.780 |

- **Formulas**:  
  - Precision = TP / (TP + FP)  
  - Recall = TP / (TP + FN)  
- **F1-maximising threshold**: ~0.3–0.5 (F1 ≈ 0.80).  
- **Interpretation**: Lower thresholds increase recall (catch more positives), which is critical in mental health contexts.

---

## ROC Curve
- **Baseline Logistic Regression (C=1.0)**: AUC = 0.866.  
- **Regularized Logistic Regression (C=0.01)**: AUC = 0.878.  
- Overlay plot shows C=0.01 curve slightly above C=1.0, confirming improved generalization.

---

## Bootstrap Confidence Interval for AUC Difference
- Mean AUC difference (C=1.0 – C=0.01): **-0.0126**  
- 95% CI: (-0.030, 0.002)  
- Interpretation: The interval includes zero → difference is not statistically reliable. Both models perform similarly.

---

## Example Prediction
- Logistic Regression predicted **probability = 0.968 → class = Yes**.  
- Interpretation: The model is highly confident this person has undergone treatment.

---

## Interpretation
- Logistic Regression (C=0.01) and Random Forest both perform well (AUC ~0.878).  
- Logistic Regression is preferred for interpretability.  
- Threshold tuning is critical: recall is more important than precision here, since missing true positives is costly.  
- Bootstrap CI shows the performance difference between C=1.0 and C=0.01 is not statistically significant.

---

# Combined Key Takeaways
- **Regression**: Random Forest best explains leave difficulty (~18% variance), but predictive power is limited. Benefits, age, and perceptions of mental vs physical health are key factors.  
- **Classification**: Logistic Regression (C=0.01) and Random Forest achieve ~80% accuracy, strong recall (~0.89), and AUC ~0.878. Threshold tuning shows recall should be prioritized.  
- **Overall**: Workplace factors are predictive of treatment status, but leave difficulty is harder to model. Richer organizational data would improve both tasks.
