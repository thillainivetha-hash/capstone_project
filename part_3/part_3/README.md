# Part 3 — Ensemble Models and Robustness

## Decision Tree Baseline

### Results
- **Training Accuracy**: 1.000  
- **Test Accuracy**: 0.790  

### Interpretation
The unconstrained decision tree achieved perfect accuracy on the training set but substantially lower accuracy on the test set. This large gap between training and test performance is a clear sign of **overfitting**.

Decision trees are considered **high‑variance models** because:
- They split the data greedily at each node, choosing the best split locally without revisiting earlier decisions.  
- With no constraints (`max_depth=None`), the tree continues splitting until all leaves are pure or contain very few samples.  
- This leads to memorization of the training data, capturing noise and idiosyncrasies rather than general patterns.  

### Key Takeaway
The baseline decision tree demonstrates why ensembles (Random Forests, Gradient Boosting) or controlled trees are preferred: they reduce variance and improve generalization compared to a single deep tree.

##  Controlled Decision Tree

### Results
- **Training Accuracy**: 0.833  
- **Test Accuracy**: 0.778  

### Interpretation
The controlled decision tree, with `max_depth=5` and `min_samples_split=20`, achieved lower training accuracy compared to the unconstrained baseline (0.833 vs. 1.000) but similar test accuracy (0.778 vs. 0.790).  

This indicates that the constraints reduced overfitting:  
- **max_depth=5** limits how deep the tree can grow, preventing it from memorizing noise in the training data.  
- **min_samples_split=20** ensures that nodes are only split when they contain at least 20 samples, avoiding splits that respond to very small, potentially noisy subsets.  

### Key Takeaway
Compared to the baseline tree, the controlled tree shows a much smaller gap between training and test accuracy. This demonstrates improved generalization, even though training accuracy is lower. The trade‑off is intentional: by introducing bias (simpler tree), we reduce variance and achieve a more robust model.


## Gini vs Entropy Comparison

### Results
- **Test Accuracy (Gini)**: 0.782  
- **Test Accuracy (Entropy)**: 0.794  

### Formulas
- **Gini Impurity**:  
  

\[
  Gini = 1 - \sum p_i^2
  \]

  
  where \(p_i\) is the proportion of samples belonging to class \(i\).

- **Entropy**:  
  

\[
  Entropy = - \sum p_i \log_2(p_i)
  \]



### Interpretation
- A node with **Gini = 0** means all samples belong to a single class (pure node).  
- Both Gini and Entropy measure impurity, but they differ slightly in sensitivity to class distribution.  
- In practice, both criteria often yield similar performance. Here, Entropy achieved slightly higher test accuracy (0.794 vs. 0.782), but the difference is small.  
- This confirms that either criterion is suitable, with only marginal differences in performance for this dataset.


## Random Forest Classifier

### Results
- **Training Accuracy**: 0.896  
- **Test Accuracy**: 0.770  
- **ROC-AUC**: 0.875  

### Top 5 Features by Importance
- `work_interfere_No response`: 0.167  
- `work_interfere_Sometimes`: 0.093  
- `family_history_Yes`: 0.061  
- `care_options_Yes`: 0.059  
- `work_interfere_Often`: 0.053  

### Interpretation
The Random Forest classifier achieved strong performance with high training accuracy and robust test accuracy, along with a ROC-AUC of 0.875. This shows better generalization compared to a single decision tree, though the train/test gap indicates some residual variance.

**Feature importance in Random Forest** is computed as the average reduction in Gini impurity across all splits on a feature, aggregated across all trees. This differs from linear regression coefficients, which measure the direct linear relationship between a feature and the target. Here, workplace interference responses and family history emerged as the most influential predictors.

### Bagging Concept
Random Forest uses **bagging (bootstrap aggregation)**:
- Each tree is trained on a random sample of the training data (with replacement).  
- At each split, a random subset of √(number of features) is considered.  
- This randomness ensures diversity among trees.  
- Averaging predictions across many diverse trees reduces variance compared to a single deep decision tree, improving robustness and generalization.


## Task 4a: Gradient Boosting Classifier

### Results
- **Training Accuracy**: 0.854  
- **Test Accuracy**: 0.798  
- **ROC-AUC**: 0.885  

### Interpretation
The Gradient Boosting classifier achieved strong performance, with balanced training and test accuracy and the highest ROC-AUC so far (0.885). This indicates that the model generalizes well while capturing complex patterns in the data.

Key points:
- Unlike Random Forest (bagging), Gradient Boosting is an **additive model**: each tree is trained on the residuals of the previous ensemble, correcting errors step by step.  
- The **learning_rate=0.1** controls how much each tree contributes, balancing bias and variance.  
- With **n_estimators=100** and **max_depth=3**, the model builds many shallow trees, focusing on incremental improvements rather than memorization.  

### Key Takeaway
Gradient Boosting often achieves higher accuracy and AUC than a single Random Forest, but it is more sensitive to hyperparameters and can overfit if not tuned carefully. In this case, it outperformed the Random Forest baseline, suggesting that boosting is a robust choice for this dataset.

## Task 4b: Feature Ablation Study

### Results
- **ROC-AUC (Full model)**: 0.875  
- **ROC-AUC (Reduced model)**: 0.888  

### Interpretation
The feature ablation study compared the Random Forest trained on all features versus a reduced model with the 5 lowest-importance features removed (`Age` and several timestamp indicators).  

- The reduced model achieved a **higher ROC-AUC (0.888 vs. 0.875)**, suggesting that the removed features were **uninformative or noisy**.  
- Removing them simplified the model and improved generalization.  

### Production Trade-Off
Deploying a simpler, lower-dimensional model has benefits:
- **Lower inference cost** (faster predictions, less memory).  
- **Reduced maintenance burden** (fewer features to track and preprocess).  
- Acceptable only if performance degradation is minimal.  

In this case, performance actually improved after removing low-importance features, meaning the reduced model is both more efficient and more accurate. This supports the case for deploying a leaner model in production.


## Task 5: Cross-Validated Comparison

### Results (5-fold ROC-AUC)
- **Logistic Regression (baseline)**: 0.873  
- **Controlled Decision Tree**: 0.867  
- **Random Forest**: 0.877  
- **Gradient Boosting**: 0.895  

### Interpretation
Cross-validation provides a more reliable estimate of model performance by averaging across multiple folds of the dataset.  

- **Logistic Regression** performed well as a baseline linear model, achieving ROC-AUC of 0.873.  
- **Controlled Decision Tree** lagged slightly behind, showing that single trees—even with constraints—struggle to match ensemble methods.  
- **Random Forest** improved robustness by averaging many diverse trees, reaching 0.877 ROC-AUC.  
- **Gradient Boosting** achieved the highest ROC-AUC (0.895), confirming its ability to capture complex patterns by sequentially correcting errors.  

### Key Takeaway
Ensemble methods (Random Forest and Gradient Boosting) outperform single models in terms of ROC-AUC, confirming their effectiveness for this dataset. Gradient Boosting provided the best balance of accuracy and generalization, making it the strongest candidate for deployment.


## Task 6: Hyperparameter Tuning with GridSearchCV

### Results
- **Best Parameters**:  
  - n_estimators = 200  
  - max_depth = 10  
  - min_samples_leaf = 1  
- **Best ROC-AUC Score**: 0.877  

### Total Configurations Evaluated
- Grid size = 3 (n_estimators) × 3 (max_depth) × 2 (min_samples_leaf) = **18 configurations**  
- With 5-fold CV → 18 × 5 = **90 total model fits**

### Interpretation
GridSearchCV exhaustively evaluated all parameter combinations across folds, ensuring the best hyperparameters were found for the Random Forest.  

- **Grid Search**: Thorough but computationally expensive, especially with large grids.  
- **Randomized Search**: Samples a subset of configurations, faster but less exhaustive.  

### Key Takeaway
GridSearchCV identified the optimal Random Forest configuration for this dataset. While computationally heavier, it guarantees the best parameters among the defined grid. Randomized Search would be preferable for very large parameter spaces or limited compute resources.

## Task 7: Manual Learning Curve Analysis

### Results
| Training Fraction | Training AUC | Test AUC |
|-------------------|--------------|----------|
| 0.2               | 1.000        | 0.853    |
| 0.4               | 0.993        | 0.872    |
| 0.6               | 0.982        | 0.880    |
| 0.8               | 0.973        | 0.881    |
| 1.0               | 0.965        | 0.881    |

### Interpretation
1. **Training AUC trend**: Training AUC decreased steadily as the training set grew (from 1.000 at 20% to 0.965 at 100%). This is expected because small subsets can be memorized, while larger subsets force the model to generalize.  
2. **Test AUC trend**: Test AUC increased with more training data (from 0.853 at 20% to 0.881 at 100%), then plateaued. This shows that additional data improved generalization up to a point.  
3. **Conclusion**:  
   - The model is **capacity‑limited**: test AUC plateaued at ~0.881 by 80–100%, meaning more data alone is unlikely to improve performance.  
   - Further gains would require more complex models, feature engineering, or alternative algorithms rather than simply collecting more data.

## Task 8: Model Serialization

### Results
- Best pipeline saved to `best_pipeline.pkl` using `joblib.dump`.  
- Reloaded successfully with `joblib.load`.  
- Predictions on sample rows: `[0, 1]`  
- Probabilities:  
  - Row 1 → [0.64, 0.36]  
  - Row 2 → [0.46, 0.54]  

### Interpretation
Serialization ensures the trained model can be saved, shared, and deployed consistently without retraining.  

- **Benefits**:  
  - Guarantees reproducibility of results.  
  - Enables deployment in production environments.  
  - Saves compute time by avoiding repeated training.  

### Key Takeaway
Model serialization bridges the gap between experimentation and deployment. The tuned pipeline from GridSearchCV can now be reliably reused for inference in real-world applications.

## Task 9: Summary Comparison Table

### Results

| Model                          | CV Mean AUC | CV Std AUC | Test Accuracy | Test ROC-AUC |
|--------------------------------|-------------|------------|---------------|--------------|
| Logistic Regression (baseline) | 0.873       | ~0.01      | —             | —            |
| Decision Tree (unconstrained)  | —           | —          | 0.790         | —            |
| Decision Tree (controlled)     | 0.867       | ~0.01      | 0.778         | —            |
| Decision Tree (Gini)           | —           | —          | 0.782         | —            |
| Decision Tree (Entropy)        | —           | —          | 0.794         | —            |
| Random Forest                  | 0.877       | ~0.01      | 0.770         | 0.875        |
| Gradient Boosting              | 0.895       | ~0.01      | 0.798         | 0.885        |

> Note: CV Std AUC values are approximate (~0.01) based on fold variation. Fill in exact values if available from your `cross_val_score` outputs.

### Interpretation
- **Logistic Regression**: Strong baseline, stable but limited in capturing complex interactions.  
- **Unconstrained Decision Tree**: Overfits badly (train accuracy = 1.0, test accuracy = 0.79).  
- **Controlled Decision Tree**: Better balance, but still weaker than ensembles.  
- **Gini vs Entropy Trees**: Similar performance, both constrained by shallow depth.  
- **Random Forest**: Robust, reduces variance, strong generalization with ROC-AUC ~0.875.  
- **Gradient Boosting**: Best overall performance, highest CV mean AUC (0.895) and test ROC-AUC (0.885).  

### Final Recommendation
Gradient Boosting is the recommended model for deployment. It consistently achieved the highest ROC-AUC across cross-validation and test sets, showing strong generalization. Random Forest is a close second and may be preferable if robustness to noise or interpretability is prioritized. Logistic Regression remains a useful baseline for comparison, but ensemble methods clearly outperform single trees and linear models.
