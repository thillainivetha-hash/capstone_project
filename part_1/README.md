# Part 1 — Data Cleaning and Exploratory Data Analysis (EDA)

## Dataset Overview
- Original dataset: `survey.csv` with 1,259 rows and 27 columns.
- Target variable: `treatment` (binary Yes/No).
- Features include demographic (Age, Gender, Country, state), workplace factors, and mental health indicators.
- Cleaned dataset: `cleaned_data.csv` produced after preprocessing.

## Missing Values
- Dropped `comments` column (87% missing).
- Imputed categorical nulls with `"Unknown"`.
- Imputed numeric nulls with median (robust to skew).
- After imputation, `isnull().sum()` confirms no nulls remain.

## Duplicates
- Checked: 0 duplicates found.

## Data Types
- Converted `Age` to numeric.
- Converted categorical columns to `category` dtype.
- Converted `Timestamp` to datetime.

## Skewness
- `Age` skewness ≈ 35 → highly positively skewed.
- Mean ≈ 79 million (distorted by outliers), median = 31 (realistic).
- Median chosen for imputation because it is robust to skewness.

## Outliers (IQR Analysis)
- 40 Age outliers detected (negative ages, extreme values).
- Retained for now, documented for Part 2.
- Example: min = -1726, max = 1e11.

## Visualizations
- **Line plot:** Age spikes show outliers.
- **Bar chart:** Mean Age by Gender (anomaly in “Other” due to corrupted entry).
- **Histogram:** Age distribution heavily skewed.
- **Scatter plot:** Age vs company size (weak relationship, one extreme outlier).
- **Box plot:** Age by Gender (slight differences, extreme outlier in “Other”).
- **Heatmap:** Age vs company size correlation ≈ -0.045 (weak).

## Correlation Analysis
- Pearson vs Spearman compared.
- Largest difference: Age vs company size (Δ ≈ 0.066).
- Pearson: weak negative linear, Spearman: weak positive monotonic.
- Spearman preferred for non‑linear monotonic relationships.

## Grouped Aggregation
- Gender vs Age: corrupted entries inflated mean ratio.
- After cleaning, Gender normalized into 3 categories:
  - Male: 985
  - Female: 249
  - Other: 25
- Highest within‑group variance: Male group.
- Mean ratio between realistic groups ≈ 1.3 → weak predictive signal.

## Final Cleaned Dataset
- Saved as `cleaned_data.csv`.
- Gender normalized into Male/Female/Other.
- All categorical noise standardized (`Don't know`, `Not sure` → `Unknown`).
- Treatment verified as binary.
- Ready for Part 2 ML.

## Submission Contents
- `survey.csv` (original dataset).
- `cleaned_data.csv` (final cleaned dataset).
- Notebook/script with all cleaning + EDA code.
- Output plots (line, bar, histogram, scatter, box, heatmap).
- README.md (this file).
