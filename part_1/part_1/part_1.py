import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# 1. LOAD DATA
# -------------------------------
data = pd.read_csv("survey.csv")

print("First 5 rows:\n", data.head())
print("\nData types:\n", data.dtypes)
print("\nShape:", data.shape)

# -------------------------------
# 2. NULL VALUE ANALYSIS
# -------------------------------
missing_count = data.isnull().sum()
missing_percentage = (missing_count / data.shape[0]) * 100

missing_table = pd.DataFrame({
    "Missing Count": missing_count,
    "Missing %": missing_percentage
})

print("\nMissing Values Table:\n", missing_table)

# Identify columns >20% null
print("\nColumns >20% null:\n", missing_table[missing_table["Missing %"] > 20])

# Drop 'comments' (too many nulls)
data = data.drop(columns=["comments"])

# Fill categorical nulls
data["state"] = data["state"].fillna("Unknown")
data["work_interfere"] = data["work_interfere"].fillna("No response")
data["self_employed"] = data["self_employed"].fillna("Unknown")
data["Age"] = pd.to_numeric(data["Age"], errors="coerce")

data["Age"] = data["Age"].fillna(data["Age"].median())

# -------------------------------
# 3. DUPLICATES
# -------------------------------
before = data.shape[0]
data = data.drop_duplicates().reset_index(drop=True)
after = data.shape[0]

print("Removed rows:", before - after)
dup_count = data.duplicated().sum()
print("\nDuplicate rows:", dup_count)

print("Shape after removing duplicates:", data.shape)

# -------------------------------
# 4. DATA TYPE CORRECTION
# -------------------------------
mem_before = data.memory_usage(deep=True).sum()

data["Timestamp"] = pd.to_datetime(data["Timestamp"], errors="coerce")


# Clean Gender
def clean_gender(val):
    if pd.isnull(val):
        return "Unknown"
    val = str(val).strip().lower()
    if val in ["male", "m", "cis male", "man", "male (cis)", "male-ish"]:
        return "Male"
    elif val in ["female", "f", "cis female", "woman", "female (cis)", "female-ish"]:
        return "Female"
    elif "trans" in val:
        return "Other"
    else:
        return "Other"
data["Gender"] = data["Gender"].apply(clean_gender)

# Convert to category
cat_cols = ["Gender", "Country", "state", "self_employed", 
            "work_interfere", "remote_work", "tech_company"]
for col in cat_cols:
    data[col] = data[col].astype("category")
mem_after = data.memory_usage(deep=True).sum()

print("\nMemory before:", mem_before)
print("Memory after:", mem_after)

# -------------------------------
# 🚨 FIX INVALID AGE VALUES
# -------------------------------
print("\nAge BEFORE cleaning:\n", data["Age"].describe())
before = data.shape[0]
data = data[(data["Age"] >= 15) & (data["Age"] <= 100)]
after = data.shape[0]

print("Removed invalid ages:", before - after)

print("\nAge AFTER cleaning:\n", data["Age"].describe())

# -------------------------------
# CREATE NUMERIC FEATURES
# -------------------------------
data["remote_work_code"] = data["remote_work"].map({"Yes":1, "No":0})
data["tech_company_code"] = data["tech_company"].map({"Yes":1, "No":0})
mapping = {
    "1-5": 3, "6-25": 15, "26-100": 63,
    "100-500": 300, "500-1000": 750,
    "More than 1000": 1500
}
data["no_employees_code"] = data["no_employees"].map(mapping)
# -------------------------------
# 5. DESCRIPTIVE STATS + SKEWNESS
# -------------------------------
print("\nDescriptive Stats:\n", data.describe(include="all"))

skewness = data.skew(numeric_only=True)
print("\nSkewness:\n", skewness)

max_skew_col = skewness.abs().idxmax()
print("\nMost skewed column:", max_skew_col)
print("Skewness interpretation:")
for col, val in skewness.items():
    if val > 1:
        print(col, "is highly positively skewed")
    elif val < -1:
        print(col, "is highly negatively skewed")
# -------------------------------
# 6. OUTLIER DETECTION (IQR)
# -------------------------------
def detect_outliers(col):
    Q1 = data[col].quantile(0.25)
    Q3 = data[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    count = ((data[col] < lower) | (data[col] > upper)).sum()
    print(f"{col} outliers:", count)
    print("Q1:", Q1, "Q3:", Q3)
    print("IQR:", IQR)
    print("Lower:", lower, "Upper:", upper)
    print("Outliers:", count)

detect_outliers("Age")
detect_outliers("no_employees_code")

# -------------------------------
# 7. VISUALIZATIONS
# -------------------------------

# Line plot
plt.figure(figsize=(6,4))
plt.plot(sorted(data["Age"]))
plt.title("Sorted Age Distribution")
plt.xlabel("Index")
plt.ylabel("Age")
plt.savefig("plots/lineplot_age.png")
plt.close()

# Bar chart
plt.figure(figsize=(6,4))
data.groupby("Gender")["Age"].mean().plot.bar()
plt.title("Mean Age by Gender")
plt.xlabel("Gender")
plt.ylabel("Mean Age")
plt.savefig("plots/bar_age_gender.png")
plt.close()

# Histogram
plt.figure(figsize=(6,4))
sns.histplot(data["Age"], bins=20, kde=True)
plt.title("Histogram of Age")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.savefig("plots/hist_age.png")
plt.close()

# Scatter plot
plt.figure(figsize=(6,4))
sns.scatterplot(x="Age", y="no_employees_code", data=data)
plt.title("Age vs Company Size")
plt.savefig("plots/scatter_age_employees.png")
plt.close()

# Box plot
plt.figure(figsize=(6,4))
sns.boxplot(x="Gender", y="Age", data=data)
plt.title("Age Distribution by Gender")
plt.savefig("plots/boxplot.png")
plt.close()

# -------------------------------
# 8. CORRELATION HEATMAP
# -------------------------------
corr = data.corr(numeric_only=True)
plt.figure(figsize=(10,6))
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("plots/heatmap.png")
plt.close()

# Highest correlation pair
# Remove duplicate pairs
corr_unstack = corr.abs().unstack()
corr_unstack = corr_unstack[corr_unstack < 1]

corr_unstack = corr_unstack.sort_values(ascending=False)

# remove duplicate pairs
corr_unstack = corr_unstack[~corr_unstack.index.duplicated(keep='first')]
corr_unstack = corr_unstack.sort_values(ascending=False)
print(corr_unstack.head(3))
print("\nHighest correlation pair:", corr_unstack.idxmax())


# -------------------------------
# 9a. MEAN vs MEDIAN
# -------------------------------
for col in ["Age", "no_employees_code"]:
    print(f"\n{col}")
    print("Mean:", data[col].mean())
    print("Median:", data[col].median())
    
# -------------------------------
# 9b. SPEARMAN vs PEARSON
# -------------------------------
pearson = data.corr(numeric_only=True)
spearman = data.corr(method="spearman", numeric_only=True)

print("\nPearson:\n", pearson)
print("\nSpearman:\n", spearman)

diff = (spearman - pearson).abs()
print("\nDifference:\n", diff)
print(diff.unstack().sort_values(ascending=False))


diff_unstack = diff.unstack()
diff_unstack = diff_unstack[diff_unstack.index.get_level_values(0) != diff_unstack.index.get_level_values(1)]
diff_unstack = diff_unstack.sort_values(ascending=False)

print("\nTop 3 differences:\n")
print(diff_unstack.head(3))
print("Small difference suggests mostly linear relationships")
# -------------------------------
# 9c. GROUPED ANALYSIS
# -------------------------------
grouped = data.groupby("Gender")["Age"].agg(["mean", "std", "count"])
print("\nGrouped Stats:\n", grouped)

print("Highest mean group:", grouped["mean"].idxmax())
print("Highest std group:", grouped["std"].idxmax())

ratio = grouped["mean"].max() / grouped["mean"].min()
print("Mean ratio:", ratio)
print("Interpretation: Higher mean indicates older group")
print("High std means group is less predictable")
print("Ratio >1 indicates difference between groups")
# -------------------------------
# 10. SAVE CLEAN DATA
# -------------------------------
data.to_csv("cleaned_data.csv", index=False)
print("\nCleaned dataset saved successfully!")