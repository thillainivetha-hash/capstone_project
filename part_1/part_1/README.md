# 📊 Survey Data Analysis Project

## 📁 Dataset
- File: `survey.csv`
- Domain: Workplace mental health survey
- Records: ~1200+
- Features: Demographics, company info, mental health indicators

---

## 🎯 Objective
The goal of this project is to:
- Clean and preprocess raw survey data
- Handle missing values and inconsistencies
- Perform exploratory data analysis (EDA)
- Generate statistical insights and visualizations
- Identify relationships between variables

---

## 🧹 Data Cleaning Steps

### 1. Missing Values
- Dropped `comments` column (>80% missing)
- Filled categorical nulls:
  - `state` → "Unknown"
  - `work_interfere` → "No response"
  - `self_employed` → "Unknown"
- Filled `Age` using median

📌 **Interpretation**: Ensures consistency and prevents bias.

---

### 2. Duplicate Removal
- No duplicate rows found

📌 **Interpretation**: Confirms dataset integrity.

---

### 3. Data Type Corrections
- Converted `Timestamp` → datetime
- Converted `Age` → numeric
- Standardized `Gender` into:
  - Male
  - Female
  - Other

📌 **Interpretation**: Reduces noise and improves analysis quality.

---

### 4. Age Cleaning
- Removed invalid values (<15 or >100)

📌 **Interpretation**: Eliminates unrealistic entries.

---

### 5. Feature Engineering
Created:
- `remote_work_code`
- `tech_company_code`
- `no_employees_code`

📌 **Interpretation**: Enables correlation and numeric analysis.

---

## 📊 Visual Analysis & Insights

### 📉 1. Sorted Age Distribution
![Sorted Age](lineplot_age.png)

📌 **Interpretation**:
- Smooth increasing curve → consistent data distribution  
- Slight rise at end → presence of older outliers  
- No abrupt jumps → clean dataset  

✔ **Conclusion**: Age distribution is natural with minimal extreme values.

---

### 📊 2. Histogram of Age
![Histogram](hist_age.png)

📌 **Interpretation**:
- Peak around **25–35**
- Right tail → **positive skew**
- Few older respondents  

✔ **Conclusion**: Workforce is mostly young adults.

---

### 📊 3. Mean Age by Gender
![Bar Chart](bar_age_gender.png)

📌 **Interpretation**:
- Male has slightly higher mean age  
- Female and Other groups are close  

✔ **Conclusion**: Age differences across genders are minimal.

---

### 📦 4. Box Plot – Age by Gender
![Boxplot](boxplot.png)

📌 **Interpretation**:
- Median ~30 across all groups  
- Male shows more outliers  
- Female has tighter distribution  

✔ **Conclusion**: Age spread is similar, but variability differs.

---

### 📊 5. Scatter Plot – Age vs Company Size
![Scatter](scatter_age_employees.png)

📌 **Interpretation**:
- No visible pattern  
- Data widely scattered  
- Horizontal clustering due to categorical encoding  

✔ **Conclusion**: No relationship between age and company size.

---

### 🔥 6. Correlation Heatmap
![Heatmap](heatmap.png)

📌 **Interpretation**:
- Correlation ≈ **0.14** (very weak)  
- No strong relationships  

✔ **Conclusion**: Variables are mostly independent.

---

## 🔍 Statistical Analysis

### Mean vs Median
- Similar values → near symmetric distribution  

📌 **Interpretation**: Confirms mild skewness.

---

### Pearson vs Spearman
- Very small differences  

📌 **Interpretation**: Relationships are mostly linear.

---

### Grouped Analysis (Gender)
- Male group slightly older on average  
- Male group has higher variability  

📌 **Interpretation**:
- Higher mean → older group  
- Higher std → less predictability  

---

## 📌 Key Findings

- Most respondents are aged **25–35**
- Data is **slightly right-skewed**
- Gender age differences are **minimal**
- Male group shows **higher variability**
- Age and company size have **very weak correlation**
- Dataset is **clean and reliable**

---

## 💾 Output Files

- `cleaned_data.csv`
- `lineplot_age.png`
- `bar_age_gender.png`
- `hist_age.png`
- `scatter_age_employees.png`
- `boxplot.png`
- `heatmap.png`

---

## ✅ Final Conclusion

The dataset represents a predominantly young workforce with consistent age distribution across genders. Statistical and visual analysis confirm weak relationships between variables, indicating independence. The cleaned dataset is suitable for further analysis, modeling, or predictive tasks.

---

## 🚀 Future Improvements

- Apply machine learning models  
- Perform deeper feature engineering  
- Analyze mental health patterns more deeply  
- Improve categorical encoding techniques  

---