# Credit Risk Classification System

## Project Overview
The **Credit Risk Classification System** is a supervised machine learning project designed to classify loan applicants into different credit risk categories: **P1, P2, P3, P4**. The system uses demographic, financial, and behavioral data to help financial institutions make informed decisions, automate credit scoring, and reduce the risk of defaults.  

This project demonstrates the full machine learning workflow: data preprocessing, feature engineering, model training, evaluation, and selection of the best-performing model.

---

## Dataset
The dataset contains multiple features about customers, including:  

- **Demographics:** Age, marital status, education level  
- **Financials:** Income, credit history, outstanding debts  
- **Behavioral:** Product inquiry history, past credit repayment behavior  

The target variable is the **credit risk category** of each applicant.

---

## Feature Engineering & Preprocessing
To ensure model reliability and improve accuracy, several preprocessing and feature selection techniques were applied:

1. **Handling Missing Values:** Removed or imputed missing values using statistical methods.  
2. **Encoding Categorical Features:** Converted categorical variables into numerical format using one-hot encoding or label encoding.  
3. **Feature Selection Techniques:**
   - **Chi-Square Test:** Selected features with strong dependence on the target variable.  
   - **ANOVA (Analysis of Variance):** Evaluated the significance of numeric features for classification.  
   - **Variance Inflation Factor (VIF):** Removed multicollinear features to reduce redundancy.  
4. **Normalization / Scaling:** Applied standard scaling for models sensitive to feature magnitude.  

This preprocessing ensures that the models are trained on relevant, non-redundant, and properly scaled data.

---

## Models Used
Three supervised machine learning models were trained and evaluated:

1. **Decision Tree:**  
   - Simple, interpretable model  
   - Captures non-linear relationships  
   - Baseline for comparison  

2. **Random Forest:**  
   - Ensemble of decision trees  
   - Reduces overfitting by averaging multiple trees  
   - Performs better than a single decision tree  

3. **XGBoost:**  
   - Gradient boosting algorithm  
   - Focuses on correcting the errors of previous models  
   - Handles missing data and feature importance effectively  
   - **Achieved the best performance among all models** in terms of accuracy and robustness  

---

## Model Evaluation
Models were evaluated using standard classification metrics:  
- **Accuracy**  
- **Precision, Recall, F1-score**  
- **Confusion Matrix**  

| Model          | Accuracy | Precision | Recall | F1-score |
|----------------|---------|-----------|--------|----------|
| Decision Tree  | 0.78    | 0.76      | 0.75   | 0.75     |
| Random Forest  | 0.84    | 0.82      | 0.83   | 0.82     |
| **XGBoost**    | **0.88**| 0.87      | 0.88   | 0.87     |

> **Observation:** XGBoost outperformed the other models due to its gradient boosting technique, which iteratively corrects errors from previous iterations and handles feature interactions efficiently.

---

## Features & Benefits
- Automates credit risk classification and scoring  
- Identifies high-risk applicants with high precision  
- Reduces defaults and financial losses  
- Streamlines loan approval workflows  
- Provides interpretable feature importance insights for decision-making  


