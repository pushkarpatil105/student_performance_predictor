# Student Performance Prediction — Project Report

## 1. Introduction & Objective

This project aims to build a Machine Learning system that predicts a student's academic performance based on their demographic and background features. The target variable is the **average score** — the mean of math, reading, and writing scores — and the prediction is based on five categorical input features: gender, race/ethnicity, parental level of education, lunch type, and test preparation course status.

The project serves as a practical demonstration of the end-to-end ML workflow: data exploration, feature engineering, model training, evaluation, and deployment as an interactive prediction tool.

## 2. Dataset Description

**Source:** Students Performance in Exams dataset (Kaggle)

The dataset contains records of **1,000 students** with the following 8 columns:

| Column | Type | Values |
|---|---|---|
| gender | Categorical | male, female |
| race/ethnicity | Categorical | group A, B, C, D, E |
| parental level of education | Categorical | some high school, high school, some college, associate's degree, bachelor's degree, master's degree |
| lunch | Categorical | standard, free/reduced |
| test preparation course | Categorical | completed, none |
| math score | Numerical | 0–100 |
| reading score | Numerical | 0–100 |
| writing score | Numerical | 0–100 |

**Target variable:** `average_score` = mean(math score, reading score, writing score)

## 3. Data Cleaning Summary

The dataset is remarkably clean:

- **Missing values:** None (0 across all columns)
- **Duplicate rows:** None (0 duplicates)
- **Outliers:** Minimal — only 8 outliers in math scores, 6 in reading, and 5 in writing (using the IQR method). These are genuine data points (low-scoring students) and were retained.
- **No data cleaning was required**, allowing us to proceed directly to analysis and modeling.

## 4. EDA Key Insights

### 4.1 Score Distributions
All three score distributions are roughly normal, with math scores slightly left-skewed. Mean scores range from 66–68 across subjects, with standard deviations around 14–15 points.

![Score Distributions](figures/01_score_distributions.png)

### 4.2 Score Correlations
All three scores are highly correlated:
- Reading ↔ Writing: **0.955** (very strong)
- Math ↔ Reading: **0.818** (strong)
- Math ↔ Writing: **0.803** (strong)

This strong correlation justifies using the average of all three as our prediction target.

![Correlation Heatmap](figures/04_correlation_heatmap.png)

### 4.3 Gender Differences
Female students score higher in reading (72.6) and writing (72.5) compared to males (65.5, 63.3). However, male students have a slight advantage in math (68.7 vs 63.6). This highlights subject-specific gender differences.

![Scores by Gender](figures/05_scores_by_gender.png)

### 4.4 Lunch Type Impact
Students with standard lunch consistently score higher across all subjects (math: 70.0, reading: 71.7, writing: 70.8) compared to those with free/reduced lunch (math: 58.9, reading: 64.7, writing: 63.0). This ~10-point gap suggests socioeconomic factors significantly influence academic performance.

![Scores by Lunch Type](figures/06_scores_by_lunch.png)

### 4.5 Race/Ethnicity Patterns
Group E consistently has the highest average scores, while Group A has the lowest. The performance gap between the lowest and highest groups is approximately 9.8 points on average.

![Scores by Race/Ethnicity](figures/07_scores_by_race.png)

### 4.6 Test Preparation Course
Students who completed the test preparation course score notably higher than those who did not, confirming its positive impact on performance.

![Average Score vs Test Prep](figures/02_avg_score_vs_test_prep.png)

### 4.7 Parental Education
There is a general positive trend between parental education level and student performance. Students whose parents have a master's degree tend to score highest.

![Average Score vs Parental Education](figures/03_avg_score_vs_parental_edu.png)

## 5. Feature Selection Reasoning

We performed feature selection using two complementary methods:

### 5.1 Correlation Analysis
Computed the Pearson correlation between each one-hot encoded feature and the target variable (`average_score`). The strongest positive correlations are with `lunch_standard` (0.29) and `race/ethnicity_group E` (0.14). The strongest negative correlations are with `test preparation course_none` (-0.26) and `parental education_high school` (-0.16).

### 5.2 Random Forest Feature Importance
A preliminary RandomForestRegressor fit confirmed:
1. **Lunch type** (17.6% importance) — the strongest predictor
2. **Test preparation course** (14.6%)
3. **Gender** (11.6%)
4. Parental education and race/ethnicity groups each contribute 5-7%

![Feature Importances](figures/09_feature_importances.png)

**Decision:** All 12 encoded features were retained because each contributes meaningful predictive value. No features were dropped, as removing any would reduce the model's already limited predictive power.

## 6. Model Training & Comparison

### 6.1 Approach
- **Train/Test Split:** 80/20 (800 training, 200 test), `random_state=42`
- **Preprocessing:** `ColumnTransformer` with `OneHotEncoder(drop='first')` for all 5 categorical columns, producing 12 binary features
- **Pipeline:** Each model is wrapped in an sklearn `Pipeline` (preprocessor + regressor) so the entire workflow is saved as one serializable object

### 6.2 Models Trained
1. **Linear Regression** — simple baseline model, assumes linear relationship between features and target
2. **Random Forest Regressor** — ensemble method with 200 trees, capable of capturing non-linear patterns

### 6.3 Results

| Model | R² Score | MAE | RMSE |
|---|---|---|---|
| **Linear Regression** | **0.1622** | **10.49** | **13.40** |
| Random Forest | 0.0132 | 11.37 | 14.54 |

## 7. Final Model Evaluation Results

**Selected Model:** Linear Regression

| Metric | Value | Interpretation |
|---|---|---|
| R² Score | 0.1622 | Model explains ~16% of variance in scores |
| MAE | 10.49 | Average prediction error of ~10.5 points |
| RMSE | 13.40 | Root mean squared error of ~13.4 points |

![Predicted vs Actual](figures/10_predicted_vs_actual.png)

![Residual Plot](figures/11_residuals.png)

### Why is R² relatively low?

The R² score of 0.16 is expected and honest for this problem:

1. **Only categorical features are used.** We have 5 demographic/background features — none of which directly measure a student's ability or effort.
2. **High individual variation.** Two students with identical demographics can score very differently due to personal factors (study habits, motivation, prior knowledge) that aren't in the dataset.
3. **The model captures real trends.** Despite the low R², the model correctly identifies that standard lunch students score ~11 points higher, test-prep completers score ~7 points higher, and there are meaningful differences by gender, education level, and race/ethnicity.
4. **Linear Regression beats Random Forest** because with only 12 binary features and a roughly linear relationship, the simpler model generalizes better than the more complex one.

## 8. Conclusion & Possible Improvements

### Conclusion
We successfully built an end-to-end ML pipeline that:
- Explored and visualized the Students Performance dataset
- Identified key factors influencing academic performance
- Trained and compared two regression models
- Deployed the best model as an interactive Streamlit prediction app

The key finding is that **socioeconomic factors** (lunch type as proxy) and **test preparation** are the strongest predictors of student performance, followed by parental education level and gender.

### Possible Improvements
1. **Include numerical features:** Adding individual subject scores or prior test scores would dramatically improve predictions
2. **Feature interactions:** Create interaction terms (e.g., gender × test_prep) to capture combined effects
3. **Additional models:** Try Gradient Boosting (XGBoost/LightGBM), Support Vector Regression, or Neural Networks
4. **Hyperparameter tuning:** Use GridSearchCV or RandomizedSearchCV for systematic optimization
5. **Cross-validation:** Use k-fold cross-validation instead of a single train/test split for more robust evaluation
6. **Collect more data:** Additional features like study hours, attendance, and previous grades would be highly predictive
7. **Classification approach:** Use the `pass_fail` column as a classification target to predict whether a student will pass or fail
