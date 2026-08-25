# Student Performance Prediction System

A Machine Learning project that predicts a student's academic performance (average score across math, reading, and writing) based on their demographic and background features.

## 🎯 Project Objective

Build a regression model that takes in a student's gender, race/ethnicity, parental education level, lunch type, and test preparation course status — and predicts their expected average score.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python 3.11 | Core language |
| pandas, numpy | Data handling |
| matplotlib, seaborn | Visualizations |
| scikit-learn | ML models, preprocessing, evaluation |
| joblib | Model serialization |
| Streamlit | Interactive prediction demo |
| Jupyter Notebook | EDA and analysis documentation |

## 📁 Project Structure

```
student-performance-prediction/
├── data/
│   └── StudentsPerformance.csv        # Dataset (1000 students, 8 features)
├── notebooks/
│   └── Student_Performance_Prediction.ipynb  # Full analysis notebook
├── models/
│   └── model.pkl                      # Trained model pipeline
├── report/
│   ├── Project_Report.md              # Detailed project report
│   └── figures/                       # All generated plots
│       ├── 01_score_distributions.png
│       ├── 02_avg_score_vs_test_prep.png
│       ├── 03_avg_score_vs_parental_edu.png
│       ├── 04_correlation_heatmap.png
│       ├── 05_scores_by_gender.png
│       ├── 06_scores_by_lunch.png
│       ├── 07_scores_by_race.png
│       ├── 08_outlier_boxplots.png
│       ├── 09_feature_importances.png
│       ├── 10_predicted_vs_actual.png
│       └── 11_residuals.png
├── app.py                             # Streamlit prediction demo
├── requirements.txt                   # Python dependencies
└── README.md                          # This file
```

## 🚀 Setup & Installation

### 1. Clone the Repository
```bash
git clone <repository-url>
cd student-performance-prediction
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Jupyter Notebook
Open the notebook in Jupyter or VS Code:
```bash
jupyter notebook notebooks/Student_Performance_Prediction.ipynb
```

### 4. Run the Streamlit Prediction App
```bash
streamlit run app.py
```
This opens a local web app where you can enter student details and get a predicted average score.

## 📊 Dataset

**Source:** [Students Performance in Exams](https://www.kaggle.com/spscientist/students-performance-in-exams) (Kaggle)

| Column | Type | Description |
|---|---|---|
| gender | Categorical | male / female |
| race/ethnicity | Categorical | group A, B, C, D, E |
| parental level of education | Categorical | 6 levels (some high school to master's degree) |
| lunch | Categorical | standard / free/reduced |
| test preparation course | Categorical | completed / none |
| math score | Numerical | 0–100 |
| reading score | Numerical | 0–100 |
| writing score | Numerical | 0–100 |

- **Rows:** 1,000
- **Missing values:** None
- **Duplicates:** None

## 📈 Key Results

### Model Comparison

| Model | R² Score | MAE | RMSE |
|---|---|---|---|
| **Linear Regression** | **0.1622** | **10.49** | **13.40** |
| Random Forest | 0.0132 | 11.37 | 14.54 |

**Best Model:** Linear Regression

> **Note:** The R² values reflect the fact that only categorical demographic features are used to predict exact scores. These features capture group-level trends but not individual student variation. The model correctly identifies which factors influence performance and in what direction.

### Top Predictive Features
1. **Lunch type** (standard vs free/reduced) — strongest predictor
2. **Test preparation course** (completed vs none)
3. **Gender** — subject-specific differences
4. **Parental education level** — positive correlation with scores
5. **Race/ethnicity group** — meaningful but smaller effect

## 📸 Sample Visualizations

### Score Distributions
![Score Distributions](report/figures/01_score_distributions.png)

### Correlation Heatmap
![Correlation Heatmap](report/figures/04_correlation_heatmap.png)

### Feature Importances
![Feature Importances](report/figures/09_feature_importances.png)

### Predicted vs Actual
![Predicted vs Actual](report/figures/10_predicted_vs_actual.png)

## 📝 License

This project is for educational purposes as part of an ML internship project.
