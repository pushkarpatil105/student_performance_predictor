# Build Prompt for Antigravity — Student Performance Prediction System

## Context
I'm a CS student doing a 2-week beginner-level ML internship mini-project. I already have:
- Dataset: `StudentsPerformance.csv` (1000 rows, 8 columns: gender, race/ethnicity, parental level of
  education, lunch, test preparation course, math score, reading score, writing score)
- A starter notebook `Student_Performance_Prediction.ipynb` with initial EDA already done: shape/dtypes
  check, missing value check (none found), duplicate check (none found), score distributions, average
  score vs test preparation course, average score vs parental education.

Build the **rest** of this project end-to-end, in one go, as a clean, submittable repository.

## Project Objective
Build a Machine Learning system that predicts a student's performance (target: `average_score` =
mean of math/reading/writing scores) from their demographic and background features, and package it
into a well-documented, presentable repo.

## Tech Stack — No backend/frontend split required
This is a beginner ML project, not a web product. Do NOT build a separate backend API + frontend client.
Use this stack instead:
- **Python 3.10+, Jupyter Notebook** — all data work: cleaning, EDA, feature engineering, training, evaluation
- **pandas, numpy** — data handling
- **matplotlib, seaborn** — visualizations
- **scikit-learn** — encoding, train/test split, models (Linear Regression + Random Forest Regressor,
  compare both), evaluation metrics
- **joblib** — save the trained model to disk (`model.pkl`)
- **Streamlit** (single file, `app.py`) — OPTIONAL lightweight "prediction system" demo: a form where I
  enter gender/race/parental education/lunch/test prep and it shows predicted average score using the
  saved model. This is the entire "frontend" — no separate backend server, no REST API, no database.
  Streamlit's `st.button` callback loads `model.pkl` directly and predicts in-process.
- No database. No auth. No deployment infra needed — this stays local/repo-only.

## Repository Structure to Generate
```
student-performance-prediction/
├── data/
│   └── StudentsPerformance.csv
├── notebooks/
│   └── Student_Performance_Prediction.ipynb   (extend the existing one, don't discard it)
├── models/
│   └── model.pkl
├── app.py                        (optional Streamlit prediction demo)
├── requirements.txt
├── README.md
└── report/
    └── Project_Report.md
```

## Step-by-Step Work to Implement

### 1. Continue EDA (extend existing notebook, don't restart)
- Correlation heatmap between math/reading/writing scores
- Score distribution breakdown by gender, lunch type, race/ethnicity
- Outlier check (boxplots)
- Write 3-4 sentences of "insights" as markdown after each chart — this is required for the report later

### 2. Feature Engineering & Encoding
- Create `average_score` column (already done) — this is the regression target
- Also create a `pass_fail` column (e.g. average_score >= 40 → Pass) as a secondary classification
  target, since the assignment allows either approach — but the primary deliverable should be the
  regression model
- Encode categorical columns: use `OneHotEncoder` (via `pd.get_dummies` or `sklearn.ColumnTransformer`)
  for gender, race/ethnicity, parental level of education, lunch, test preparation course
- Keep the encoding logic reusable (wrap in a function or sklearn `Pipeline`) since the same encoding
  must be applied later to new prediction inputs

### 3. Feature Selection
- Show correlation of each encoded feature with `average_score`
- Optionally use feature importance from a quick `RandomForestRegressor` fit
- Justify which features are kept in 2-3 sentences

### 4. Train/Test Split
- 80/20 split, `random_state=42` for reproducibility
- Print shapes to confirm split worked

### 5. Model Training
- Train **two models** for comparison:
  1. `LinearRegression` (baseline)
  2. `RandomForestRegressor` (stronger model)
- Use a `Pipeline` combining the encoder + model so the whole thing can be saved as one object

### 6. Evaluation
- Metrics: R² score, MAE, RMSE for both models on the test set
- Show a comparison table
- Plot: predicted vs actual scores (scatter) for the better-performing model
- Pick the better model and explain why in 2-3 sentences

### 7. Save the Model
- Save the winning pipeline (encoder + model together) to `models/model.pkl` using `joblib`

### 8. Basic Prediction System
- A Python function `predict_performance(gender, race_ethnicity, parental_education, lunch, test_prep)`
  that loads `model.pkl` and returns a predicted average score
- Include this function in the notebook AND as a standalone importable function (e.g. in a `predict.py`
  or inside `app.py`)
- OPTIONAL: wrap it in a minimal Streamlit `app.py` with dropdowns for each input field and a "Predict"
  button showing the result — single file, no backend server needed

### 9. Documentation
Generate `README.md` with:
- Project title, objective, tech stack
- How to set up (`pip install -r requirements.txt`)
- How to run the notebook / how to run `streamlit run app.py`
- Folder structure explanation
- Screenshot placeholders for the app/plots

Generate `report/Project_Report.md` with sections:
- Introduction & Objective
- Dataset Description
- Data Cleaning Summary
- EDA Key Insights (pull from notebook markdown cells)
- Feature Selection Reasoning
- Model Training & Comparison
- Final Model Evaluation Results
- Conclusion & Possible Improvements

### 10. requirements.txt
List exact packages used: pandas, numpy, matplotlib, seaborn, scikit-learn, joblib, streamlit (if used)

## Constraints
- Keep everything runnable locally with no external services, no API keys, no cloud dependencies
- Code should be beginner-readable — this needs to be explainable in a viva/presentation, so avoid
  overly clever one-liners; prefer clear, commented steps
- Do not fabricate results — actually run the training/evaluation and report real numbers
