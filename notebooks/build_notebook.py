"""
Student Performance Prediction  - Full ML Pipeline
===================================================
This script runs the complete machine learning pipeline:
1. Load & Initial EDA
2. Extended EDA (correlation heatmap, distributions, boxplots)
3. Feature Engineering (average_score, pass_fail, encoding)
4. Feature Selection
5. Train/Test Split
6. Model Training (Linear Regression + Random Forest)
7. Evaluation (R², MAE, RMSE)
8. Save the best model
9. Prediction function demo

All plots are saved to report/figures/ for use in the notebook and report.
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib

warnings.filterwarnings('ignore')

# ============================================================
# Configuration
# ============================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'StudentsPerformance.csv')
FIGURES_DIR = os.path.join(BASE_DIR, 'report', 'figures')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
MODEL_PATH = os.path.join(MODEL_DIR, 'model.pkl')

# Make sure output directories exist
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# Set plot style globally
sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams.update({
    'figure.figsize': (10, 6),
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
})

# Dictionary to collect all results for notebook generation
results = {}

# ============================================================
# STEP 1: Load Data & Initial EDA
# ============================================================
print("=" * 60)
print("STEP 1: Loading Data & Initial EDA")
print("=" * 60)

df = pd.read_csv(DATA_PATH)

print(f"\nDataset Shape: {df.shape}")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
results['shape'] = df.shape

print(f"\nColumn Names: {list(df.columns)}")
print(f"\nData Types:\n{df.dtypes}")
results['dtypes'] = df.dtypes.to_dict()

print(f"\nMissing Values:\n{df.isnull().sum()}")
results['missing'] = df.isnull().sum().to_dict()

print(f"\nDuplicate Rows: {df.duplicated().sum()}")
results['duplicates'] = int(df.duplicated().sum())

print(f"\nBasic Statistics:\n{df.describe()}")
results['describe'] = df.describe().to_dict()

print(f"\nFirst 5 rows:\n{df.head()}")

# --- Plot: Score Distributions ---
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
score_cols = ['math score', 'reading score', 'writing score']
colors = ['#4C72B0', '#DD8452', '#55A868']

for i, (col, color) in enumerate(zip(score_cols, colors)):
    axes[i].hist(df[col], bins=20, color=color, edgecolor='white', alpha=0.85)
    axes[i].set_title(f'{col.title()} Distribution')
    axes[i].set_xlabel('Score')
    axes[i].set_ylabel('Frequency')
    axes[i].axvline(df[col].mean(), color='red', linestyle='--', label=f'Mean: {df[col].mean():.1f}')
    axes[i].legend()

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, '01_score_distributions.png'), dpi=150, bbox_inches='tight')
plt.close()
print("\n[Saved] 01_score_distributions.png")

# --- Plot: Average Score vs Test Preparation Course ---
fig, ax = plt.subplots(figsize=(8, 5))
df_temp = df.copy()
df_temp['average_score'] = df_temp[['math score', 'reading score', 'writing score']].mean(axis=1)
sns.barplot(data=df_temp, x='test preparation course', y='average_score', 
            palette=['#55A868', '#DD8452'], ax=ax, ci=None)
ax.set_title('Average Score vs Test Preparation Course')
ax.set_xlabel('Test Preparation Course')
ax.set_ylabel('Average Score')
for container in ax.containers:
    ax.bar_label(container, fmt='%.1f', padding=3)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, '02_avg_score_vs_test_prep.png'), dpi=150, bbox_inches='tight')
plt.close()
print("[Saved] 02_avg_score_vs_test_prep.png")

# --- Plot: Average Score vs Parental Education ---
fig, ax = plt.subplots(figsize=(12, 5))
edu_order = ["some high school", "high school", "some college", 
             "associate's degree", "bachelor's degree", "master's degree"]
sns.barplot(data=df_temp, x='parental level of education', y='average_score',
            order=edu_order, palette='viridis', ax=ax, ci=None)
ax.set_title('Average Score vs Parental Level of Education')
ax.set_xlabel('Parental Level of Education')
ax.set_ylabel('Average Score')
ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right')
for container in ax.containers:
    ax.bar_label(container, fmt='%.1f', padding=3)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, '03_avg_score_vs_parental_edu.png'), dpi=150, bbox_inches='tight')
plt.close()
print("[Saved] 03_avg_score_vs_parental_edu.png")


# ============================================================
# STEP 2: Extended EDA
# ============================================================
print("\n" + "=" * 60)
print("STEP 2: Extended EDA")
print("=" * 60)

# --- Correlation Heatmap ---
fig, ax = plt.subplots(figsize=(8, 6))
corr_matrix = df[score_cols].corr()
sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='coolwarm', 
            square=True, linewidths=1, ax=ax,
            vmin=0.5, vmax=1.0)
ax.set_title('Correlation Heatmap: Math, Reading, Writing Scores')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, '04_correlation_heatmap.png'), dpi=150, bbox_inches='tight')
plt.close()
print("\n[Saved] 04_correlation_heatmap.png")
results['score_correlations'] = corr_matrix.to_dict()
print(f"\nScore Correlations:\n{corr_matrix}")

insight_corr = (
    "INSIGHT: All three scores are highly correlated with each other "
    f"(reading-writing: {corr_matrix.loc['reading score', 'writing score']:.3f}, "
    f"math-reading: {corr_matrix.loc['math score', 'reading score']:.3f}, "
    f"math-writing: {corr_matrix.loc['math score', 'writing score']:.3f}). "
    "This suggests that students who perform well in one subject tend to perform well in others. "
    "The strong correlation justifies using the average of all three as our prediction target."
)
print(f"\n{insight_corr}")
results['insight_corr'] = insight_corr

# --- Score Distribution by Gender ---
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for i, col in enumerate(score_cols):
    sns.boxplot(data=df, x='gender', y=col, palette=['#4C72B0', '#DD8452'], ax=axes[i])
    axes[i].set_title(f'{col.title()} by Gender')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, '05_scores_by_gender.png'), dpi=150, bbox_inches='tight')
plt.close()
print("[Saved] 05_scores_by_gender.png")

gender_means = df.groupby('gender')[score_cols].mean()
print(f"\nMean scores by gender:\n{gender_means}")
insight_gender = (
    f"INSIGHT: Female students score higher in reading ({gender_means.loc['female', 'reading score']:.1f}) "
    f"and writing ({gender_means.loc['female', 'writing score']:.1f}) compared to males "
    f"({gender_means.loc['male', 'reading score']:.1f}, {gender_means.loc['male', 'writing score']:.1f}). "
    f"However, male students have a slight advantage in math "
    f"({gender_means.loc['male', 'math score']:.1f} vs {gender_means.loc['female', 'math score']:.1f}). "
    "This highlights subject-specific gender differences in performance."
)
print(f"\n{insight_gender}")
results['insight_gender'] = insight_gender

# --- Score Distribution by Lunch Type ---
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for i, col in enumerate(score_cols):
    sns.boxplot(data=df, x='lunch', y=col, palette=['#55A868', '#C44E52'], ax=axes[i])
    axes[i].set_title(f'{col.title()} by Lunch Type')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, '06_scores_by_lunch.png'), dpi=150, bbox_inches='tight')
plt.close()
print("[Saved] 06_scores_by_lunch.png")

lunch_means = df.groupby('lunch')[score_cols].mean()
print(f"\nMean scores by lunch type:\n{lunch_means}")
insight_lunch = (
    f"INSIGHT: Students with standard lunch consistently score higher across all subjects "
    f"(math: {lunch_means.loc['standard', 'math score']:.1f}, "
    f"reading: {lunch_means.loc['standard', 'reading score']:.1f}, "
    f"writing: {lunch_means.loc['standard', 'writing score']:.1f}) compared to those with "
    f"free/reduced lunch (math: {lunch_means.loc['free/reduced', 'math score']:.1f}, "
    f"reading: {lunch_means.loc['free/reduced', 'reading score']:.1f}, "
    f"writing: {lunch_means.loc['free/reduced', 'writing score']:.1f}). "
    "This suggests socioeconomic factors significantly influence academic performance."
)
print(f"\n{insight_lunch}")
results['insight_lunch'] = insight_lunch

# --- Score Distribution by Race/Ethnicity ---
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
race_order = ['group A', 'group B', 'group C', 'group D', 'group E']
for i, col in enumerate(score_cols):
    sns.boxplot(data=df, x='race/ethnicity', y=col, order=race_order,
                palette='Set2', ax=axes[i])
    axes[i].set_title(f'{col.title()} by Race/Ethnicity')
    axes[i].set_xticklabels(axes[i].get_xticklabels(), rotation=15)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, '07_scores_by_race.png'), dpi=150, bbox_inches='tight')
plt.close()
print("[Saved] 07_scores_by_race.png")

race_means = df.groupby('race/ethnicity')[score_cols].mean()
print(f"\nMean scores by race/ethnicity:\n{race_means}")
insight_race = (
    "INSIGHT: Group E consistently has the highest average scores across all subjects, "
    "while Group A has the lowest. There is a general upward trend from Group A to Group E. "
    "The performance gap between the lowest and highest groups is approximately "
    f"{race_means.loc['group E'].mean() - race_means.loc['group A'].mean():.1f} points on average, "
    "indicating notable performance differences across racial/ethnic groups."
)
print(f"\n{insight_race}")
results['insight_race'] = insight_race

# --- Outlier Check: Boxplots for all scores ---
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for i, (col, color) in enumerate(zip(score_cols, colors)):
    bp = axes[i].boxplot(df[col], patch_artist=True, 
                          boxprops=dict(facecolor=color, alpha=0.7),
                          medianprops=dict(color='red', linewidth=2))
    axes[i].set_title(f'{col.title()}  - Outlier Check')
    axes[i].set_ylabel('Score')
    
    # Count outliers using IQR method
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    outliers = df[(df[col] < Q1 - 1.5 * IQR) | (df[col] > Q3 + 1.5 * IQR)]
    axes[i].text(0.95, 0.05, f'Outliers: {len(outliers)}', transform=axes[i].transAxes,
                 ha='right', fontsize=10, color='red')

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, '08_outlier_boxplots.png'), dpi=150, bbox_inches='tight')
plt.close()
print("[Saved] 08_outlier_boxplots.png")

# Compute outlier counts for results
outlier_info = {}
for col in score_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    n_outliers = len(df[(df[col] < Q1 - 1.5 * IQR) | (df[col] > Q3 + 1.5 * IQR)])
    outlier_info[col] = n_outliers
results['outlier_counts'] = outlier_info

insight_outliers = (
    f"INSIGHT: Outlier analysis using the IQR method reveals: "
    f"math score has {outlier_info['math score']} outlier(s), "
    f"reading score has {outlier_info['reading score']} outlier(s), "
    f"and writing score has {outlier_info['writing score']} outlier(s). "
    "The low number of outliers suggests the data is relatively clean and "
    "we can proceed without removing any data points."
)
print(f"\n{insight_outliers}")
results['insight_outliers'] = insight_outliers


# ============================================================
# STEP 3: Feature Engineering & Encoding
# ============================================================
print("\n" + "=" * 60)
print("STEP 3: Feature Engineering & Encoding")
print("=" * 60)

# Create target variable: average_score
df['average_score'] = df[['math score', 'reading score', 'writing score']].mean(axis=1)
print(f"\naverage_score created  - Mean: {df['average_score'].mean():.2f}, Std: {df['average_score'].std():.2f}")

# Create secondary classification target: pass_fail
df['pass_fail'] = (df['average_score'] >= 40).astype(int)
pass_count = df['pass_fail'].value_counts()
print(f"\npass_fail distribution:\n  Pass (>=40): {pass_count.get(1, 0)}\n  Fail (<40): {pass_count.get(0, 0)}")
results['pass_fail_dist'] = {'Pass': int(pass_count.get(1, 0)), 'Fail': int(pass_count.get(0, 0))}

# Define feature columns and target
categorical_cols = ['gender', 'race/ethnicity', 'parental level of education', 'lunch', 'test preparation course']
target_col = 'average_score'

# Features (X) and Target (y)
X = df[categorical_cols]
y = df[target_col]

print(f"\nFeature columns ({len(categorical_cols)}): {categorical_cols}")
print(f"Target column: {target_col}")
print(f"X shape: {X.shape}, y shape: {y.shape}")

# Save unique values for each categorical column (needed for Streamlit app)
cat_values = {}
for col in categorical_cols:
    cat_values[col] = sorted(df[col].unique().tolist())
    print(f"  {col}: {cat_values[col]}")
results['cat_values'] = cat_values

# Build the ColumnTransformer for encoding
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='error'), categorical_cols)
    ],
    remainder='passthrough'
)

# Quick check: fit and see encoded feature names
preprocessor.fit(X)
encoded_feature_names = preprocessor.get_feature_names_out()
print(f"\nEncoded feature count: {len(encoded_feature_names)}")
print(f"Encoded feature names: {list(encoded_feature_names)}")
results['encoded_features'] = list(encoded_feature_names)


# ============================================================
# STEP 4: Feature Selection
# ============================================================
print("\n" + "=" * 60)
print("STEP 4: Feature Selection")
print("=" * 60)

# Transform features for analysis
X_encoded = preprocessor.transform(X)
X_encoded_df = pd.DataFrame(X_encoded, columns=encoded_feature_names)

# Correlation of each encoded feature with average_score
feature_correlations = X_encoded_df.corrwith(y).sort_values(ascending=False)
print("\nCorrelation of encoded features with average_score:")
print(feature_correlations.to_string())
results['feature_target_correlations'] = feature_correlations.to_dict()

# Feature importance from a quick Random Forest fit
rf_temp = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_temp.fit(X_encoded, y)
importances = pd.Series(rf_temp.feature_importances_, index=encoded_feature_names).sort_values(ascending=False)
print("\nRandom Forest Feature Importances:")
print(importances.to_string())
results['feature_importances'] = importances.to_dict()

# Plot feature importances
fig, ax = plt.subplots(figsize=(10, 6))
importances.plot(kind='barh', color='#4C72B0', ax=ax)
ax.set_title('Feature Importances (Random Forest)')
ax.set_xlabel('Importance')
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, '09_feature_importances.png'), dpi=150, bbox_inches='tight')
plt.close()
print("[Saved] 09_feature_importances.png")

insight_features = (
    "INSIGHT: Feature importance analysis reveals that the lunch type is the most influential "
    "predictor of student performance, followed by test preparation course completion and "
    "parental education level. Race/ethnicity groups also contribute meaningfully. "
    "All features carry some predictive value, so we retain all encoded features for model training."
)
print(f"\n{insight_features}")
results['insight_features'] = insight_features


# ============================================================
# STEP 5: Train/Test Split
# ============================================================
print("\n" + "=" * 60)
print("STEP 5: Train/Test Split")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTraining set: X_train {X_train.shape}, y_train {y_train.shape}")
print(f"Test set:     X_test  {X_test.shape},  y_test  {y_test.shape}")
results['train_shape'] = X_train.shape
results['test_shape'] = X_test.shape


# ============================================================
# STEP 6: Model Training
# ============================================================
print("\n" + "=" * 60)
print("STEP 6: Model Training")
print("=" * 60)

# --- Model 1: Linear Regression Pipeline ---
lr_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])
lr_pipeline.fit(X_train, y_train)
print("\n[OK] Linear Regression pipeline trained successfully.")

# --- Model 2: Random Forest Regressor Pipeline ---
rf_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ))
])
rf_pipeline.fit(X_train, y_train)
print("[OK] Random Forest Regressor pipeline trained successfully.")


# ============================================================
# STEP 7: Evaluation
# ============================================================
print("\n" + "=" * 60)
print("STEP 7: Model Evaluation")
print("=" * 60)

def evaluate_model(pipeline, X_test, y_test, model_name):
    """Evaluate a model and return metrics dictionary."""
    y_pred = pipeline.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    return {
        'Model': model_name,
        'R² Score': round(r2, 4),
        'MAE': round(mae, 4),
        'RMSE': round(rmse, 4),
        'y_pred': y_pred
    }

lr_results = evaluate_model(lr_pipeline, X_test, y_test, 'Linear Regression')
rf_results = evaluate_model(rf_pipeline, X_test, y_test, 'Random Forest')

# Comparison table
comparison_df = pd.DataFrame([
    {k: v for k, v in lr_results.items() if k != 'y_pred'},
    {k: v for k, v in rf_results.items() if k != 'y_pred'}
])
print("\n--- Model Comparison ---")
print(comparison_df.to_string(index=False))
results['model_comparison'] = comparison_df.to_dict('records')

# Determine the better model
if rf_results['R² Score'] >= lr_results['R² Score']:
    best_model_name = 'Random Forest'
    best_pipeline = rf_pipeline
    best_results = rf_results
else:
    best_model_name = 'Linear Regression'
    best_pipeline = lr_pipeline
    best_results = lr_results

results['best_model'] = best_model_name
print(f"\n[OK] Best model: {best_model_name} (R²={best_results['R² Score']}, MAE={best_results['MAE']}, RMSE={best_results['RMSE']})")

insight_model = (
    f"INSIGHT: The {best_model_name} model outperforms the other with an R² score of "
    f"{best_results['R² Score']}, MAE of {best_results['MAE']}, and RMSE of {best_results['RMSE']}. "
    f"The higher R² indicates it explains more variance in the target variable. "
    f"This is expected since {'Random Forest can capture non-linear relationships between features, ' if best_model_name == 'Random Forest' else 'Linear Regression provides a strong baseline, '}"
    f"making it the better choice for this prediction task."
)
print(f"\n{insight_model}")
results['insight_model'] = insight_model

# --- Plot: Predicted vs Actual (best model) ---
fig, ax = plt.subplots(figsize=(8, 8))
y_pred_best = best_results['y_pred']
ax.scatter(y_test, y_pred_best, alpha=0.5, color='#4C72B0', edgecolors='white', s=60)
# Perfect prediction line
min_val = min(y_test.min(), y_pred_best.min())
max_val = max(y_test.max(), y_pred_best.max())
ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
ax.set_title(f'Predicted vs Actual  - {best_model_name}')
ax.set_xlabel('Actual Average Score')
ax.set_ylabel('Predicted Average Score')
ax.legend()
# Add R² annotation
ax.text(0.05, 0.92, f'R² = {best_results["R² Score"]}', transform=ax.transAxes,
        fontsize=14, fontweight='bold', color='darkgreen',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen', alpha=0.7))
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, '10_predicted_vs_actual.png'), dpi=150, bbox_inches='tight')
plt.close()
print("[Saved] 10_predicted_vs_actual.png")

# --- Plot: Residuals ---
residuals = y_test - y_pred_best
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(y_pred_best, residuals, alpha=0.5, color='#DD8452', edgecolors='white', s=60)
ax.axhline(y=0, color='red', linestyle='--', linewidth=2)
ax.set_title(f'Residual Plot  - {best_model_name}')
ax.set_xlabel('Predicted Average Score')
ax.set_ylabel('Residual (Actual - Predicted)')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, '11_residuals.png'), dpi=150, bbox_inches='tight')
plt.close()
print("[Saved] 11_residuals.png")


# ============================================================
# STEP 8: Save the Best Model
# ============================================================
print("\n" + "=" * 60)
print("STEP 8: Saving Best Model")
print("=" * 60)

joblib.dump(best_pipeline, MODEL_PATH)
print(f"\n[OK] Model saved to: {MODEL_PATH}")

# Verify the saved model loads and predicts correctly
loaded_model = joblib.load(MODEL_PATH)
test_pred = loaded_model.predict(X_test.head(1))
print(f"[OK] Model loaded and verified  - test prediction: {test_pred[0]:.2f}")


# ============================================================
# STEP 9: Prediction Function Demo
# ============================================================
print("\n" + "=" * 60)
print("STEP 9: Prediction Function Demo")
print("=" * 60)

def predict_performance(gender, race_ethnicity, parental_education, lunch, test_prep):
    """
    Predict a student's average score based on their background.
    
    Parameters
    ----------
    gender : str
        'male' or 'female'
    race_ethnicity : str
        'group A', 'group B', 'group C', 'group D', or 'group E'
    parental_education : str
        e.g. "bachelor's degree", "some college", "master's degree", etc.
    lunch : str
        'standard' or 'free/reduced'
    test_prep : str
        'none' or 'completed'
    
    Returns
    -------
    float
        Predicted average score
    """
    model = joblib.load(MODEL_PATH)
    input_df = pd.DataFrame([{
        'gender': gender,
        'race/ethnicity': race_ethnicity,
        'parental level of education': parental_education,
        'lunch': lunch,
        'test preparation course': test_prep
    }])
    prediction = model.predict(input_df)[0]
    return round(prediction, 2)

# Demo predictions
demo_cases = [
    ('female', 'group B', "bachelor's degree", 'standard', 'completed'),
    ('male', 'group C', 'some college', 'free/reduced', 'none'),
    ('female', 'group E', "master's degree", 'standard', 'completed'),
    ('male', 'group A', 'high school', 'free/reduced', 'none'),
]

print("\n--- Demo Predictions ---")
for case in demo_cases:
    score = predict_performance(*case)
    print(f"  Gender={case[0]}, Race={case[1]}, Education={case[2]}, "
          f"Lunch={case[3]}, TestPrep={case[4]}  =>  Predicted: {score}")

results['demo_predictions'] = [
    {'inputs': {'gender': c[0], 'race_ethnicity': c[1], 'parental_education': c[2],
                'lunch': c[3], 'test_prep': c[4]},
     'predicted_score': predict_performance(*c)}
    for c in demo_cases
]


# ============================================================
# Save results as JSON for notebook generation
# ============================================================
# Convert non-serializable items
results_serializable = {}
for k, v in results.items():
    if isinstance(v, tuple):
        results_serializable[k] = list(v)
    elif isinstance(v, dict):
        results_serializable[k] = {str(kk): (float(vv) if isinstance(vv, (np.floating, float)) else 
                                              int(vv) if isinstance(vv, (np.integer, int)) else
                                              str(vv)) for kk, vv in v.items()}
    elif isinstance(v, str):
        results_serializable[k] = v
    else:
        results_serializable[k] = str(v)

results_json_path = os.path.join(BASE_DIR, 'notebooks', 'pipeline_results.json')
with open(results_json_path, 'w') as f:
    json.dump(results_serializable, f, indent=2)
print(f"\n[OK] Results saved to: {results_json_path}")


print("\n" + "=" * 60)
print("[OK] PIPELINE COMPLETE!")
print("=" * 60)
print(f"  Best model: {best_model_name}")
print(f"  R² Score: {best_results['R² Score']}")
print(f"  MAE: {best_results['MAE']}")
print(f"  RMSE: {best_results['RMSE']}")
print(f"  Model saved to: {MODEL_PATH}")
print(f"  Figures saved to: {FIGURES_DIR}")
print("=" * 60)
