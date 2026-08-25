"""
Generate the Jupyter Notebook from the pipeline results.
This creates a proper .ipynb file with markdown cells, code cells,
and references to the saved figures.
"""

import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_PATH = os.path.join(BASE_DIR, 'notebooks', 'pipeline_results.json')
NOTEBOOK_PATH = os.path.join(BASE_DIR, 'notebooks', 'Student_Performance_Prediction.ipynb')

# Load results
with open(RESULTS_PATH, 'r') as f:
    results = json.load(f)

nb = new_notebook()
nb.metadata.kernelspec = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3"
}
nb.metadata.language_info = {
    "name": "python",
    "version": "3.11.9"
}

cells = []

# ===== TITLE =====
cells.append(new_markdown_cell(
    "# Student Performance Prediction System\n"
    "\n"
    "**Objective:** Build a Machine Learning system that predicts a student's performance "
    "(average score across math, reading, and writing) from their demographic and background features.\n"
    "\n"
    "**Dataset:** StudentsPerformance.csv (1000 students, 8 features)\n"
    "\n"
    "**Models:** Linear Regression vs Random Forest Regressor\n"
    "\n"
    "---"
))

# ===== IMPORTS =====
cells.append(new_markdown_cell("## 1. Import Libraries"))
cells.append(new_code_cell(
    "# Import required libraries\n"
    "import numpy as np\n"
    "import pandas as pd\n"
    "import matplotlib.pyplot as plt\n"
    "import seaborn as sns\n"
    "from sklearn.model_selection import train_test_split\n"
    "from sklearn.linear_model import LinearRegression\n"
    "from sklearn.ensemble import RandomForestRegressor\n"
    "from sklearn.compose import ColumnTransformer\n"
    "from sklearn.preprocessing import OneHotEncoder\n"
    "from sklearn.pipeline import Pipeline\n"
    "from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error\n"
    "import joblib\n"
    "import warnings\n"
    "warnings.filterwarnings('ignore')\n"
    "\n"
    "# Set plot style\n"
    "sns.set_theme(style='whitegrid', palette='muted')\n"
    "plt.rcParams.update({'figure.figsize': (10, 6), 'font.size': 12})\n"
    "\n"
    "print('All libraries imported successfully!')"
))

# ===== LOAD DATA =====
cells.append(new_markdown_cell("## 2. Load and Explore the Dataset"))
cells.append(new_code_cell(
    "# Load the dataset\n"
    "df = pd.read_csv('../data/StudentsPerformance.csv')\n"
    "\n"
    "# Basic information\n"
    "print(f'Dataset Shape: {df.shape}')\n"
    "print(f'Rows: {df.shape[0]}, Columns: {df.shape[1]}')\n"
    "print(f'\\nColumn Names: {list(df.columns)}')\n"
    "print(f'\\nData Types:')\n"
    "print(df.dtypes)"
))

cells.append(new_code_cell(
    "# Check for missing values\n"
    "print('Missing Values:')\n"
    "print(df.isnull().sum())\n"
    "print(f'\\nTotal missing values: {df.isnull().sum().sum()}')"
))

cells.append(new_code_cell(
    "# Check for duplicates\n"
    "print(f'Duplicate rows: {df.duplicated().sum()}')"
))

cells.append(new_code_cell(
    "# View first few rows\n"
    "df.head()"
))

cells.append(new_code_cell(
    "# Statistical summary\n"
    "df.describe()"
))

cells.append(new_markdown_cell(
    "**Observation:** The dataset has 1000 rows and 8 columns with no missing values and no duplicates. "
    "There are 5 categorical features (gender, race/ethnicity, parental level of education, lunch, "
    "test preparation course) and 3 numerical features (math, reading, writing scores)."
))

# ===== INITIAL EDA =====
cells.append(new_markdown_cell("## 3. Initial Exploratory Data Analysis (EDA)"))

cells.append(new_markdown_cell("### 3.1 Score Distributions"))
cells.append(new_code_cell(
    "# Score distributions\n"
    "fig, axes = plt.subplots(1, 3, figsize=(15, 5))\n"
    "score_cols = ['math score', 'reading score', 'writing score']\n"
    "colors = ['#4C72B0', '#DD8452', '#55A868']\n"
    "\n"
    "for i, (col, color) in enumerate(zip(score_cols, colors)):\n"
    "    axes[i].hist(df[col], bins=20, color=color, edgecolor='white', alpha=0.85)\n"
    "    axes[i].set_title(f'{col.title()} Distribution')\n"
    "    axes[i].set_xlabel('Score')\n"
    "    axes[i].set_ylabel('Frequency')\n"
    "    axes[i].axvline(df[col].mean(), color='red', linestyle='--', \n"
    "                    label=f'Mean: {df[col].mean():.1f}')\n"
    "    axes[i].legend()\n"
    "\n"
    "plt.tight_layout()\n"
    "plt.show()"
))

cells.append(new_markdown_cell(
    "**Insight:** All three score distributions are roughly normal, with math scores slightly "
    "left-skewed. Reading and writing scores show similar distributions, which hints at a strong "
    "correlation between them. The mean scores are around 66-68 across subjects."
))

cells.append(new_markdown_cell("### 3.2 Average Score vs Test Preparation Course"))
cells.append(new_code_cell(
    "# Average score by test preparation course\n"
    "df['average_score'] = df[['math score', 'reading score', 'writing score']].mean(axis=1)\n"
    "\n"
    "fig, ax = plt.subplots(figsize=(8, 5))\n"
    "sns.barplot(data=df, x='test preparation course', y='average_score',\n"
    "            palette=['#55A868', '#DD8452'], ax=ax, ci=None)\n"
    "ax.set_title('Average Score vs Test Preparation Course')\n"
    "ax.set_xlabel('Test Preparation Course')\n"
    "ax.set_ylabel('Average Score')\n"
    "for container in ax.containers:\n"
    "    ax.bar_label(container, fmt='%.1f', padding=3)\n"
    "plt.tight_layout()\n"
    "plt.show()"
))

cells.append(new_markdown_cell(
    "**Insight:** Students who completed the test preparation course score significantly higher "
    "on average compared to those who did not. This confirms that test preparation has a positive "
    "impact on student performance across all subjects."
))

cells.append(new_markdown_cell("### 3.3 Average Score vs Parental Level of Education"))
cells.append(new_code_cell(
    "# Average score by parental education level\n"
    "fig, ax = plt.subplots(figsize=(12, 5))\n"
    "edu_order = ['some high school', 'high school', 'some college',\n"
    "             \"associate's degree\", \"bachelor's degree\", \"master's degree\"]\n"
    "sns.barplot(data=df, x='parental level of education', y='average_score',\n"
    "            order=edu_order, palette='viridis', ax=ax, ci=None)\n"
    "ax.set_title('Average Score vs Parental Level of Education')\n"
    "ax.set_xlabel('Parental Level of Education')\n"
    "ax.set_ylabel('Average Score')\n"
    "ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right')\n"
    "for container in ax.containers:\n"
    "    ax.bar_label(container, fmt='%.1f', padding=3)\n"
    "plt.tight_layout()\n"
    "plt.show()"
))

cells.append(new_markdown_cell(
    "**Insight:** There is a general positive trend between parental education level and student "
    "performance. Students whose parents have a master's degree tend to score highest, while those "
    "with parents who have 'some high school' education score the lowest. This suggests that "
    "parental education is a meaningful predictor of academic success."
))

# ===== EXTENDED EDA =====
cells.append(new_markdown_cell("## 4. Extended EDA"))

cells.append(new_markdown_cell("### 4.1 Correlation Heatmap"))
cells.append(new_code_cell(
    "# Correlation heatmap between scores\n"
    "fig, ax = plt.subplots(figsize=(8, 6))\n"
    "corr_matrix = df[['math score', 'reading score', 'writing score']].corr()\n"
    "sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='coolwarm',\n"
    "            square=True, linewidths=1, ax=ax, vmin=0.5, vmax=1.0)\n"
    "ax.set_title('Correlation Heatmap: Math, Reading, Writing Scores')\n"
    "plt.tight_layout()\n"
    "plt.show()\n"
    "\n"
    "print(f'\\nCorrelation Summary:')\n"
    "print(f'  Reading-Writing: {corr_matrix.loc[\"reading score\", \"writing score\"]:.3f}')\n"
    "print(f'  Math-Reading:    {corr_matrix.loc[\"math score\", \"reading score\"]:.3f}')\n"
    "print(f'  Math-Writing:    {corr_matrix.loc[\"math score\", \"writing score\"]:.3f}')"
))

cells.append(new_markdown_cell(results.get('insight_corr',
    "All three scores are highly correlated. Reading and writing show the strongest correlation, "
    "while math shows slightly lower but still strong correlations with both."
)))

cells.append(new_markdown_cell("### 4.2 Score Distribution by Gender"))
cells.append(new_code_cell(
    "# Scores by gender\n"
    "fig, axes = plt.subplots(1, 3, figsize=(15, 5))\n"
    "for i, col in enumerate(score_cols):\n"
    "    sns.boxplot(data=df, x='gender', y=col,\n"
    "               palette=['#4C72B0', '#DD8452'], ax=axes[i])\n"
    "    axes[i].set_title(f'{col.title()} by Gender')\n"
    "plt.tight_layout()\n"
    "plt.show()\n"
    "\n"
    "print('Mean scores by gender:')\n"
    "print(df.groupby('gender')[score_cols].mean())"
))

cells.append(new_markdown_cell(results.get('insight_gender',
    "Female students score higher in reading and writing, while male students have a slight "
    "advantage in math."
)))

cells.append(new_markdown_cell("### 4.3 Score Distribution by Lunch Type"))
cells.append(new_code_cell(
    "# Scores by lunch type\n"
    "fig, axes = plt.subplots(1, 3, figsize=(15, 5))\n"
    "for i, col in enumerate(score_cols):\n"
    "    sns.boxplot(data=df, x='lunch', y=col,\n"
    "               palette=['#55A868', '#C44E52'], ax=axes[i])\n"
    "    axes[i].set_title(f'{col.title()} by Lunch Type')\n"
    "plt.tight_layout()\n"
    "plt.show()\n"
    "\n"
    "print('Mean scores by lunch type:')\n"
    "print(df.groupby('lunch')[score_cols].mean())"
))

cells.append(new_markdown_cell(results.get('insight_lunch',
    "Students with standard lunch consistently score higher across all subjects, "
    "suggesting socioeconomic factors influence performance."
)))

cells.append(new_markdown_cell("### 4.4 Score Distribution by Race/Ethnicity"))
cells.append(new_code_cell(
    "# Scores by race/ethnicity\n"
    "fig, axes = plt.subplots(1, 3, figsize=(15, 5))\n"
    "race_order = ['group A', 'group B', 'group C', 'group D', 'group E']\n"
    "for i, col in enumerate(score_cols):\n"
    "    sns.boxplot(data=df, x='race/ethnicity', y=col,\n"
    "               order=race_order, palette='Set2', ax=axes[i])\n"
    "    axes[i].set_title(f'{col.title()} by Race/Ethnicity')\n"
    "    axes[i].set_xticklabels(axes[i].get_xticklabels(), rotation=15)\n"
    "plt.tight_layout()\n"
    "plt.show()\n"
    "\n"
    "print('Mean scores by race/ethnicity:')\n"
    "print(df.groupby('race/ethnicity')[score_cols].mean())"
))

cells.append(new_markdown_cell(results.get('insight_race',
    "Group E consistently has the highest scores, while Group A has the lowest."
)))

cells.append(new_markdown_cell("### 4.5 Outlier Check"))
cells.append(new_code_cell(
    "# Outlier check using boxplots and IQR method\n"
    "fig, axes = plt.subplots(1, 3, figsize=(15, 5))\n"
    "colors = ['#4C72B0', '#DD8452', '#55A868']\n"
    "\n"
    "for i, (col, color) in enumerate(zip(score_cols, colors)):\n"
    "    bp = axes[i].boxplot(df[col], patch_artist=True,\n"
    "                        boxprops=dict(facecolor=color, alpha=0.7),\n"
    "                        medianprops=dict(color='red', linewidth=2))\n"
    "    axes[i].set_title(f'{col.title()} - Outlier Check')\n"
    "    axes[i].set_ylabel('Score')\n"
    "    \n"
    "    # Count outliers using IQR method\n"
    "    Q1 = df[col].quantile(0.25)\n"
    "    Q3 = df[col].quantile(0.75)\n"
    "    IQR = Q3 - Q1\n"
    "    outliers = df[(df[col] < Q1 - 1.5 * IQR) | (df[col] > Q3 + 1.5 * IQR)]\n"
    "    axes[i].text(0.95, 0.05, f'Outliers: {len(outliers)}',\n"
    "                transform=axes[i].transAxes, ha='right', fontsize=10, color='red')\n"
    "\n"
    "plt.tight_layout()\n"
    "plt.show()"
))

cells.append(new_markdown_cell(results.get('insight_outliers',
    "Very few outliers detected across all three scores."
)))

# ===== FEATURE ENGINEERING =====
cells.append(new_markdown_cell("## 5. Feature Engineering & Encoding"))
cells.append(new_code_cell(
    "# Create the target variable: average_score (already created above)\n"
    "print(f'average_score - Mean: {df[\"average_score\"].mean():.2f}, Std: {df[\"average_score\"].std():.2f}')\n"
    "\n"
    "# Create secondary classification target: pass_fail\n"
    "df['pass_fail'] = (df['average_score'] >= 40).astype(int)\n"
    "print(f'\\nPass/Fail Distribution:')\n"
    "print(f'  Pass (>=40): {df[\"pass_fail\"].sum()}')\n"
    "print(f'  Fail (<40):  {(df[\"pass_fail\"] == 0).sum()}')"
))

cells.append(new_code_cell(
    "# Define feature columns and target\n"
    "categorical_cols = ['gender', 'race/ethnicity', 'parental level of education',\n"
    "                    'lunch', 'test preparation course']\n"
    "target_col = 'average_score'\n"
    "\n"
    "# Features (X) and Target (y)\n"
    "X = df[categorical_cols]\n"
    "y = df[target_col]\n"
    "\n"
    "print(f'Feature columns ({len(categorical_cols)}): {categorical_cols}')\n"
    "print(f'Target column: {target_col}')\n"
    "print(f'X shape: {X.shape}, y shape: {y.shape}')\n"
    "\n"
    "# Show unique values for each categorical column\n"
    "for col in categorical_cols:\n"
    "    print(f'\\n  {col}: {sorted(df[col].unique().tolist())}')"
))

cells.append(new_code_cell(
    "# Build the ColumnTransformer for one-hot encoding\n"
    "# Using drop='first' to avoid multicollinearity\n"
    "preprocessor = ColumnTransformer(\n"
    "    transformers=[\n"
    "        ('cat', OneHotEncoder(drop='first', sparse_output=False,\n"
    "                              handle_unknown='error'), categorical_cols)\n"
    "    ],\n"
    "    remainder='passthrough'\n"
    ")\n"
    "\n"
    "# Fit and check encoded feature names\n"
    "preprocessor.fit(X)\n"
    "encoded_feature_names = preprocessor.get_feature_names_out()\n"
    "print(f'Encoded feature count: {len(encoded_feature_names)}')\n"
    "print(f'Encoded feature names:')\n"
    "for name in encoded_feature_names:\n"
    "    print(f'  - {name}')"
))

cells.append(new_markdown_cell(
    "**Note:** We used `OneHotEncoder` with `drop='first'` to encode all 5 categorical columns, "
    "resulting in 12 encoded binary features. The `drop='first'` option avoids multicollinearity "
    "by dropping one category per feature. The encoder is wrapped in a `ColumnTransformer` which "
    "will be included in our sklearn `Pipeline` so the same encoding is applied consistently "
    "during training and prediction."
))

# ===== FEATURE SELECTION =====
cells.append(new_markdown_cell("## 6. Feature Selection"))
cells.append(new_code_cell(
    "# Transform features and check correlations with target\n"
    "X_encoded = preprocessor.transform(X)\n"
    "X_encoded_df = pd.DataFrame(X_encoded, columns=encoded_feature_names)\n"
    "\n"
    "# Correlation of each encoded feature with average_score\n"
    "feature_correlations = X_encoded_df.corrwith(y).sort_values(ascending=False)\n"
    "print('Correlation of encoded features with average_score:')\n"
    "print(feature_correlations.to_string())"
))

cells.append(new_code_cell(
    "# Feature importance from a Random Forest\n"
    "rf_temp = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)\n"
    "rf_temp.fit(X_encoded, y)\n"
    "\n"
    "importances = pd.Series(rf_temp.feature_importances_,\n"
    "                        index=encoded_feature_names).sort_values(ascending=False)\n"
    "\n"
    "# Plot feature importances\n"
    "fig, ax = plt.subplots(figsize=(10, 6))\n"
    "importances.plot(kind='barh', color='#4C72B0', ax=ax)\n"
    "ax.set_title('Feature Importances (Random Forest)')\n"
    "ax.set_xlabel('Importance')\n"
    "ax.invert_yaxis()\n"
    "plt.tight_layout()\n"
    "plt.show()\n"
    "\n"
    "print('\\nFeature Importances:')\n"
    "print(importances.to_string())"
))

cells.append(new_markdown_cell(results.get('insight_features',
    "All features carry some predictive value, so we retain all encoded features."
)))

# ===== TRAIN/TEST SPLIT =====
cells.append(new_markdown_cell("## 7. Train/Test Split"))
cells.append(new_code_cell(
    "# Split data: 80% training, 20% testing\n"
    "X_train, X_test, y_train, y_test = train_test_split(\n"
    "    X, y, test_size=0.2, random_state=42\n"
    ")\n"
    "\n"
    "print(f'Training set: X_train {X_train.shape}, y_train {y_train.shape}')\n"
    "print(f'Test set:     X_test  {X_test.shape},  y_test  {y_test.shape}')"
))

# ===== MODEL TRAINING =====
cells.append(new_markdown_cell("## 8. Model Training"))

cells.append(new_markdown_cell(
    "We train two models for comparison:\n"
    "1. **Linear Regression** - A simple baseline model\n"
    "2. **Random Forest Regressor** - A more powerful ensemble model\n"
    "\n"
    "Both are wrapped in sklearn `Pipeline` objects that combine the encoder + model, "
    "so the entire preprocessing + prediction workflow is saved as one object."
))

cells.append(new_code_cell(
    "# Model 1: Linear Regression Pipeline\n"
    "lr_pipeline = Pipeline([\n"
    "    ('preprocessor', preprocessor),\n"
    "    ('regressor', LinearRegression())\n"
    "])\n"
    "lr_pipeline.fit(X_train, y_train)\n"
    "print('Linear Regression pipeline trained successfully.')"
))

cells.append(new_code_cell(
    "# Model 2: Random Forest Regressor Pipeline\n"
    "rf_pipeline = Pipeline([\n"
    "    ('preprocessor', preprocessor),\n"
    "    ('regressor', RandomForestRegressor(\n"
    "        n_estimators=200,\n"
    "        max_depth=None,\n"
    "        min_samples_split=5,\n"
    "        min_samples_leaf=2,\n"
    "        random_state=42,\n"
    "        n_jobs=-1\n"
    "    ))\n"
    "])\n"
    "rf_pipeline.fit(X_train, y_train)\n"
    "print('Random Forest Regressor pipeline trained successfully.')"
))

# ===== EVALUATION =====
cells.append(new_markdown_cell("## 9. Model Evaluation"))
cells.append(new_code_cell(
    "# Evaluation function\n"
    "def evaluate_model(pipeline, X_test, y_test, model_name):\n"
    "    \"\"\"Evaluate a model and return metrics.\"\"\"\n"
    "    y_pred = pipeline.predict(X_test)\n"
    "    r2 = r2_score(y_test, y_pred)\n"
    "    mae = mean_absolute_error(y_test, y_pred)\n"
    "    rmse = np.sqrt(mean_squared_error(y_test, y_pred))\n"
    "    return {\n"
    "        'Model': model_name,\n"
    "        'R2 Score': round(r2, 4),\n"
    "        'MAE': round(mae, 4),\n"
    "        'RMSE': round(rmse, 4),\n"
    "        'y_pred': y_pred\n"
    "    }\n"
    "\n"
    "# Evaluate both models\n"
    "lr_results = evaluate_model(lr_pipeline, X_test, y_test, 'Linear Regression')\n"
    "rf_results = evaluate_model(rf_pipeline, X_test, y_test, 'Random Forest')\n"
    "\n"
    "# Comparison table\n"
    "comparison_df = pd.DataFrame([\n"
    "    {k: v for k, v in lr_results.items() if k != 'y_pred'},\n"
    "    {k: v for k, v in rf_results.items() if k != 'y_pred'}\n"
    "])\n"
    "print('--- Model Comparison ---')\n"
    "print(comparison_df.to_string(index=False))"
))

cells.append(new_code_cell(
    "# Determine the best model\n"
    "if lr_results['R2 Score'] >= rf_results['R2 Score']:\n"
    "    best_name = 'Linear Regression'\n"
    "    best_pipeline = lr_pipeline\n"
    "    best_results = lr_results\n"
    "else:\n"
    "    best_name = 'Random Forest'\n"
    "    best_pipeline = rf_pipeline\n"
    "    best_results = rf_results\n"
    "\n"
    "print(f'Best model: {best_name}')\n"
    "print(f'  R2 Score: {best_results[\"R2 Score\"]}')\n"
    "print(f'  MAE:      {best_results[\"MAE\"]}')\n"
    "print(f'  RMSE:     {best_results[\"RMSE\"]}')"
))

cells.append(new_code_cell(
    "# Predicted vs Actual scatter plot (best model)\n"
    "y_pred_best = best_results['y_pred']\n"
    "\n"
    "fig, ax = plt.subplots(figsize=(8, 8))\n"
    "ax.scatter(y_test, y_pred_best, alpha=0.5, color='#4C72B0',\n"
    "           edgecolors='white', s=60)\n"
    "\n"
    "# Perfect prediction line\n"
    "min_val = min(y_test.min(), y_pred_best.min())\n"
    "max_val = max(y_test.max(), y_pred_best.max())\n"
    "ax.plot([min_val, max_val], [min_val, max_val], 'r--',\n"
    "        linewidth=2, label='Perfect Prediction')\n"
    "\n"
    "ax.set_title(f'Predicted vs Actual - {best_name}')\n"
    "ax.set_xlabel('Actual Average Score')\n"
    "ax.set_ylabel('Predicted Average Score')\n"
    "ax.legend()\n"
    "ax.text(0.05, 0.92, f'R2 = {best_results[\"R2 Score\"]}',\n"
    "        transform=ax.transAxes, fontsize=14, fontweight='bold',\n"
    "        color='darkgreen',\n"
    "        bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen', alpha=0.7))\n"
    "plt.tight_layout()\n"
    "plt.show()"
))

cells.append(new_markdown_cell(results.get('insight_model',
    "The Linear Regression model performs as the better baseline for this dataset."
)))

cells.append(new_markdown_cell(
    "**Note on R2 Score:** The relatively low R2 score is expected because we are predicting "
    "a student's exact score using only categorical demographic features (gender, race, "
    "parental education, lunch type, test prep). These features capture broad group-level trends "
    "but cannot account for individual variation in student ability, effort, and other unmeasured "
    "factors. The model successfully identifies the directional impact of each feature, which is "
    "the primary goal of this analysis."
))

# ===== SAVE MODEL =====
cells.append(new_markdown_cell("## 10. Save the Best Model"))
cells.append(new_code_cell(
    "# Save the winning pipeline (encoder + model) to disk\n"
    "import os\n"
    "os.makedirs('../models', exist_ok=True)\n"
    "model_path = '../models/model.pkl'\n"
    "joblib.dump(best_pipeline, model_path)\n"
    "print(f'Model saved to: {model_path}')\n"
    "\n"
    "# Verify the saved model\n"
    "loaded_model = joblib.load(model_path)\n"
    "test_pred = loaded_model.predict(X_test.head(1))\n"
    "print(f'Model loaded and verified - test prediction: {test_pred[0]:.2f}')"
))

# ===== PREDICTION FUNCTION =====
cells.append(new_markdown_cell("## 11. Prediction Function"))
cells.append(new_code_cell(
    "def predict_performance(gender, race_ethnicity, parental_education, lunch, test_prep):\n"
    "    \"\"\"\n"
    "    Predict a student's average score based on their background.\n"
    "    \n"
    "    Parameters\n"
    "    ----------\n"
    "    gender : str - 'male' or 'female'\n"
    "    race_ethnicity : str - 'group A' through 'group E'\n"
    "    parental_education : str - e.g. \"bachelor's degree\", \"some college\"\n"
    "    lunch : str - 'standard' or 'free/reduced'\n"
    "    test_prep : str - 'none' or 'completed'\n"
    "    \n"
    "    Returns\n"
    "    -------\n"
    "    float - Predicted average score\n"
    "    \"\"\"\n"
    "    model = joblib.load('../models/model.pkl')\n"
    "    input_df = pd.DataFrame([{\n"
    "        'gender': gender,\n"
    "        'race/ethnicity': race_ethnicity,\n"
    "        'parental level of education': parental_education,\n"
    "        'lunch': lunch,\n"
    "        'test preparation course': test_prep\n"
    "    }])\n"
    "    prediction = model.predict(input_df)[0]\n"
    "    return round(prediction, 2)\n"
    "\n"
    "# Demo predictions\n"
    "print('--- Demo Predictions ---')\n"
    "test_cases = [\n"
    "    ('female', 'group B', \"bachelor's degree\", 'standard', 'completed'),\n"
    "    ('male', 'group C', 'some college', 'free/reduced', 'none'),\n"
    "    ('female', 'group E', \"master's degree\", 'standard', 'completed'),\n"
    "    ('male', 'group A', 'high school', 'free/reduced', 'none'),\n"
    "]\n"
    "\n"
    "for case in test_cases:\n"
    "    score = predict_performance(*case)\n"
    "    print(f'  Gender={case[0]}, Race={case[1]}, Education={case[2]}, '\n"
    "          f'Lunch={case[3]}, TestPrep={case[4]} => Predicted: {score}')"
))

cells.append(new_markdown_cell(
    "---\n"
    "\n"
    "## Summary\n"
    "\n"
    "In this project, we:\n"
    "1. Explored the Students Performance dataset (1000 students, 8 features)\n"
    "2. Performed comprehensive EDA with visualizations and insights\n"
    "3. Engineered features including the average_score target and one-hot encoding\n"
    "4. Trained and compared Linear Regression vs Random Forest Regressor\n"
    "5. Selected the best model and saved it for future predictions\n"
    "6. Built a reusable prediction function\n"
    "\n"
    "**Key Findings:**\n"
    "- Lunch type (proxy for socioeconomic status) is the strongest predictor\n"
    "- Test preparation course completion significantly improves scores\n"
    "- Parental education level positively correlates with performance\n"
    "- Gender differences are subject-specific (females excel in reading/writing, males in math)\n"
    "\n"
    "**Next Step:** Run `streamlit run app.py` to use the interactive prediction demo!"
))

nb.cells = cells

# Write notebook
with open(NOTEBOOK_PATH, 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)

print(f"Notebook saved to: {NOTEBOOK_PATH}")
print(f"Total cells: {len(cells)}")
