"""
Student Performance Prediction - Streamlit App
================================================
A simple, interactive prediction demo that loads the trained model
and predicts a student's average score from their background features.

Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import joblib
import os

# ============================================================
# Page Configuration
# ============================================================
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)

# ============================================================
# Custom CSS for a clean, modern look
# ============================================================
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
    }
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 15px;
        padding: 2rem;
        text-align: center;
        color: white;
        margin: 1rem 0;
    }
    .prediction-score {
        font-size: 3rem;
        font-weight: bold;
        margin: 0.5rem 0;
    }
    .prediction-label {
        font-size: 1.1rem;
        opacity: 0.9;
    }
    .info-box {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    .stSelectbox label {
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# Load Model
# ============================================================
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'model.pkl')

@st.cache_resource
def load_model():
    """Load the trained model pipeline from disk."""
    return joblib.load(MODEL_PATH)

# ============================================================
# Prediction Function
# ============================================================
def predict_performance(gender, race_ethnicity, parental_education, lunch, test_prep):
    """
    Predict a student's average score based on their background.
    
    Parameters
    ----------
    gender : str - 'male' or 'female'
    race_ethnicity : str - 'group A' through 'group E'
    parental_education : str - e.g. "bachelor's degree", "some college"
    lunch : str - 'standard' or 'free/reduced'
    test_prep : str - 'none' or 'completed'
    
    Returns
    -------
    float - Predicted average score
    """
    model = load_model()
    input_df = pd.DataFrame([{
        'gender': gender,
        'race/ethnicity': race_ethnicity,
        'parental level of education': parental_education,
        'lunch': lunch,
        'test preparation course': test_prep
    }])
    prediction = model.predict(input_df)[0]
    return round(prediction, 2)

# ============================================================
# App Layout
# ============================================================

# Header
st.markdown("<div class='main-header'>", unsafe_allow_html=True)
st.title("🎓 Student Performance Predictor")
st.markdown(
    "Predict a student's average score (math + reading + writing) "
    "based on their demographic and background features."
)
st.markdown("</div>", unsafe_allow_html=True)

st.divider()

# Input Form
st.subheader("📝 Enter Student Details")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox(
        "Gender",
        options=['female', 'male'],
        help="Select the student's gender"
    )
    
    race_ethnicity = st.selectbox(
        "Race / Ethnicity",
        options=['group A', 'group B', 'group C', 'group D', 'group E'],
        index=2,
        help="Select the student's race/ethnicity group"
    )
    
    parental_education = st.selectbox(
        "Parental Level of Education",
        options=[
            'some high school',
            'high school', 
            'some college',
            "associate's degree",
            "bachelor's degree",
            "master's degree"
        ],
        index=2,
        help="Select the highest education level of the student's parent(s)"
    )

with col2:
    lunch = st.selectbox(
        "Lunch Type",
        options=['standard', 'free/reduced'],
        help="'Standard' indicates full-price lunch; 'free/reduced' indicates subsidized lunch"
    )
    
    test_prep = st.selectbox(
        "Test Preparation Course",
        options=['completed', 'none'],
        help="Whether the student completed a test preparation course"
    )

st.divider()

# Predict Button
if st.button("🔮 Predict Score", type="primary", use_container_width=True):
    # Make prediction
    predicted_score = predict_performance(
        gender, race_ethnicity, parental_education, lunch, test_prep
    )
    
    # Determine pass/fail and color
    status = "PASS ✅" if predicted_score >= 40 else "FAIL ❌"
    
    # Display result
    st.markdown(f"""
    <div class="prediction-box">
        <div class="prediction-label">Predicted Average Score</div>
        <div class="prediction-score">{predicted_score:.1f} / 100</div>
        <div class="prediction-label">Status: {status}</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Show input summary
    with st.expander("📋 Input Summary", expanded=True):
        summary_df = pd.DataFrame([{
            'Feature': 'Gender',
            'Value': gender.title()
        }, {
            'Feature': 'Race/Ethnicity',
            'Value': race_ethnicity.title()
        }, {
            'Feature': 'Parental Education',
            'Value': parental_education.title()
        }, {
            'Feature': 'Lunch Type',
            'Value': lunch.title()
        }, {
            'Feature': 'Test Preparation',
            'Value': test_prep.title()
        }])
        st.table(summary_df)

# Footer info
st.divider()
with st.expander("ℹ️ About this Model"):
    st.markdown("""
    **Model:** Linear Regression with One-Hot Encoded categorical features
    
    **Training Data:** 1,000 student records from the Students Performance dataset
    
    **Features Used:**
    - Gender (male/female)
    - Race/Ethnicity (group A-E)
    - Parental Level of Education (6 levels)
    - Lunch Type (standard / free/reduced)
    - Test Preparation Course (completed / none)
    
    **Target:** Average of math, reading, and writing scores
    
    **Note:** This model predicts based on demographic patterns in the training data. 
    Individual performance may vary significantly based on personal effort, aptitude, 
    and other factors not captured in these features.
    """)
