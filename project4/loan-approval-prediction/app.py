import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from PIL import Image

# Set page config
st.set_page_config(
    page_title="Loan Approval Prediction System",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
    <style>
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
        border-radius: 5px;
        padding: 0.5rem 1rem;
        width: 100%;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    .success-text {
        color: #28a745;
        font-size: 24px;
        font-weight: bold;
    }
    .error-text {
        color: #dc3545;
        font-size: 24px;
        font-weight: bold;
    }
    .metric-card {
        background-color: var(--secondary-background-color);
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
        color: var(--text-color);
    }
    </style>
""", unsafe_allow_html=True)

# Helper function to load model and pipeline safely
@st.cache_resource
def load_assets():
    model_path = 'models/best_model.pkl'
    pipeline_path = 'models/preprocessing_pipeline.pkl'
    name_path = 'models/best_model_name.txt'
    
    model = None
    pipeline = None
    model_name = "Unknown Model"
    
    if os.path.exists(model_path):
        model = joblib.load(model_path)
    if os.path.exists(pipeline_path):
        pipeline = joblib.load(pipeline_path)
    if os.path.exists(name_path):
        with open(name_path, 'r') as f:
            model_name = f.read().strip()
            
    return model, pipeline, model_name

# Helper function to display image safely
# Streamlit versions differ on whether they support `use_container_width`.
def display_image(image_path, caption):
    if os.path.exists(image_path):
        img = Image.open(image_path)
        try:
            st.image(img, caption=caption, use_container_width=True)
        except TypeError:
            st.image(img, caption=caption)
    else:
        st.warning(f"Image not found at {image_path}. Please run train.py first.")

# Load assets
model, pipeline, model_name = load_assets()

# Sidebar Navigation
st.sidebar.title("🏦 Navigation")
page = st.sidebar.radio("Select a section:", 
                        ["Home / Overview", "Applicant Prediction", "Model Performance", "Data Insights"])

st.sidebar.markdown("---")
st.sidebar.info(
    "**Loan Approval Prediction Dashboard**\n\n"
    "This application predicts if a loan will be approved based on applicant details using Machine Learning."
)

if page == "Home / Overview":
    st.title("🏦 Loan Approval Prediction System")
    st.markdown("---")
    
    st.markdown("""
    ### Project Objective
    This web-based system predicts whether a loan application should be **Approved** or **Rejected** based on the applicant's financial and personal information. 
    It helps financial institutions automate the initial screening process.
    """)
    
    col1, col2, col3 = st.columns(3)
    
    dataset_size = 0
    if os.path.exists('data/loan_data.csv'):
        df = pd.read_csv('data/loan_data.csv')
        dataset_size = len(df)
        
    with col1:
        st.markdown('<div class="metric-card"><h3>Applicants Processed</h3><h2>{}</h2></div>'.format(dataset_size), unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="metric-card"><h3>Best Model</h3><h2>{}</h2></div>'.format(model_name), unsafe_allow_html=True)
    with col3:
        # We don't have the exact f1 score dynamically saved, so we mention it is the optimized one.
        st.markdown('<div class="metric-card"><h3>Model Status</h3><h2>Ready 🚀</h2></div>', unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    st.info("👈 Navigate using the sidebar to make predictions or view data insights.")

elif page == "Applicant Prediction":
    st.title("🧑‍💼 Applicant Prediction")
    st.markdown("Enter the applicant's details below to predict their loan status.")
    
    if model is None or pipeline is None:
        st.error("Model or preprocessing pipeline not found! Please run the training script first.")
    else:
        with st.form("prediction_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Personal Information")
                gender = st.selectbox("Gender", ["Male", "Female"])
                married = st.selectbox("Married", ["Yes", "No"])
                dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
                education = st.selectbox("Education", ["Graduate", "Not Graduate"])
                self_employed = st.selectbox("Self Employed", ["Yes", "No"])
                property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])
                
            with col2:
                st.subheader("Financial Information")
                applicant_income = st.number_input("Applicant Income ($)", min_value=0, value=5000, step=500)
                coapplicant_income = st.number_input("Coapplicant Income ($)", min_value=0, value=0, step=500)
                loan_amount = st.number_input("Loan Amount (in thousands $)", min_value=10, value=150, step=10)
                loan_amount_term = st.selectbox("Loan Amount Term (in days)", [120, 180, 240, 300, 360, 480], index=4)
                credit_history = st.selectbox("Credit History (1.0 = Good, 0.0 = Bad)", [1.0, 0.0])
                
            submit_button = st.form_submit_button(label="Predict Loan Status")
            
        if submit_button:
            # Create a dataframe for the input
            input_data = pd.DataFrame([{
                'Gender': gender,
                'Married': married,
                'Dependents': dependents,
                'Education': education,
                'Self_Employed': self_employed,
                'ApplicantIncome': applicant_income,
                'CoapplicantIncome': coapplicant_income,
                'LoanAmount': loan_amount,
                'Loan_Amount_Term': loan_amount_term,
                'Credit_History': credit_history,
                'Property_Area': property_area
            }])
            
            try:
                # Preprocess
                processed_data = pipeline.transform(input_data)
                
                # In case model is Naive Bayes and requires dense array
                if model_name == 'Naive Bayes' and hasattr(processed_data, "toarray"):
                    processed_data = processed_data.toarray()
                    
                # Predict
                prediction = model.predict(processed_data)[0]
                
                st.markdown("---")
                st.subheader("Prediction Result")
                
                if prediction == 1:
                    st.markdown('<p class="success-text">🎉 Loan Approved</p>', unsafe_allow_html=True)
                    st.success("Based on the provided details, this applicant is likely to be approved.")
                else:
                    st.markdown('<p class="error-text">❌ Loan Rejected</p>', unsafe_allow_html=True)
                    st.error("Based on the provided details, this applicant is likely to be rejected.")
                    
                st.markdown("### Explanation of Key Factors:")
                st.markdown(f"- **Credit History**: A value of {credit_history} heavily impacts this decision.")
                st.markdown(f"- **Total Income**: The combined income is ${applicant_income + coapplicant_income}.")
                st.markdown(f"- **Requested Loan**: ${loan_amount}k over {loan_amount_term} days.")
                
                st.caption("⚠️ Note: This is a machine-learning prediction and not a guaranteed banking decision.")
            except Exception as e:
                st.error(f"An error occurred during prediction: {e}")

elif page == "Model Performance":
    st.title("📊 Model Performance")
    st.markdown(f"The best performing model is **{model_name}**.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Model Comparison")
        display_image("plots/model_comparison.png", "F1-Score Comparison of All Models")
        
    with col2:
        st.subheader("Confusion Matrix")
        display_image("plots/confusion_matrix.png", f"Confusion Matrix for {model_name}")

elif page == "Data Insights":
    st.title("📈 Data Insights & EDA")
    st.markdown("Visualizing the key relationships in the historical dataset.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        display_image("plots/loan_status_distribution.png", "Loan Status Distribution")
        display_image("plots/income_distribution.png", "Applicant Income Distribution")
        
    with col2:
        display_image("plots/credit_history_vs_status.png", "Credit History vs Loan Status")
        display_image("plots/loan_amount_distribution.png", "Loan Amount Distribution")
