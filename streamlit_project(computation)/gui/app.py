import streamlit as st
import numpy as np
import pickle

# Set page layout to wide
st.set_page_config(layout="wide")

# Inject custom CSS for input font size and layout
st.markdown(""" <style>
div[data-testid="column"] > div {
padding: 20px;
}
/* تصغير عرض الحقول أكثر */
.stNumberInput, .stSelectbox, .stRadio, .stTextInput, .stSlider {
font-size: 18px !important;
width: 70% !important;  /* تصغير العرض */
}
label, .css-1cpxqw2 {
font-size: 30px !important;  /* تكبير حجم الخط في العناوين */
}
.stMarkdown {
font-size: 30px !important;  /* تكبير حجم الخط في النصوص */
}
h1 {
font-size: 60px !important;  /* تكبير حجم الخط في العنوان */
color: #d63384;
} </style>
""", unsafe_allow_html=True)

# Load model and tools
with open("trained_model.sav", "rb") as f:
    model = pickle.load(f)
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)
with open("pca.pkl", "rb") as f:
    pca = pickle.load(f)

# Logo and Title
st.markdown('<h1 style="text-align:center;">🔬 Diabites Disease Prediction</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align:center; font-size:20px;">📋 Please fill in the patient details below to predict the likelihood of heart disease.</p>', unsafe_allow_html=True)

# 3 Columns Layout
col1, col2, col3 = st.columns([1, 1, 1], gap="large")

with col1:
    st.subheader("🧍 Personal Info")
    age = st.number_input("Age", 0, 120, 50)
    sex = st.radio("Sex", ["Male", "Female"])
    bmi = st.number_input("BMI", 10.0, 50.0, 25.0, format="%.1f")
    income = st.selectbox("Income (0 - Low, 4 - High)", [0, 1, 2, 3, 4])
    education = st.selectbox("Education (0 - No High School, 1 - High School, 2 - Some College, 3 - Bachelors, 4 - Masters, 5 - PhD)", [0, 1, 2, 3, 4, 5])

with col2:
    st.subheader("❤️ Health Conditions")
    highbp = st.selectbox("High Blood Pressure", [0, 1])
    highchol = st.selectbox("High Cholesterol", [0, 1])
    cholcheck = st.selectbox("Had Cholesterol Check", [0, 1])
    smoker = st.selectbox("Smoker", [0, 1])
    stroke = st.selectbox("Stroke", [0, 1])
    heart_disease_or_attack = st.selectbox("Heart Disease or Heart Attack", [0, 1])
    diff_walk = st.selectbox("Difficulty Walking", [0, 1])

with col3:
    st.subheader("🥦 Lifestyle & General Health")
    phys_activity = st.selectbox("Physical Activity", [0, 1])
    fruits = st.selectbox("Eats Fruits Regularly", [0, 1])
    veggies = st.selectbox("Eats Vegetables Regularly", [0, 1])
    hvy_alcohol = st.selectbox("Heavy Alcohol Consumption", [0, 1])
    any_healthcare = st.selectbox("Has Any Healthcare Coverage", [0, 1])
    no_docbc_cost = st.selectbox("Avoided Doctor Due to Cost", [0, 1])
    gen_health = st.selectbox("General Health (0 - Poor, 4 - Excellent)", [0, 1, 2, 3, 4])
    ment_health = st.number_input("Days of Poor Mental Health (0-30)", 0, 30, 5)
    phys_health = st.number_input("Days of Poor Physical Health (0-30)", 0, 30, 5)

# Convert gender
sex = 1 if sex == "Male" else 0

# Predict Button
st.markdown("---")
if st.button("🔍 Predict"):
    input_data = np.array([[highbp, highchol, cholcheck, bmi, smoker, stroke,
                            heart_disease_or_attack, phys_activity, fruits, veggies,
                            hvy_alcohol, any_healthcare, no_docbc_cost, gen_health,
                            ment_health, phys_health, diff_walk, sex, age, income, education]])  # Add education here
    try:
        input_scaled = scaler.transform(input_data)
        input_pca = pca.transform(input_scaled)
        prediction = model.predict(input_pca)[0]
        if prediction == 1:
            st.error("❌ The patient is likely to have heart disease.")
        else:
            st.success("✅ The patient is not likely to have heart disease.")
    except Exception as e:
        st.error(f"An error occurred during prediction: {str(e)}")
