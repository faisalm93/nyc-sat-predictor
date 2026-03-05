
import streamlit as st
import joblib
import pandas as pd

# Load assets
model = joblib.load('sat_predictor_model.pkl')
cols = joblib.load('model_columns.pkl')

st.set_page_config(page_title="NYC SAT Predictor", page_icon="🍎")
st.title("🍎 NYC High School SAT Predictor")
st.markdown("Predict total SAT scores based on school funding and location.")

# Input UI
st.sidebar.header("School Parameters")
budget = st.sidebar.slider("Budget Per Student ($)", 5000, 25000, 12000)
borough = st.sidebar.selectbox("Borough", ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"])

if st.button("Calculate Predicted Score"):
    # Create input row
    input_df = pd.DataFrame(0, index=[0], columns=cols)
    input_df['budget_per_student'] = budget
    
    borough_col = f'borough_{borough}'
    if borough_col in cols:
        input_df[borough_col] = 1
        
    prediction = model.predict(input_df)[0]
    
    st.metric(label="Estimated Total SAT Score", value=f"{int(prediction)} points")
    st.info("Note: This is a predictive model based on historical school data trends.")
    