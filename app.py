import streamlit as st
import joblib
import pandas as pd
import altair as alt
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(page_title="NYC SAT Pro", page_icon="🍎", layout="wide")

@st.cache_resource
def load_assets():
    model = joblib.load('sat_predictor_model.pkl')
    cols = joblib.load('model_columns.pkl')
    df = pd.read_csv('schools.csv')
    funding = pd.read_csv('funding.csv')
    df_full = pd.merge(df, funding, on='dbn')
    df_full['total_SAT'] = df_full['average_math'] + df_full['average_reading'] + df_full['average_writing']
    return model, cols, df_full

model, cols, df = load_assets()

# Sidebar Navigation
page = st.sidebar.radio("Navigate Project", ["Data Explorer", "SAT Predictor", "Model Evaluation"])

if page == "Data Explorer":
    st.title("📊 Data Insights")
    chart = alt.Chart(df).mark_circle(size=80).encode(
        x='budget_per_student', y='total_SAT', color='borough',
        tooltip=['school_name', 'total_SAT']
    ).interactive()
    st.altair_chart(chart, use_container_width=True)

elif page == "SAT Predictor":
    st.title("🔮 Prediction Engine")
    b = st.slider("Budget ($)", 5000, 25000, 12000)
    bor = st.selectbox("Borough", ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"])
    
    if st.button("Predict"):
        input_df = pd.DataFrame(0, index=[0], columns=cols)
        input_df['budget_per_student'] = b
        if f'borough_{bor}' in cols: input_df[f'borough_{bor}'] = 1
        st.metric("Estimated Score", f"{int(model.predict(input_df)[0])}")

else:
    st.title("🧪 Model Performance Metrics")
    
    # Generate predictions for the whole dataset to check accuracy
    X_eval = pd.get_dummies(df[['borough', 'budget_per_student']], columns=['borough'], drop_first=True)
    # Ensure columns match training
    for col in cols:
        if col not in X_eval.columns: X_eval[col] = 0
    X_eval = X_eval[cols] 
    
    y_true = df['total_SAT']
    y_pred = model.predict(X_eval)
    
    # Calculate Metrics
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    c1, c2 = st.columns(2)
    c1.metric("Mean Absolute Error", f"{mae:.1f} pts")
    c2.metric("Model Confidence (R²)", f"{r2:.2%}")

    # Residual Plot
    eval_df = pd.DataFrame({'Actual': y_true, 'Predicted': y_pred})
    eval_df['Error'] = eval_df['Actual'] - eval_df['Predicted']
    
    res_chart = alt.Chart(eval_df).mark_circle(color='red').encode(
        x='Predicted', y='Error'
    ).properties(title="Residual Plot (Target: Horizontal Line at 0)")
    
    st.altair_chart(res_chart, use_container_width=True)
    st.write("A good model has errors scattered randomly around 0.")
