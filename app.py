import streamlit as st
import joblib
import pandas as pd
import altair as alt

# Set Page Config
st.set_page_config(page_title="NYC SAT Analytics", page_icon="🍎", layout="wide")

# Load assets
@st.cache_resource # This makes the app faster!
def load_assets():
    model = joblib.load('sat_predictor_model.pkl')
    cols = joblib.load('model_columns.pkl')
    df = pd.read_csv('schools.csv')
    # Add funding info to the dataframe for the chart
    funding = pd.read_csv('funding.csv')
    df = pd.merge(df, funding, on='dbn')
    df['total_SAT'] = df['average_math'] + df['average_reading'] + df['average_writing']
    return model, cols, df

model, cols, df = load_assets()

# Sidebar
st.sidebar.header("Settings")
app_mode = st.sidebar.selectbox("Choose Mode", ["Data Explorer", "SAT Predictor"])

if app_mode == "Data Explorer":
    st.title("📊 NYC School Data Explorer")
    st.write("Explore the relationship between funding and SAT scores.")

    # Create a scatter plot
    chart = alt.Chart(df).mark_circle(size=60).encode(
        x=alt.X('budget_per_student', title='Budget ($)'),
        y=alt.Y('total_SAT', title='Total SAT Score'),
        color='borough',
        tooltip=['school_name', 'borough', 'total_SAT', 'budget_per_student']
    ).interactive()

    st.altair_chart(chart, use_container_width=True)
    
    st.dataframe(df[['school_name', 'borough', 'total_SAT', 'budget_per_student']])

else:
    st.title("🔮 SAT Score Predictor")
    
    col1, col2 = st.columns(2)
    with col1:
        budget = st.slider("Budget Per Student ($)", 5000, 25000, 12000)
    with col2:
        borough = st.selectbox("Select Borough", ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"])

    if st.button("Predict Results"):
        input_df = pd.DataFrame(0, index=[0], columns=cols)
        input_df['budget_per_student'] = budget
        if f'borough_{borough}' in cols:
            input_df[f'borough_{borough}'] = 1
            
        prediction = model.predict(input_df)[0]
        st.metric("Predicted Average SAT", f"{int(prediction)} points")
