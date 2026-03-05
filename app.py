import streamlit as st
import joblib
import pandas as pd
import altair as alt

# Set Page Config
st.set_page_config(page_title="NYC SAT Analytics", page_icon="🍎", layout="wide")

# Load assets
@st.cache_resource # Pro move: cache data so the app stays fast!
def load_assets():
    model = joblib.load('sat_predictor_model.pkl')
    cols = joblib.load('model_columns.pkl')
    df = pd.read_csv('schools.csv')
    funding = pd.read_csv('funding.csv')
    # Merge for visualization
    df_full = pd.merge(df, funding, on='dbn')
    df_full['total_SAT'] = df_full['average_math'] + df_full['average_reading'] + df_full['average_writing']
    return model, cols, df_full

model, cols, df = load_assets()

# Navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Dashboard", "Predictor"])

if page == "Dashboard":
    st.title("📊 NYC School Data Explorer")
    st.markdown("Exploring the relationship between school funding and SAT performance.")

    # Interactive Chart
    chart = alt.Chart(df).mark_circle(size=80).encode(
        x=alt.X('budget_per_student', title='Budget per Student ($)'),
        y=alt.Y('total_SAT', title='Total SAT Score'),
        color='borough',
        tooltip=['school_name', 'borough', 'total_SAT', 'budget_per_student']
    ).interactive()

    st.altair_chart(chart, use_container_width=True)
    
    # Data Table
    with st.expander("View Raw Data"):
        st.dataframe(df[['school_name', 'borough', 'total_SAT', 'budget_per_student']])

else:
    st.title("🔮 SAT Score Predictor")
    st.write("Adjust the parameters to see how the model estimates SAT scores.")
    
    col1, col2 = st.columns(2)
    with col1:
        budget = st.slider("Budget Per Student ($)", 5000, 25000, 12000)
    with col2:
        borough = st.selectbox("Select Borough", ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"])

    if st.button("Generate Prediction"):
        input_df = pd.DataFrame(0, index=[0], columns=cols)
        input_df['budget_per_student'] = budget
        if f'borough_{borough}' in cols:
            input_df[f'borough_{borough}'] = 1
            
        prediction = model.predict(input_df)[0]
        st.metric("Predicted Average SAT", f"{int(prediction)} points")
        st.info("The model uses a Random Forest Regressor to calculate this estimate.")
