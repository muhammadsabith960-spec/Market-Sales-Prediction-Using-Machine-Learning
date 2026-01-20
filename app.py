import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# ==============================
# Page Configuration
# ==============================
st.set_page_config(
    page_title="Market Sales Prediction",
    layout="centered"
)

# ==============================
# App Title
# ==============================
st.title("📊 Market Sales Prediction App")
st.write("End-to-end Linear Regression app using Streamlit")

# ==============================
# Load Dataset
# ==============================
@st.cache_data
def load_data():
    return pd.read_csv("market_sales_dataset_1000.csv")

data = load_data()

# ==============================
# Dataset Preview
# ==============================
st.subheader("📁 Dataset Preview")
st.dataframe(data.head())

# ==============================
# Target Column Selection
# ==============================
st.subheader("🎯 Target Selection")
target_column = st.selectbox(
    "Select target column",
    data.columns
)

# ==============================
# Train Model
# ==============================
if st.button("🚀 Train Model"):

    # Features & target
    X = data.drop(columns=[target_column])
    y = data[target_column]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Model training
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Prediction
    y_pred = model.predict(X_test)

    # Evaluation
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    st.success("Model trained successfully!")

    # ==============================
    # Metrics Display
    # ==============================
    st.subheader("📈 Model Evaluation Metrics")

    col1, col2, col3 = st.columns(3)
    col1.metric("R² Score", round(r2, 3))
    col2.metric("MSE", round(mse, 3))
    col3.metric("MAE", round(mae, 3))