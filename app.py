import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from data_loader import load_and_preprocess_data
from eda import perform_eda
from models import train_and_evaluate_models

st.set_page_config(page_title="Titanic Survival Analysis", page_icon="🚢", layout="wide")

st.title("🚢 Titanic Survival Analysis Dashboard")

# Load data
X_train, X_test, y_train, y_test, df = load_and_preprocess_data()

# Sidebar for navigation
st.sidebar.header("Navigation")
page = st.sidebar.radio("Go to", ["Data Overview", "Exploratory Data Analysis", "Machine Learning Models", "Survival Prediction"])

if page == "Data Overview":
    st.header("Data Overview")
    st.write("This dashboard analyzes the Titanic dataset to predict passenger survival.")
    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.subheader("Dataset Statistics")
    st.write(df.describe())

    st.subheader("Missing Values")
    st.write(df.isnull().sum())

elif page == "Exploratory Data Analysis":
    st.header("Exploratory Data Analysis")
    st.write("Visualizations and insights from the data.")

    # Add Survived back for EDA
    df_eda = pd.concat([X_train, y_train], axis=1)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Age Distribution by Survival")
        fig, ax = plt.subplots()
        sns.histplot(data=df_eda, x='Age', hue='Survived', ax=ax)
        st.pyplot(fig)

        st.subheader("Survival Rate by Passenger Class")
        fig, ax = plt.subplots()
        sns.barplot(data=df_eda, x='Pclass', y='Survived', ax=ax)
        st.pyplot(fig)

    with col2:
        st.subheader("Survival Rate by Sex")
        fig, ax = plt.subplots()
        sns.barplot(data=df_eda, x='Sex', y='Survived', ax=ax)
        st.pyplot(fig)

        st.subheader("Fare Distribution by Survival")
        fig, ax = plt.subplots()
        sns.histplot(data=df_eda, x='Fare', hue='Survived', ax=ax)
        st.pyplot(fig)

    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 8))
    corr = df_eda.corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', ax=ax)
    st.pyplot(fig)

elif page == "Machine Learning Models":
    st.header("Machine Learning Models")
    st.write("Training and evaluating models for survival prediction.")

    if st.button("Train Models"):
        with st.spinner("Training models..."):
            results = train_and_evaluate_models()

        st.success("Models trained successfully!")

        for name, result in results.items():
            st.subheader(f"{name}")
            st.write(f"Accuracy: {result['accuracy']:.4f}")
            st.text("Classification Report:")
            st.text(result['classification_report'])

            st.subheader("Confusion Matrix")
            fig, ax = plt.subplots()
            sns.heatmap(result['confusion_matrix'], annot=True, fmt='d', cmap='Blues', ax=ax)
            st.pyplot(fig)

elif page == "Survival Prediction":
    st.header("Survival Prediction")
    st.write("Predict survival probability for a passenger.")

    # Load trained models
    results = train_and_evaluate_models()

    # Input features
    col1, col2 = st.columns(2)

    with col1:
        pclass = st.selectbox("Passenger Class", [1, 2, 3])
        sex = st.selectbox("Sex", ["Male", "Female"])
        age = st.slider("Age", 0, 100, 25)
        sibsp = st.slider("Number of Siblings/Spouses", 0, 10, 0)

    with col2:
        parch = st.slider("Number of Parents/Children", 0, 10, 0)
        fare = st.slider("Fare", 0.0, 600.0, 32.0)
        embarked = st.selectbox("Embarked", ["C", "Q", "S"])

    # Encode inputs
    sex_encoded = 1 if sex == "Male" else 0
    embarked_encoded = {"C": 0, "Q": 1, "S": 2}[embarked]

    input_data = pd.DataFrame({
        'Pclass': [pclass],
        'Sex': [sex_encoded],
        'Age': [age],
        'SibSp': [sibsp],
        'Parch': [parch],
        'Fare': [fare],
        'Embarked': [embarked_encoded]
    })

    if st.button("Predict Survival"):
        predictions = {}
        for name, result in results.items():
            model = result['model']
            pred = model.predict(input_data)[0]
            prob = model.predict_proba(input_data)[0][1]
            predictions[name] = {"prediction": pred, "probability": prob}

        st.subheader("Predictions")
        for name, pred in predictions.items():
            survival = "Survived" if pred["prediction"] == 1 else "Did not survive"
            st.write(f"{name}: {survival} (Probability: {pred['probability']:.2f})")

if __name__ == "__main__":
    st.write("Run this app with: streamlit run app.py")
