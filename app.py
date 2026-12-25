
import streamlit as st
import pandas as pd
import joblib

# Page Configuration
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="wide"
)

# Load Model Safely
@st.cache_resource
def load_model():
    data = joblib.load("model.joblib")

    if not isinstance(data, dict):
        raise ValueError("Invalid model file format.")

    if "model" not in data or "features" not in data:
        raise ValueError("Required model information is missing.")

    return data["model"], data["features"]


try:
    model, features = load_model()
except FileNotFoundError:
    st.error("Model file not found! Please add model.joblib to the project.")
    st.stop()
except Exception:
    st.error("Unable to load the model. Please check model.joblib.")
    st.stop()


# Custom Styling
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0f172a, #1e1b4b);
    color: white;
}
h1, h2, h3, p, label {
    color: white !important;
}
div.stButton > button {
    background: #8b5cf6;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 25px;
}
</style>
""", unsafe_allow_html=True)


# Header
st.title("🚢 Titanic Survival Predictor")
st.write("Machine Learning Based Passenger Survival Prediction")
st.divider()


# Input Section
st.subheader("Enter Passenger Details")

col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox("Passenger Class", [1, 2, 3])
    sex = st.selectbox("Gender", ["female", "male"])
    age = st.slider("Age", 0, 100, 25)
    fare = st.number_input(
        "Ticket Fare",
        min_value=0.0,
        max_value=600.0,
        value=32.0
    )

with col2:
    sibsp = st.number_input(
        "Siblings / Spouses",
        min_value=0,
        max_value=8,
        value=0
    )
    parch = st.number_input(
        "Parents / Children",
        min_value=0,
        max_value=6,
        value=0
    )
    embarked = st.selectbox("Embarked Port", ["C", "Q", "S"])


st.divider()


# Prediction
if st.button("Predict Survival", use_container_width=True):

    try:
        input_data = {
            "Pclass": pclass,
            "Age": age,
            "SibSp": sibsp,
            "Parch": parch,
            "Fare": fare,
            "Sex_male": 1 if sex == "male" else 0,
            "Embarked_Q": 1 if embarked == "Q" else 0,
            "Embarked_S": 1 if embarked == "S" else 0
        }

        input_df = pd.DataFrame([input_data])

        if not all(feature in input_df.columns for feature in features):
            raise ValueError("Required input features are missing.")

        input_df = input_df[features]

        if input_df.isnull().any().any():
            raise ValueError("Please check the passenger details.")

        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.success("Passenger is predicted to have survived.")
        else:
            st.error("Passenger is predicted not to have survived.")

        st.metric(
            "Predicted Class Probability",
            f"{probability[prediction] * 100:.2f}%"
        )

        st.caption(
            "This is a machine learning prediction based on historical "
            "Titanic data, not a guarantee of an actual outcome."
        )

    except Exception:
        st.error(
            "Sorry, prediction could not be completed. "
            "Please check your inputs and try again."
        )


st.divider()
st.caption("Developed as a Data Science Internship Project")
