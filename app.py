
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

# Load the trained model
@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

st.title("🚢 Titanic Survival Predictor")
st.write("Explore the predicted survival probability using passenger details.")

try:
    model = load_model()
except FileNotFoundError:
    st.error("model.joblib is missing. Please add it to the project folder.")
    st.stop()
except Exception:
    st.error("Unable to load the model. Please check your model file.")
    st.stop()

# Passenger inputs
st.header("Passenger Information")

pclass = st.selectbox(
    "Passenger Class",
    [1, 2, 3]
)

sex_choice = st.radio(
    "Sex",
    ["Male", "Female"]
)

sex = 0 if sex_choice == "Male" else 1

age = st.slider(
    "Age",
    0, 80, 25
)

fare = st.slider(
    "Fare",
    0.0, 512.33, 32.20, 0.5
)

# Prediction button
if st.button("Predict Survival"):
    try:
        input_data = pd.DataFrame(
            [[pclass, sex, age, fare]],
            columns=["pclass", "sex", "age", "fare"]
        )

        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        survived_index = list(model.classes_).index(1)
        survival_probability = probabilities[survived_index] * 100

        st.subheader("Prediction Result")
        st.metric(
            "Survival Probability",
            f"{survival_probability:.2f}%"
        )

        if prediction == 1:
            st.success("Model prediction: Survived")
        else:
            st.warning("Model prediction: Not Survived")

    except (ValueError, TypeError):
        st.error("Please check the passenger details.")
    except Exception:
        st.error("Unable to generate prediction. Please try again.")

st.caption(
    "This educational Decision Tree model was trained on the Titanic "
    "dataset using passenger class, sex, age and fare. "
    "It is an educational example, not reliable real-world advice."
)
