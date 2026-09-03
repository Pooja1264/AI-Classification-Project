import streamlit as st
import numpy as np
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(
    page_title="AI Flower Classifier",
    page_icon="🌸",
    layout="centered"
)

# Load dataset
iris = load_iris()

# Train model
model = DecisionTreeClassifier(random_state=42)
model.fit(iris.data, iris.target)

# Accuracy
accuracy = model.score(iris.data, iris.target)

# UI
st.title("🌸 AI Flower Classifier")
st.subheader("Iris Flower Classification using Machine Learning")

st.write(
    "Enter the flower measurements below and the AI model "
    "will predict the Iris species."
)

st.divider()

col1, col2 = st.columns(2)

with col1:
    sepal_length = st.number_input(
        "Sepal Length (cm)",
        min_value=0.0,
        max_value=10.0,
        value=5.1,
        step=0.1
    )

    sepal_width = st.number_input(
        "Sepal Width (cm)",
        min_value=0.0,
        max_value=10.0,
        value=3.5,
        step=0.1
    )

with col2:
    petal_length = st.number_input(
        "Petal Length (cm)",
        min_value=0.0,
        max_value=10.0,
        value=1.4,
        step=0.1
    )

    petal_width = st.number_input(
        "Petal Width (cm)",
        min_value=0.0,
        max_value=10.0,
        value=0.2,
        step=0.1
    )

if st.button("🔍 Predict Flower", use_container_width=True):

    input_data = np.array([[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]])

    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    flower_name = iris.target_names[prediction]

    st.success(f"🌺 Predicted Flower: **{flower_name.title()}**")

    st.write(
        f"Prediction Confidence: **{probabilities[prediction] * 100:.2f}%**"
    )

    st.divider()

    st.subheader("📊 Model Information")

    st.write(f"**Algorithm:** Decision Tree Classifier")
    st.write(f"**Dataset:** Iris Dataset")
    st.write(f"**Training Accuracy:** {accuracy * 100:.2f}%")
