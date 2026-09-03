import streamlit as st
import numpy as np

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="IrisAI | Flower Classification",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

    /* ---------- MAIN APP ---------- */

    .stApp {
        background: #f6f8fc;
    }

    .main {
        padding-top: 1rem;
    }

    /* ---------- HERO ---------- */

    .hero {
        padding: 38px 40px;
        border-radius: 24px;
        background: linear-gradient(
            135deg,
            #1e3a8a 0%,
            #4f46e5 50%,
            #7c3aed 100%
        );
        color: white;
        box-shadow: 0 12px 35px rgba(67, 56, 202, 0.25);
        margin-bottom: 25px;
    }

    .hero-badge {
        display: inline-block;
        padding: 6px 12px;
        border-radius: 20px;
        background: rgba(255,255,255,0.15);
        font-size: 13px;
        margin-bottom: 12px;
    }

    .hero h1 {
        font-size: 42px;
        margin: 0;
        font-weight: 750;
        letter-spacing: -1px;
    }

    .hero p {
        font-size: 17px;
        margin-top: 10px;
        opacity: 0.9;
        max-width: 750px;
    }


    /* ---------- SECTION HEADINGS ---------- */

    .section-title {
        font-size: 23px;
        font-weight: 700;
        color: #111827;
        margin-top: 10px;
        margin-bottom: 6px;
    }

    .section-subtitle {
        color: #6b7280;
        font-size: 14px;
        margin-bottom: 18px;
    }


    /* ---------- INFO CARD ---------- */

    .info-card {
        background: white;
        border: 1px solid #e5e7eb;
        border-radius: 18px;
        padding: 22px;
        box-shadow: 0 5px 18px rgba(0,0,0,0.04);
        margin-bottom: 18px;
    }


    /* ---------- PREDICTION RESULT ---------- */

    .prediction-card {
        background: white;
        border: 1px solid #e5e7eb;
        border-radius: 20px;
        padding: 28px;
        box-shadow: 0 8px 25px rgba(0,0,0,0.06);
        text-align: center;
        margin-top: 20px;
    }

    .prediction-icon {
        font-size: 52px;
        margin-bottom: 8px;
    }

    .prediction-label {
        color: #6b7280;
        font-size: 14px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .prediction-name {
        font-size: 30px;
        font-weight: 750;
        color: #111827;
        margin-top: 5px;
    }


    /* ---------- FEATURE CARDS ---------- */

    .feature-card {
        background: white;
        border: 1px solid #e5e7eb;
        border-radius: 16px;
        padding: 18px;
        min-height: 120px;
        box-shadow: 0 5px 18px rgba(0,0,0,0.04);
    }

    .feature-icon {
        font-size: 28px;
    }

    .feature-title {
        font-weight: 700;
        margin-top: 8px;
        color: #111827;
    }

    .feature-text {
        font-size: 13px;
        color: #6b7280;
        margin-top: 5px;
    }


    /* ---------- FOOTER ---------- */

    .footer {
        text-align: center;
        padding: 35px 0 15px;
        color: #6b7280;
        font-size: 13px;
    }


    /* ---------- BUTTON ---------- */

    .stButton > button {
        border-radius: 12px;
        font-weight: 650;
        min-height: 45px;
    }


    /* ---------- SIDEBAR ---------- */

    section[data-testid="stSidebar"] {
        background: #ffffff;
    }

</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD DATA
# =========================================================

@st.cache_data
def load_data():

    iris = load_iris()

    X = iris.data
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    return iris, X_train, X_test, y_train, y_test


# =========================================================
# TRAIN MODEL
# =========================================================

@st.cache_resource
def train_model(X_train, y_train):

    model = DecisionTreeClassifier(
        random_state=42,
        max_depth=4
    )

    model.fit(X_train, y_train)

    return model


iris, X_train, X_test, y_train, y_test = load_data()

model = train_model(X_train, y_train)


# =========================================================
# MODEL PERFORMANCE
# =========================================================

predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

accuracy_percent = accuracy * 100


# =========================================================
# HERO
# =========================================================

st.markdown("""
<div class="hero">

    <div class="hero-badge">
        🌸 MACHINE LEARNING • CLASSIFICATION
    </div>

    <h1>IrisAI</h1>

    <p>
        An intelligent flower classification system powered by
        Machine Learning. Enter flower measurements and let the
        model predict the Iris species with confidence.
    </p>

</div>
""", unsafe_allow_html=True)


# =========================================================
# MODEL METRICS
# =========================================================

st.markdown(
    '<div class="section-title">📊 Model Overview</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-subtitle">'
    'Performance and dataset information'
    '</div>',
    unsafe_allow_html=True
)


metric1, metric2, metric3, metric4 = st.columns(4)

with metric1:
    st.metric(
        "🎯 Test Accuracy",
        f"{accuracy_percent:.1f}%"
    )

with metric2:
    st.metric(
        "🌸 Flower Classes",
        "3"
    )

with metric3:
    st.metric(
        "📊 Features",
        "4"
    )

with metric4:
    st.metric(
        "🧪 Test Samples",
        len(X_test)
    )


st.write("")


# =========================================================
# FEATURES
# =========================================================

feature1, feature2, feature3 = st.columns(3)

with feature1:

    st.markdown("""
    <div class="feature-card">

        <div class="feature-icon">🧠</div>

        <div class="feature-title">
            Decision Tree
        </div>

        <div class="feature-text">
            Supervised machine learning classification model.
        </div>

    </div>
    """, unsafe_allow_html=True)


with feature2:

    st.markdown("""
    <div class="feature-card">

        <div class="feature-icon">🌸</div>

        <div class="feature-title">
            Iris Dataset
        </div>

        <div class="feature-text">
            Classifies Setosa, Versicolor and Virginica flowers.
        </div>

    </div>
    """, unsafe_allow_html=True)


with feature3:

    st.markdown("""
    <div class="feature-card">

        <div class="feature-icon">⚡</div>

        <div class="feature-title">
            Instant Prediction
        </div>

        <div class="feature-text">
            Enter measurements and get real-time predictions.
        </div>

    </div>
    """, unsafe_allow_html=True)


st.divider()


# =========================================================
# INPUT SECTION
# =========================================================

st.markdown(
    '<div class="section-title">🔬 Flower Measurements</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-subtitle">'
    'Enter the physical measurements of the flower below.'
    '</div>',
    unsafe_allow_html=True
)


left, right = st.columns(2)


with left:

    st.markdown("""
    <div class="info-card">
        <b>🌿 Sepal Measurements</b>
        <br>
        <span style="color:#6b7280;font-size:13px;">
        Measure the length and width of the sepal.
        </span>
    </div>
    """, unsafe_allow_html=True)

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


with right:

    st.markdown("""
    <div class="info-card">
        <b>🌺 Petal Measurements</b>
        <br>
        <span style="color:#6b7280;font-size:13px;">
        Measure the length and width of the petal.
        </span>
    </div>
    """, unsafe_allow_html=True)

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


# =========================================================
# SAMPLE PRESETS
# =========================================================

st.write("")

st.markdown(
    "**⚡ Quick Test Samples**"
)

sample1, sample2, sample3 = st.columns(3)

with sample1:

    if st.button(
        "🌱 Setosa Sample",
        use_container_width=True
    ):
        st.session_state.sepal_length = 5.1
        st.session_state.sepal_width = 3.5
        st.session_state.petal_length = 1.4
        st.session_state.petal_width = 0.2
        st.rerun()


with sample2:

    if st.button(
        "🌿 Versicolor Sample",
        use_container_width=True
    ):
        st.session_state.sepal_length = 6.0
        st.session_state.sepal_width = 2.9
        st.session_state.petal_length = 4.5
        st.session_state.petal_width = 1.5
        st.rerun()


with sample3:

    if st.button(
        "🌺 Virginica Sample",
        use_container_width=True
    ):
        st.session_state.sepal_length = 6.5
        st.session_state.sepal_width = 3.0
        st.session_state.petal_length = 5.2
        st.session_state.petal_width = 2.0
        st.rerun()


st.write("")


# =========================================================
# PREDICTION
# =========================================================

st.markdown(
    '<div class="section-title">🤖 AI Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-subtitle">'
    'The trained Decision Tree model will classify the flower.'
    '</div>',
    unsafe_allow_html=True
)


predict_col1, predict_col2, predict_col3 = st.columns(
    [1, 2, 1]
)

with predict_col2:

    predict_button = st.button(
        "🔮 Predict Flower Species",
        use_container_width=True,
        type="primary"
    )


# =========================================================
# PREDICTION LOGIC
# =========================================================

if predict_button:

    input_data = np.array([
        [
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]
    ])

    prediction = model.predict(input_data)[0]

    probabilities = model.predict_proba(input_data)[0]

    predicted_species = iris.target_names[prediction]

    confidence = probabilities[prediction] * 100


    # Icons
    species_icons = {
        "setosa": "🌱",
        "versicolor": "🌿",
        "virginica": "🌺"
    }

    icon = species_icons.get(
        predicted_species,
        "🌸"
    )


    # -----------------------------------------------------
    # RESULT CARD
    # -----------------------------------------------------

    st.markdown(f"""
    <div class="prediction-card">

        <div class="prediction-icon">
            {icon}
        </div>

        <div class="prediction-label">
            Predicted Species
        </div>

        <div class="prediction-name">
            Iris {predicted_species.capitalize()}
        </div>

    </div>
    """, unsafe_allow_html=True)


    # -----------------------------------------------------
    # CONFIDENCE
    # -----------------------------------------------------

    st.write("")

    conf1, conf2, conf3 = st.columns(3)

    with conf1:
        st.metric(
            "🎯 Confidence",
            f"{confidence:.1f}%"
        )

    with conf2:
        st.metric(
            "🧠 Algorithm",
            "Decision Tree"
        )

    with conf3:
        st.metric(
            "📌 Prediction",
            predicted_species.capitalize()
        )


    # -----------------------------------------------------
    # PROBABILITY DISTRIBUTION
    # -----------------------------------------------------

    st.write("")

    st.markdown(
        '<div class="section-title">'
        '📈 Prediction Probability'
        '</div>',
        unsafe_allow_html=True
    )

    for i, species in enumerate(iris.target_names):

        probability = probabilities[i]

        st.markdown(
            f"**{species.capitalize()}** — "
            f"{probability * 100:.1f}%"
        )

        st.progress(
            float(probability)
        )


    # -----------------------------------------------------
    # INPUT SUMMARY
    # -----------------------------------------------------

    st.write("")

    st.markdown(
        '<div class="section-title">'
        '📋 Input Summary'
        '</div>',
        unsafe_allow_html=True
    )

    summary1, summary2, summary3, summary4 = st.columns(4)

    with summary1:
        st.metric(
            "Sepal Length",
            f"{sepal_length:.1f} cm"
        )

    with summary2:
        st.metric(
            "Sepal Width",
            f"{sepal_width:.1f} cm"
        )

    with summary3:
        st.metric(
            "Petal Length",
            f"{petal_length:.1f} cm"
        )

    with summary4:
        st.metric(
            "Petal Width",
            f"{petal_width:.1f} cm"
        )


# =========================================================
# MODEL INFORMATION
# =========================================================

st.divider()

with st.expander("🧠 About the Machine Learning Model"):

    st.markdown("""
    ### Decision Tree Classifier

    This application uses a **Decision Tree Classifier**
    to predict the species of an Iris flower.

    **Input Features**

    - 🌿 Sepal Length
    - 🌿 Sepal Width
    - 🌺 Petal Length
    - 🌺 Petal Width

    **Output Classes**

    - 🌱 Iris Setosa
    - 🌿 Iris Versicolor
    - 🌺 Iris Virginica

    **Dataset**

    The model is trained using the classic **Iris dataset**.

    **Evaluation**

    The dataset is divided into training and testing sets,
    and the displayed accuracy represents performance on
    unseen test samples.
    """)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## 🌸 IrisAI")

    st.caption(
        "Machine Learning Flower Classification"
    )

    st.divider()

    st.markdown("### 📌 Model")

    st.info(
        "Decision Tree Classifier"
    )

    st.markdown("### 🎯 Test Accuracy")

    st.success(
        f"{accuracy_percent:.1f}%"
    )

    st.markdown("### 🌸 Classes")

    st.write(
        "🌱 Setosa\n\n"
        "🌿 Versicolor\n\n"
        "🌺 Virginica"
    )

    st.divider()

    st.markdown("### 💡 How to Use")

    st.write(
        "1. Enter flower measurements.\n"
        "2. Click **Predict Flower Species**.\n"
        "3. View prediction confidence.\n"
        "4. Check probability distribution."
    )

    st.divider()

    st.caption(
        "Built with Python • Scikit-learn • Streamlit"
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="footer">

    <b>IrisAI</b> • Intelligent Flower Classification

    <br><br>

    Built with ❤️ using Python, Scikit-learn & Streamlit

</div>
""", unsafe_allow_html=True)
