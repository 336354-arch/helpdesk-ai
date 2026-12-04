from pathlib import Path

import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# --------------------------------------------------
# 1. APP CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🎫",
    layout="centered"
)

st.title("🎫 HelpDesk AI")

st.write(
    """
    Welcome to HelpDesk AI! This beginner-friendly AI application
    uses machine learning to classify customer support requests
    into three categories: Technology, Billing, and Account Access.

    Enter a support request and let the AI predict which department
    should handle it.
    """
)

st.divider()


# --------------------------------------------------
# 2. LOAD AND VALIDATE THE DATASET
# --------------------------------------------------

DATA_PATH = Path(__file__).parent / "tickets.csv"


@st.cache_data
def load_data(csv_contents):
    from io import StringIO
    return pd.read_csv(StringIO(csv_contents))


if not DATA_PATH.exists():
    st.error(
        "The tickets.csv file could not be found. "
        "Please place tickets.csv in the same folder as app.py."
    )
    st.stop()


try:
    csv_contents = DATA_PATH.read_text(encoding="utf-8")
    df = load_data(csv_contents)

except Exception:
    st.error(
        "There was a problem reading tickets.csv. "
        "Please check that the file is a valid CSV."
    )
    st.stop()


# Check required columns
required_columns = ["request", "category"]

if not all(column in df.columns for column in required_columns):
    st.error(
        "Invalid dataset: tickets.csv must contain "
        "both 'request' and 'category' columns."
    )
    st.stop()


# Check missing and blank values
if df[required_columns].isnull().any().any():
    st.error(
        "Invalid dataset: the request and category columns "
        "cannot contain missing values."
    )
    st.stop()


if (
    df["request"].astype(str).str.strip().eq("").any()
    or df["category"].astype(str).str.strip().eq("").any()
):
    st.error(
        "Invalid dataset: requests and categories "
        "cannot contain blank values."
    )
    st.stop()


# Check exact dataset size
expected_counts = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30
}

actual_counts = df["category"].value_counts().to_dict()

if (
    len(df) != 90
    or actual_counts != expected_counts
):
    st.error(
        """
        Invalid dataset: HelpDesk AI requires exactly 90 requests:

        - 30 Technology
        - 30 Billing
        - 30 Account Access

        Please check your existing tickets.csv file.
        """
    )
    st.stop()


# --------------------------------------------------
# 3. TRAIN AND EVALUATE THE MODEL
# --------------------------------------------------

@st.cache_resource
def train_model(csv_contents):

    from io import StringIO

    data = pd.read_csv(StringIO(csv_contents))

    X = data["request"]
    y = data["category"]

    # Split into 80% training and 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42
    )

    # Create machine learning pipeline
    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer()
        ),
        (
            "classifier",
            LogisticRegression(max_iter=1000)
        )
    ])

    # Train using training data only
    model.fit(X_train, y_train)

    # Evaluate using test data
    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    return model, accuracy, len(X_test)


try:
    model, accuracy, test_examples = train_model(csv_contents)

except Exception:
    st.error(
        "The AI model could not be trained. "
        "Please check your dataset and try again."
    )
    st.stop()


# --------------------------------------------------
# 4. DISPLAY DATASET INFORMATION
# --------------------------------------------------

st.header("📊 Dataset Overview")

st.write(
    "The AI model was trained using your existing "
    "fictional customer support dataset."
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Requests", len(df))

with col2:
    st.metric("Training Examples", len(df) - test_examples)

with col3:
    st.metric("Testing Examples", test_examples)


st.subheader("Requests by Category")

category_counts = (
    df["category"]
    .value_counts()
    .reindex(
        ["Technology", "Billing", "Account Access"],
        fill_value=0
    )
)

st.bar_chart(category_counts)

st.subheader("Model Performance")

st.metric(
    "Test Accuracy",
    f"{accuracy:.1%}"
)

st.write(
    f"The model was evaluated using {test_examples} "
    "test examples that were not used during training."
)

st.info(
    """
    Accuracy measures how often the model correctly classified
    fictional test data. It does not measure confidence in an
    individual prediction. A prediction can still be incorrect.
    """
)

st.divider()


# --------------------------------------------------
# 5. REQUEST CLASSIFICATION INTERFACE
# --------------------------------------------------

st.header("🤖 Classify a Support Request")

st.write(
    "Enter a customer support request below to see "
    "which department the AI recommends."
)

user_request = st.text_area(
    "Enter your support request:",
    height=180,
    placeholder=(
        "Example: I cannot log into my account "
        "because I forgot my password."
    )
)

if st.button(
    "Classify Request",
    type="primary",
    use_container_width=True
):

    if not user_request.strip():

        st.warning(
            "Please enter a support request before "
            "clicking Classify Request."
        )

    else:

        # Predict the category
        prediction = model.predict([user_request.strip()])[0]

        st.subheader("Prediction Result")

        if prediction == "Technology":

            st.success(
                f"💻 Predicted Category: {prediction}"
            )

        elif prediction == "Billing":

            st.success(
                f"💳 Predicted Category: {prediction}"
            )

        elif prediction == "Account Access":

            st.success(
                f"🔐 Predicted Category: {prediction}"
            )


st.divider()


# --------------------------------------------------
# 6. EXAMPLE SUPPORT REQUESTS
# --------------------------------------------------

st.header("💡 Example Requests")

st.write(
    "Try entering one of these example requests "
    "into the text box above."
)

st.markdown(
    """
    **Example 1 – Technology**

    My laptop keeps freezing whenever I open the application.

    **Example 2 – Billing**

    I was charged twice for my monthly subscription.

    **Example 3 – Account Access**

    I forgot my password and cannot sign into my account.
    """
)

st.divider()


# --------------------------------------------------
# 7. HOW IT WORKS
# --------------------------------------------------

st.header("⚙️ How It Works")

st.markdown(
    """
    **1. Dataset**

    The application reads 90 fictional customer support
    requests from the existing tickets.csv file.

    **2. Training and Testing**

    The dataset is divided into 80% training data
    and 20% testing data.

    **3. TF-IDF Vectorization**

    TfidfVectorizer converts written support requests
    into numerical features that the machine learning
    model can understand.

    **4. Logistic Regression**

    Logistic Regression learns patterns from the
    training examples and predicts the most likely
    support category.

    **5. Classification**

    When you enter a new request, the trained model
    predicts one of three categories:

    - Technology
    - Billing
    - Account Access
    """
)

st.divider()


# --------------------------------------------------
# 8. CLASSROOM DISCLAIMER
# --------------------------------------------------

st.warning(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. "
    "Unrelated requests may still receive a category."
)

st.caption(
    "HelpDesk AI | Beginner Machine Learning Project"
)