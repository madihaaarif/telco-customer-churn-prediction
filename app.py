import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

st.set_page_config(page_title="Telco Churn Predictor", layout="wide")
st.title("Telco Customer Churn Prediction")
st.write("Compare **KNN**, **Logistic Regression**, and **Decision Tree** on Telco Customer Churn.")


@st.cache_data
def load_data():
    df = pd.read_csv("Telco-Customer-Churn.csv")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"]).copy()
    df["target"] = (df["Churn"] == "Yes").astype(int)
    return df


@st.cache_resource
def train_models(df):
    X = df.drop(columns=["customerID", "Churn", "target"])
    y = df["target"]

    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])

    specs = {
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    }

    trained = {}
    metrics_rows = []
    for name, estimator in specs.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", estimator)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        trained[name] = pipe
        metrics_rows.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, preds), 4),
            "Precision": round(precision_score(y_test, preds), 4),
            "Recall": round(recall_score(y_test, preds), 4),
            "F1 Score": round(f1_score(y_test, preds), 4),
        })

    return trained, pd.DataFrame(metrics_rows), X


df = load_data()
trained_models, metrics_df, X_features = train_models(df)

st.subheader("1. Model Comparison (Test Set)")
st.dataframe(metrics_df, use_container_width=True)

st.subheader("2. Predict Churn for a Customer")
selected_model = st.selectbox("Choose Algorithm", list(trained_models.keys()))

col1, col2, col3 = st.columns(3)
with col1:
    tenure = st.slider("Tenure (months)", 1, 72, 12)
    monthly_charges = st.number_input("Monthly Charges ($)", min_value=10.0, max_value=150.0, value=70.0)
    total_charges = st.number_input("Total Charges ($)", min_value=10.0, max_value=10000.0, value=840.0)
    senior = st.selectbox("Senior Citizen", [0, 1])

with col2:
    contract = st.selectbox("Contract", sorted(df["Contract"].unique()))
    internet = st.selectbox("Internet Service", sorted(df["InternetService"].unique()))
    payment = st.selectbox("Payment Method", sorted(df["PaymentMethod"].unique()))
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

with col3:
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    phone = st.selectbox("Phone Service", ["Yes", "No"])
    tech_support = st.selectbox("Tech Support", sorted(df["TechSupport"].unique()))

# Build single-row input using dataset defaults for remaining columns
input_row = X_features.iloc[[0]].copy()
input_row["tenure"] = tenure
input_row["MonthlyCharges"] = monthly_charges
input_row["TotalCharges"] = total_charges
input_row["SeniorCitizen"] = senior
input_row["Contract"] = contract
input_row["InternetService"] = internet
input_row["PaymentMethod"] = payment
input_row["PaperlessBilling"] = paperless
input_row["Partner"] = partner
input_row["Dependents"] = dependents
input_row["PhoneService"] = phone
input_row["TechSupport"] = tech_support

if st.button("Predict Churn"):
    model = trained_models[selected_model]
    pred = model.predict(input_row)[0]
    label = "Yes (High Churn Risk)" if pred == 1 else "No (Likely to Stay)"
    st.success(f"**Prediction ({selected_model}):** {label}")
    if hasattr(model.named_steps["clf"], "predict_proba"):
        prob = model.predict_proba(input_row)[0][1]
        st.info(f"Estimated Churn Probability: **{prob:.1%}**")