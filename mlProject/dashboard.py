# ENTERPRISE TELECOM CUSTOMER CHURN DASHBOARD


# IMPORT LIBRARIES

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ML MODELS
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# XGBOOST
from xgboost import XGBClassifier

# METRICS
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)


# PAGE SETTINGS

st.set_page_config(
    page_title="Enterprise Telecom Churn Dashboard",
    layout="wide"
)


# TITLE

st.title("📊 AI-Powered Telecom Customer Churn Dashboard")

st.write("Enterprise Machine Learning Dashboard for Telecom Analytics")


# LOAD DATASET

df = pd.read_csv(
    "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)


# DATA PREPROCESSING

# Remove customerID
df.drop("customerID", axis=1, inplace=True)

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors='coerce'
)

# Fill missing values
df["TotalCharges"] = df[
    "TotalCharges"
].fillna(
    df["TotalCharges"].mean()
)


# ENCODE CATEGORICAL COLUMNS

le = LabelEncoder()

for column in df.columns:

    try:

        df[column] = pd.to_numeric(df[column])

    except:

        df[column] = le.fit_transform(
            df[column].astype(str)
        )


# KPI CARDS

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Customers",
    len(df)
)

col2.metric(
    "Churn Customers",
    df["Churn"].sum()
)

retention_rate = round(
    (1 - df["Churn"].mean()) * 100,
    2
)

col3.metric(
    "Retention Rate",
    f"{retention_rate}%"
)


# FEATURES & TARGET

X = df.drop("Churn", axis=1)

y = df["Churn"]


# TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# LOGISTIC REGRESSION

lr = LogisticRegression(max_iter=500)

lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)

lr_accuracy = accuracy_score(
    y_test,
    lr_pred
)


# DECISION TREE

dt = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)

dt.fit(X_train, y_train)

dt_pred = dt.predict(X_test)

dt_accuracy = accuracy_score(
    y_test,
    dt_pred
)


# RANDOM FOREST

rf = RandomForestClassifier(
    n_estimators=50,
    max_depth=5,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

rf_accuracy = accuracy_score(
    y_test,
    rf_pred
)


# RANDOM FOREST PROBABILITY

rf_prob = rf.predict_proba(X_test)[:, 1]


# ROC SCORE

roc_score = roc_auc_score(
    y_test,
    rf_prob
)


# CONFUSION MATRIX

cm = confusion_matrix(
    y_test,
    rf_pred
)


# XGBOOST MODEL

xgb = XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    use_label_encoder=False,
    eval_metric='logloss'
)

xgb.fit(X_train, y_train)

xgb_pred = xgb.predict(X_test)

xgb_accuracy = accuracy_score(
    y_test,
    xgb_pred
)


# SAVE MODEL

joblib.dump(
    rf,
    "churn_model.pkl"
)


# SIDEBAR MENU

st.sidebar.title("Dashboard Menu")

menu = st.sidebar.radio(
    "Go To",
    [
        "Dataset",
        "Accuracy Table",
        "Charts",
        "Best Model",
        "Predict Customer Churn"
    ]
)


# DATASET SECTION

if menu == "Dataset":

    st.subheader("Dataset Preview")

    st.dataframe(df.head(10))

    st.write(
        "Rows and Columns :",
        df.shape
    )

    st.subheader("Dataset Information")

    st.write(df.describe())


# ACCURACY TABLE

elif menu == "Accuracy Table":

    st.subheader("Model Accuracy Comparison")

    accuracy_df = pd.DataFrame({

        "Algorithm": [
            "Logistic Regression",
            "Decision Tree",
            "Random Forest",
            "XGBoost"
        ],

        "Accuracy": [
            lr_accuracy,
            dt_accuracy,
            rf_accuracy,
            xgb_accuracy
        ]
    })

    st.dataframe(accuracy_df)

    st.subheader("Classification Report")

    st.text(
        classification_report(
            y_test,
            rf_pred
        )
    )


# CHARTS SECTION

elif menu == "Charts":

    st.subheader("Model Accuracy Comparison")

    models = [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "XGBoost"
    ]

    accuracies = [
        lr_accuracy,
        dt_accuracy,
        rf_accuracy,
        xgb_accuracy
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(models, accuracies)

    ax.set_xlabel("Algorithms")

    ax.set_ylabel("Accuracy")

    ax.set_title("Model Accuracy Comparison")

    st.pyplot(fig)


    # CONFUSION MATRIX

    st.subheader("Confusion Matrix")

    fig2, ax2 = plt.subplots(figsize=(5, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        ax=ax2
    )

    ax2.set_xlabel("Predicted")

    ax2.set_ylabel("Actual")

    st.pyplot(fig2)


    # CHURN DISTRIBUTION

    st.subheader("Churn Distribution")

    fig3, ax3 = plt.subplots(figsize=(5, 4))

    sns.countplot(
        x='Churn',
        data=df,
        ax=ax3
    )

    st.pyplot(fig3)


    # FEATURE IMPORTANCE

    st.subheader("Feature Importance")

    importance = rf.feature_importances_

    feature_df = pd.DataFrame({

        "Feature": X.columns,

        "Importance": importance
    })

    feature_df = feature_df.sort_values(
        by="Importance",
        ascending=False
    )

    fig4, ax4 = plt.subplots(figsize=(10, 6))

    sns.barplot(
        x="Importance",
        y="Feature",
        data=feature_df,
        ax=ax4
    )

    st.pyplot(fig4)


# BEST MODEL SECTION

elif menu == "Best Model":

    accuracy_dict = {

        "Logistic Regression": lr_accuracy,

        "Decision Tree": dt_accuracy,

        "Random Forest": rf_accuracy,

        "XGBoost": xgb_accuracy
    }

    best_model = max(
        accuracy_dict,
        key=accuracy_dict.get
    )

    st.subheader("🏆 Best Performing Model")

    st.success(
        f"{best_model} with Accuracy "
        f"{round(accuracy_dict[best_model], 4)}"
    )

    st.write(
        "ROC-AUC Score :",
        round(roc_score, 4)
    )


# REAL-TIME PREDICTION

elif menu == "Predict Customer Churn":

    st.subheader("Customer Churn Prediction")

    tenure = st.slider(
        "Tenure",
        0,
        72,
        12
    )

    monthly_charges = st.number_input(
        "Monthly Charges",
        0.0,
        200.0,
        70.0
    )

    total_charges = st.number_input(
        "Total Charges",
        0.0,
        10000.0,
        1000.0
    )

    if st.button("Predict"):

        sample = X.iloc[0:1].copy()

        sample["tenure"] = tenure

        sample["MonthlyCharges"] = monthly_charges

        sample["TotalCharges"] = total_charges

        prediction = rf.predict(sample)

        probability = rf.predict_proba(sample)[0][1]

        if prediction[0] == 1:

            st.error(
                f"Customer likely to churn "
                f"({round(probability * 100, 2)}%)"
            )

        else:

            st.success(
                f"Customer likely to stay "
                f"({round((1 - probability) * 100, 2)}%)"
            )


# FOOTER

st.write("---")

st.write("Enterprise Telecom Customer Churn Prediction System")