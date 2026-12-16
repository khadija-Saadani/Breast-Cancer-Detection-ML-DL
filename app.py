import numpy as np
import pandas as pd
import joblib
import streamlit as st
import matplotlib.pyplot as plt
from tensorflow import keras
from sklearn.metrics import (roc_curve, roc_auc_score, precision_recall_curve,
                             average_precision_score, accuracy_score, precision_score,
                             recall_score, f1_score, ConfusionMatrixDisplay)

st.set_page_config(page_title="Breast Cancer Detection", layout="wide")


@st.cache_resource
def load_all():
    from xgboost import XGBClassifier
    xgb = XGBClassifier()
    xgb.load_model("models/xgb.json")

    sk_models = {
        "LogReg": joblib.load("models/logreg.joblib"),
        "SVM_RBF": joblib.load("models/svm.joblib"),
        "KNN": joblib.load("models/knn.joblib"),
        "DT": joblib.load("models/dt.joblib"),
        "RF": joblib.load("models/rf.joblib"),
        "XGB": xgb,
    }
    scaler = joblib.load("models/scaler_dnn.joblib")
    dnn_models = {
        "DNN_MLP": keras.models.load_model("models/mlp.keras"),
        "DNN_Reg": keras.models.load_model("models/dnn_reg.keras"),
    }
    extras = joblib.load("models/extras.joblib")
    return sk_models, scaler, dnn_models, extras


sk_models, scaler, dnn_models, extras = load_all()
feature_names = extras["feature_names"]
feature_means = extras["feature_means"]
test_proba = extras["test_proba"]
y_test = extras["y_test"]
all_names = list(sk_models.keys()) + list(dnn_models.keys())


def predict_proba(name, X_df):
    if name in sk_models:
        return sk_models[name].predict_proba(X_df)[:, 1]
    return dnn_models[name].predict(scaler.transform(X_df), verbose=0).ravel()


st.title("Breast Cancer Detection — ML & DL")
st.caption("Educational demo based on the Breast Cancer Wisconsin dataset. Not a medical diagnosis.")

tab1, tab2, tab3 = st.tabs(["Predictor", "Model comparison", "Explainability"])

with tab1:
    st.subheader("Enter the tumor measurements")
    key_features = ["mean radius", "mean texture", "mean perimeter", "mean area",
                    "mean smoothness", "mean concavity", "mean concave points", "worst radius"]
    values = dict(zip(feature_names, feature_means))

    cols = st.columns(4)
    for i, f in enumerate(key_features):
        default = float(values[f])
        values[f] = cols[i % 4].number_input(f, value=default, format="%.4f")
    st.info("The other 22 features are set to the dataset average.")

    c1, c2 = st.columns(2)
    model_name = c1.selectbox("Model", all_names, index=all_names.index("DNN_Reg"))
    threshold = c2.slider("Decision threshold t*", 0.0, 1.0, 0.5, 0.01)

    X_input = pd.DataFrame([values], columns=feature_names)
    proba = float(predict_proba(model_name, X_input)[0])

    st.metric("Probability of malignant", f"{proba:.1%}")
    st.progress(min(max(proba, 0.0), 1.0))
    if proba >= threshold:
        st.error("Prediction: MALIGNANT")
    else:
        st.success("Prediction: BENIGN")
    st.caption("A lower threshold catches more malignant cases (higher recall) but gives more false alarms.")

with tab2:
    st.subheader("Test set leaderboard (threshold 0.5)")
    rows = []
    for n, p in test_proba.items():
        y_hat = (p >= 0.5).astype(int)
        rows.append({"model": n,
                     "Accuracy": accuracy_score(y_test, y_hat),
                     "Precision": precision_score(y_test, y_hat, zero_division=0),
                     "Recall": recall_score(y_test, y_hat, zero_division=0),
                     "F1": f1_score(y_test, y_hat, zero_division=0),
                     "ROC_AUC": roc_auc_score(y_test, p),
                     "AP": average_precision_score(y_test, p)})
    leaderboard = pd.DataFrame(rows).sort_values("ROC_AUC", ascending=False).round(4)
    st.dataframe(leaderboard, use_container_width=True, hide_index=True)

    col_a, col_b = st.columns(2)
    fig, ax = plt.subplots(figsize=(6, 5))
    for n, p in test_proba.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        ax.plot(fpr, tpr, lw=2, label=f"{n} ({roc_auc_score(y_test, p):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC curves")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True)
    col_a.pyplot(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    for n, p in test_proba.items():
        prec, rec, _ = precision_recall_curve(y_test, p)
        ax.plot(rec, prec, lw=2, label=f"{n} ({average_precision_score(y_test, p):.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curves")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(True)
    col_b.pyplot(fig)

    st.subheader("Confusion matrix")
    cm_name = st.selectbox("Choose a model", list(test_proba.keys()), key="cm")
    cm_thr = st.slider("Threshold", 0.0, 1.0, 0.5, 0.01, key="cm_thr")
    y_hat = (test_proba[cm_name] >= cm_thr).astype(int)
    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, y_hat,
                                            display_labels=["Benign", "Malignant"], ax=ax)
    st.pyplot(fig)

with tab3:
    st.subheader("Top 5 features: Random Forest vs Logistic Regression")
    rf = sk_models["RF"]
    imp = pd.Series(rf.feature_importances_, index=feature_names).nlargest(5)
    coefs = pd.Series(sk_models["LogReg"].named_steps["clf"].coef_[0], index=feature_names)
    top_coefs = coefs.reindex(coefs.abs().nlargest(5).index)

    col_a, col_b = st.columns(2)
    fig, ax = plt.subplots(figsize=(6, 4))
    imp[::-1].plot.barh(ax=ax, color="darkorange")
    ax.set_title("Random Forest importance")
    col_a.pyplot(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    top_coefs[::-1].plot.barh(ax=ax, color="steelblue")
    ax.set_title("Logistic Regression coefficients")
    col_b.pyplot(fig)

    common = set(imp.index) & set(top_coefs.index)
    st.write(f"Features in both top 5: {', '.join(common) if common else 'none'}")