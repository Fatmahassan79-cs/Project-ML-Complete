"""Penguin ML – simple GUI (Streamlit).

Run NB1_clustering.ipynb and NB2_classification.ipynb first (they create the .joblib files),
then start the app with:   streamlit run app.py
"""
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Penguin ML", page_icon="🐧")
st.title("🐧 Penguin ML Project")
st.write("Enter a penguin's measurements to predict its **species** (classification) "
         "and find its **cluster** (K-Means).")

NUMERIC = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]


@st.cache_resource
def load_models():
    return {
        "clf": joblib.load("classifier.joblib"),
        "scaler_nb2": joblib.load("scaler_nb2.joblib"),
        "le": joblib.load("label_encoder.joblib"),
        "clf_columns": joblib.load("feature_columns.joblib"),
        "kmeans": joblib.load("kmeans_model.joblib"),
        "scaler_nb1": joblib.load("scaler_nb1.joblib"),
        "km_columns": joblib.load("cluster_feature_columns.joblib"),
    }


try:
    m = load_models()
except FileNotFoundError as e:
    st.error(f"Missing file: {e.filename}")
    st.warning("Run both notebooks first (NB1_clustering.ipynb, then NB2_classification.ipynb).")
    st.stop()

# ---------------- Inputs ----------------
st.sidebar.header("Penguin information")
bill_length = st.sidebar.slider("Bill length (mm)", 30.0, 60.0, 44.0)
bill_depth = st.sidebar.slider("Bill depth (mm)", 13.0, 22.0, 17.0)
flipper_length = st.sidebar.slider("Flipper length (mm)", 170.0, 235.0, 200.0)
body_mass = st.sidebar.slider("Body mass (g)", 2700.0, 6300.0, 4200.0)
island = st.sidebar.selectbox("Island", ["Biscoe", "Dream", "Torgersen"])
sex = st.sidebar.selectbox("Sex", ["male", "female"])

row = {
    "bill_length_mm": bill_length, "bill_depth_mm": bill_depth,
    "flipper_length_mm": flipper_length, "body_mass_g": body_mass,
    f"island_{island}": 1, f"sex_{sex}": 1,
}


def build_row(columns):
    """One-row DataFrame with exactly the columns (and order) used in training."""
    return pd.DataFrame([row]).reindex(columns=columns, fill_value=0)


# ---------------- Classification ----------------
st.subheader("Species prediction")
x_clf = m["scaler_nb2"].transform(build_row(m["clf_columns"]))
proba = m["clf"].predict_proba(x_clf)[0]
species = m["le"].inverse_transform([proba.argmax()])[0]
st.success(f"Predicted species: **{species}** (confidence {proba.max():.1%})")
st.write("Prediction probabilities")
st.bar_chart(pd.Series(proba, index=m["le"].classes_))

# ---------------- Clustering ----------------
# K-Means was trained on the 9 columns of NB1 (4 standardized numeric + one-hot island/sex).
st.subheader("Penguin clustering")
x_km = build_row(m["km_columns"]).astype(float)
x_km[NUMERIC] = m["scaler_nb1"].transform(x_km[NUMERIC])
cluster = int(m["kmeans"].predict(x_km)[0])
st.info(f"Penguin cluster: **{cluster}**")
