import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    confusion_matrix
)

# ================= PAGE CONFIG =================
st.set_page_config("Regression Learning Platform", layout="wide")

# ================= LOAD CSS =================
with open("style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ================= TITLE =================
st.markdown("""
<div class="card">
<h1>📊 Regression Learning Platform</h1>
<p style="color:#94a3b8;">Linear • Multiple • Logistic Regression (Professional UI)</p>
</div>
""", unsafe_allow_html=True)

# ================= DATA SOURCE =================
st.sidebar.header("Dataset Options")
data_source = st.sidebar.radio(
    "Choose Dataset",
    ["Use Iris Dataset", "Upload Your Dataset"]
)

@st.cache_data
def load_iris():
    return sns.load_dataset("iris")

df = None

if data_source == "Use Iris Dataset":
    df = load_iris()
    st.success("Iris dataset loaded")

else:
    uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.success("Dataset uploaded successfully")

if df is None:
    st.info("Please select or upload a dataset")
    st.stop()

# ================= DATA PREVIEW =================
st.markdown("""
<div class="card">
<div class="section-header">Dataset Preview</div>
<div class="section-content">
</div>
</div>
""", unsafe_allow_html=True)

st.dataframe(df.head())
st.write("Shape:", df.shape)

# ================= COLUMN CLASSIFICATION =================
num_cols = df.select_dtypes(include=np.number).columns.tolist()
cat_cols = df.select_dtypes(exclude=np.number).columns.tolist()

st.markdown("""
<div class="card">
<div class="section-header">Column Classification</div>
<div class="section-content">
</div>
</div>
""", unsafe_allow_html=True)

c1, c2 = st.columns(2)

with c1:
    st.subheader("🔢 Numeric Columns")
    st.markdown('<div class="label-container">', unsafe_allow_html=True)
    for col in num_cols:
        st.markdown(f'<span class="col-label">{col}</span>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

with c2:
    st.subheader("🔠 Categorical Columns")
    st.markdown('<div class="label-container">', unsafe_allow_html=True)
    for col in cat_cols:
        st.markdown(f'<span class="col-label">{col}</span>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ================= MODEL SELECTION =================
st.sidebar.header("Model Selection")
model_type = st.sidebar.selectbox(
    "Choose Model",
    ["Linear Regression", "Multiple Linear Regression", "Logistic Regression"]
)

# ================= TARGET & FEATURES =================
st.markdown("""
<div class="card">
<div class="section-header">Target & Feature Selection</div>
<div class="section-content">
</div>
</div>
""", unsafe_allow_html=True)

# -------- VALID TARGET LOGIC --------
if model_type in ["Linear Regression", "Multiple Linear Regression"]:
    valid_targets = num_cols
else:
    valid_targets = cat_cols

target = st.selectbox(
    "Select Target Column ℹ️",
    valid_targets if valid_targets else df.columns,
    help="Target column must match the selected model type"
)

# -------- MODEL SUITABILITY HINT --------
if model_type == "Linear Regression":
    st.caption("ℹ️ Numeric target, ONE feature only")
elif model_type == "Multiple Linear Regression":
    st.caption("ℹ️ Numeric target, multiple features allowed")
else:
    st.caption("ℹ️ Categorical target (classification problem)")

# -------- RED WARNING IF WRONG TARGET --------
if model_type in ["Linear Regression", "Multiple Linear Regression"] and target not in num_cols:
    st.error("❌ Invalid target: Regression requires a numeric column")
    st.stop()

if model_type == "Logistic Regression" and target not in cat_cols:
    st.error("❌ Invalid target: Logistic Regression requires a categorical column")
    st.stop()

available_features = [col for col in df.columns if col != target]


if model_type == "Linear Regression":
    features = st.multiselect(
        "Select ONE Feature",
        available_features,
        max_selections=1
    )
else:
    features = st.multiselect(
        "Select Feature Columns",
        available_features
    )

if not features:
    st.warning("Please select feature columns")
    st.stop()

# ================= PREPROCESSING =================
X = df[features].copy()
y = df[target].copy()

if model_type == "Logistic Regression" and y.dtype == "object":
    y = LabelEncoder().fit_transform(y)

cat_features = X.select_dtypes(exclude=np.number).columns
num_features = X.select_dtypes(include=np.number).columns

X_encoded = pd.get_dummies(X, columns=cat_features, drop_first=True)
feature_columns = X_encoded.columns

# ================= SPLIT =================
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42
)

# ================= SCALING =================
scaler = StandardScaler()
X_train[num_features] = scaler.fit_transform(X_train[num_features])
X_test[num_features] = scaler.transform(X_test[num_features])

# ================= MODEL =================
if model_type in ["Linear Regression", "Multiple Linear Regression"]:
    model = LinearRegression()
else:
    model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# ================= METRICS =================
st.markdown("""
<div class="card">
<div class="section-header">Model Performance</div>
<div class="section-content">
</div>
</div>
""", unsafe_allow_html=True)

if model_type in ["Linear Regression", "Multiple Linear Regression"]:
    c1, c2, c3 = st.columns(3)
    c1.metric("MAE", f"{mean_absolute_error(y_test, y_pred):.2f}")
    c2.metric("RMSE", f"{np.sqrt(mean_squared_error(y_test, y_pred)):.2f}")
    c3.metric("R²", f"{r2_score(y_test, y_pred):.3f}")
else:
    st.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.2f}")

# ================= VISUALIZATION =================
st.markdown("""
<div class="card">
<div class="section-header">Visualization</div>
<div class="section-content">
</div>
</div>
""", unsafe_allow_html=True)

fig, ax = plt.subplots(figsize=(6.5, 4.5))
plt.style.use("seaborn-v0_8-whitegrid")


if model_type == "Linear Regression" and len(features) == 1:
    X_full = X_encoded.copy()
    X_full[num_features] = scaler.transform(X_full[num_features])
    ax.scatter(df[features[0]], y)
    ax.plot(df[features[0]], model.predict(X_full))
    ax.set_xlabel(features[0])
    ax.set_ylabel(target)

elif model_type == "Multiple Linear Regression":
    X_full = X_encoded.copy()
    X_full[num_features] = scaler.transform(X_full[num_features])
    y_full_pred = model.predict(X_full)
    ax.scatter(y, y_full_pred)
    ax.plot([y.min(), y.max()], [y.min(), y.max()], linestyle="--")

else:
    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", ax=ax)

st.pyplot(fig)

# ================= USER PREDICTION =================
st.markdown("""
<div class="card">
<div class="section-header">Make Your Own Prediction</div>
<div class="section-content">
</div>
</div>
""", unsafe_allow_html=True)

user_input = {}
for col in features:
    if df[col].dtype == "object":
        user_input[col] = st.selectbox(f"{col}", df[col].unique())
    else:
        user_input[col] = st.number_input(f"{col}", float(df[col].min()), float(df[col].max()))

user_df = pd.DataFrame([user_input])
user_df = pd.get_dummies(user_df, columns=cat_features, drop_first=True)
user_df = user_df.reindex(columns=feature_columns, fill_value=0)
user_df[num_features] = scaler.transform(user_df[num_features])

prediction = model.predict(user_df)[0]

st.markdown(
    f'<div class="prediction-box">Prediction: {prediction}</div>',
    unsafe_allow_html=True
)
