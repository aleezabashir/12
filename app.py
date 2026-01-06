import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, r2_score, confusion_matrix
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    AdaBoostClassifier, AdaBoostRegressor, ExtraTreesClassifier, ExtraTreesRegressor
)
import io

# Optional imports if installed
try:
    from xgboost import XGBClassifier, XGBRegressor
except:
    XGBClassifier = XGBRegressor = None

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
except:
    LGBMClassifier = LGBMRegressor = None

# ================== PAGE CONFIG ==================
st.set_page_config(page_title="🤖 Neon AutoML Platform", layout="wide", page_icon="🤖")

# ================== CSS STYLING ==================
st.markdown("""
<style>
body, .stApp, .block-container {background-color: #0B0B14; color: #FFFFFF; font-family: 'Inter','Poppins',sans-serif;}
h1, h2, h3, h4, h5, h6 {color: #7C5CFF !important;}
section[data-testid="stSidebar"] {background-color: #0F0F1A !important; color: #FFFFFF !important;}
section[data-testid="stSidebar"] * {color: #FFFFFF !important;}
div[data-testid="stFileUploader"] > div {background-color:#0F0F1A !important; border: 1px solid #7C5CFF !important; border-radius: 18px !important; padding: 26px !important; box-shadow: 0 0 20px rgba(124,92,255,0.4);}
div[data-testid="stFileUploader"] span, div[data-testid="stFileUploader"] p {color: #FFFFFF !important; font-weight: 600 !important;}
div[data-testid="stFileUploader"] button {background: linear-gradient(135deg,#7C5CFF,#9A84FF) !important; color: white !important; border-radius: 12px !important; box-shadow: 0 0 15px rgba(124,92,255,0.6) !important; font-weight: 600 !important;}
div.stButton > button, div.stDownloadButton > button {background: linear-gradient(135deg,#7C5CFF,#9A84FF) !important; color: white !important; border-radius: 14px !important; padding: 0.7em 1.4em !important; font-weight: 600 !important; box-shadow: 0 0 25px rgba(124,92,255,0.6) !important;}
div.stButton > button:hover {transform: translateY(-2px) !important; box-shadow: 0 0 40px rgba(124,92,255,0.9) !important;}
.hero-card {background: #0B0B14; color: #7C5CFF !important; padding: 42px; border-radius: 26px; box-shadow: 0 0 40px rgba(124,92,255,0.9); text-align: center;}
.card, .section-card {background-color: #0F0F1A; border: 1px solid #7C5CFF; border-radius: 18px; padding: 22px; box-shadow: 0 0 25px rgba(124,92,255,0.4); margin-bottom: 22px;}
.metric {background: #0F0F1A; color: #7C5CFF; padding: 22px; border-radius: 16px; text-align: center; font-weight: 700; box-shadow: 0 0 30px rgba(124,92,255,0.8);}
.stDataFrame, table {background-color: #0F0F1A; border: 1px solid #7C5CFF; color: #FFFFFF;}
</style>
""", unsafe_allow_html=True)

# ================== HERO ==================
st.markdown("""
<div class="hero-card">
<h1>🤖 Neon AutoML Platform</h1>
<p style="font-size:18px; opacity:0.9;">Automated ML with EDA & Full Model Coverage</p>
</div>
""", unsafe_allow_html=True)

# ================== SIDEBAR ==================
st.sidebar.markdown('<div class="section-card">', unsafe_allow_html=True)
file = st.sidebar.file_uploader("📂 Drag & Drop Dataset (CSV / XLSX)", type=["csv","xlsx"])
st.sidebar.subheader("🧠 Problem Configuration")
problem_mode = st.sidebar.radio("Mode", ["Auto Detect", "Classification", "Regression"])
st.sidebar.subheader("🔧 Model Configuration")
test_size = st.sidebar.slider("Test Size (%)", 10, 40, 20)
n_neighbors = st.sidebar.slider("KNN Neighbors", 1, 20, 5)
max_depth = st.sidebar.slider("Tree Depth", 2, 20, 5)
n_estimators = st.sidebar.slider("Estimators", 50, 500, 100, step=50)
st.sidebar.subheader("📊 Evaluation Options")
show_feature_importance = st.sidebar.checkbox("Feature Importance", True)
show_confusion = st.sidebar.checkbox("Confusion Matrix", True)
st.sidebar.markdown('</div>', unsafe_allow_html=True)

# ================== FUNCTIONS ==================
def detect_task(y):
    return "classification" if y.dtype=="object" or y.nunique()<=20 else "regression"

def preprocess(df, target):
    X = df.drop(columns=[target])
    y = df[target]
    num_cols = X.select_dtypes(include=["int64","float64"]).columns
    cat_cols = X.select_dtypes(include=["object","category"]).columns
    if len(num_cols):
        X[num_cols] = StandardScaler().fit_transform(SimpleImputer(strategy="mean").fit_transform(X[num_cols]))
    if len(cat_cols):
        enc = OneHotEncoder(drop="first", sparse=False)
        X_cat = enc.fit_transform(SimpleImputer(strategy="most_frequent").fit_transform(X[cat_cols]))
        X = pd.concat([X.drop(columns=cat_cols),
                       pd.DataFrame(X_cat, columns=enc.get_feature_names_out(cat_cols))], axis=1)
    return X, y

# ================== MAIN ==================
if file:
    df = pd.read_csv(file) if file.name.endswith(".csv") else pd.read_excel(file)
    target = st.selectbox("🎯 Select Target Column", df.columns)

    X, y = preprocess(df, target)
    task = detect_task(y) if problem_mode=="Auto Detect" else problem_mode.lower()
    st.info(f"Detected Task: {task.upper()}")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size/100, random_state=42)

    tab1, tab2, tab3, tab4 = st.tabs(["📊 EDA","🧠 AutoML","💾 Downloads","📥 Predict New Data"])

    # ================== EDA ==================
    with tab1:
        st.markdown("<div class='card'>Dataset Preview</div>", unsafe_allow_html=True)
        st.dataframe(df.head())
        st.markdown("<div class='card'>Data Info</div>", unsafe_allow_html=True)
        buffer = io.StringIO()
        df.info(buf=buffer)
        st.text(buffer.getvalue())
        st.markdown("<div class='card'>Statistical Summary</div>", unsafe_allow_html=True)
        st.dataframe(df.describe().T)
        num_cols = df.select_dtypes(include=["int64","float64"]).columns
        if len(num_cols)>1:
            st.markdown("<div class='card'>Correlation Heatmap</div>", unsafe_allow_html=True)
            corr = df[num_cols].corr()
            fig = px.imshow(corr, text_auto=True, color_continuous_scale="Purples")
            st.plotly_chart(fig)

    # ================== AUTO ML ==================
    with tab2:
        if st.button("🚀 Run AutoML"):
            results = []

            # Define all models
            if task=="classification":
                models = {
                    "Logistic Regression": LogisticRegression(max_iter=500),
                    "Random Forest": RandomForestClassifier(n_estimators=n_estimators),
                    "Gradient Boosting": GradientBoostingClassifier(n_estimators=n_estimators),
                    "Decision Tree": DecisionTreeClassifier(max_depth=max_depth),
                    "KNN Classifier": KNeighborsClassifier(n_neighbors=n_neighbors),
                    "Extra Trees": ExtraTreesClassifier(n_estimators=n_estimators),
                    "AdaBoost": AdaBoostClassifier(n_estimators=n_estimators)
                }
                if XGBClassifier: models["XGBoost"] = XGBClassifier()
                if LGBMClassifier: models["LightGBM"] = LGBMClassifier()
            else:
                models = {
                    "Linear Regression": LinearRegression(),
                    "Random Forest": RandomForestRegressor(n_estimators=n_estimators),
                    "Gradient Boosting": GradientBoostingRegressor(n_estimators=n_estimators),
                    "Decision Tree": DecisionTreeRegressor(max_depth=max_depth),
                    "KNN Regressor": KNeighborsRegressor(n_neighbors=n_neighbors),
                    "Ridge Regression": Ridge(),
                    "Extra Trees": ExtraTreesRegressor(n_estimators=n_estimators),
                    "AdaBoost": AdaBoostRegressor(n_estimators=n_estimators)
                }
                if XGBRegressor: models["XGBoost"] = XGBRegressor()
                if LGBMRegressor: models["LightGBM"] = LGBMRegressor()

            best_score, best_model, best_name = -1e9, None, None
            for name, model in models.items():
                model.fit(X_train, y_train)
                preds = model.predict(X_test)
                score = f1_score(y_test, preds, average="weighted") if task=="classification" else r2_score(y_test, preds)
                results.append((name, round(score,4)))
                if score > best_score:
                    best_score, best_model, best_name = score, model, name

            st.success(f"Best Model: {best_name} ({round(best_score,4)})")
            cols = st.columns(len(results))
            for i,(n,s) in enumerate(results):
                cols[i].markdown(f"<div class='metric'>{n}<br>{s}</div>", unsafe_allow_html=True)

            if show_feature_importance and hasattr(best_model, "feature_importances_"):
                fi = pd.DataFrame({"Feature": X.columns, "Importance": best_model.feature_importances_}).sort_values(by="Importance", ascending=False)
                st.bar_chart(fi.set_index("Feature"))

            if task=="classification" and show_confusion:
                cm = confusion_matrix(y_test, preds)
                st.write("Confusion Matrix")
                fig = px.imshow(cm, text_auto=True, color_continuous_scale="Purples")
                st.plotly_chart(fig)

            # Save best prediction for download
            st.session_state['best_model'] = best_model
            st.session_state['X_test'] = X_test
            st.session_state['y_test'] = y_test

    # ================== DOWNLOADS ==================
    with tab3:
        if 'best_model' in st.session_state:
            best_model = st.session_state['best_model']
            X_test = st.session_state['X_test']
            y_test = st.session_state['y_test']
            preds = best_model.predict(X_test)
            out = pd.DataFrame(X_test, columns=X.columns) if isinstance(X_test, np.ndarray) else X_test.copy()
            out["Prediction"] = preds
            st.dataframe(out.head())
            st.download_button("📥 Download Best Predictions CSV", out.to_csv(index=False), "best_predictions.csv")

    # ================== PREDICT NEW DATA ==================
    with tab4:
        if 'best_model' in st.session_state:
            best_model = st.session_state['best_model']
            new_file = st.file_uploader("Upload CSV for Predictions", type=["csv"], key="newfile")
            if new_file is not None:
                new_df = pd.read_csv(new_file)
                for col in new_df.select_dtypes(include=["int64","float64"]).columns:
                    new_df[col].fillna(new_df[col].mean(), inplace=True)
                for col in new_df.select_dtypes(include=["object","category"]).columns:
                    new_df[col].fillna(new_df[col].mode()[0], inplace=True)
                missing_cols = set(X.columns) - set(new_df.columns)
                for col in missing_cols:
                    new_df[col] = 0
                new_df = new_df[X.columns]
                preds = best_model.predict(new_df)
                new_df["Prediction"] = preds
                st.dataframe(new_df.head())
                st.download_button("📥 Download Predictions CSV", new_df.to_csv(index=False), "predictions_new.csv")






