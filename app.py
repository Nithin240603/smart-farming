import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import load_model
import tensorflow as tf
import os

# ---------------------- PAGE CONFIG ----------------------
st.set_page_config(page_title="🌾 Smart Agriculture System", layout="wide")

# ---------------------- CSS FOR STYLING ----------------------
st.markdown("""
    <style>
    .main {
        background-color: #f5f5f5;
    }
    .title {
        font-size:40px;
        font-weight:bold;
        color:#006400;
    }
    .subtitle {
        font-size:24px;
        color:#2e8b57;
        font-weight:600;
    }
    .footer {
        text-align:center;
        font-size:14px;
        margin-top: 30px;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------------- SESSION STATE ----------------------
if 'users' not in st.session_state:
    st.session_state.users = {}

if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False

if 'username' not in st.session_state:
    st.session_state.username = ""

if 'page' not in st.session_state:
    st.session_state.page = "login"

# ---------------------- DATA LOADERS ----------------------
@st.cache_data
def load_crop_data():
    return pd.read_csv("crop_data_2000_rows.csv")

@st.cache_resource
def load_cnn_model():
    return load_model("crop_disease_cnn.h5", compile=False)

@st.cache_resource
def train_crop_model(df):
    df = df.copy()
    df.dropna(inplace=True)

    le_state = LabelEncoder()
    le_district = LabelEncoder()
    le_season = LabelEncoder()
    le_crop = LabelEncoder()

    df['State_Name_enc'] = le_state.fit_transform(df['State_Name'])
    df['District_Name_enc'] = le_district.fit_transform(df['District_Name'])
    df['Season_enc'] = le_season.fit_transform(df['Season'])
    df['Crop_enc'] = le_crop.fit_transform(df['Crop'])

    features = ['State_Name_enc', 'District_Name_enc', 'Crop_Year', 'Season_enc', 'Crop_enc',
                'Temperature', 'Humidity', 'Soil_Moisture', 'Area']
    target = 'Production'

    X = df[features]
    y = df[target]

    model = RandomForestRegressor()
    model.fit(X, y)

    return model, le_state, le_district, le_season, le_crop

# ---------------------- PAGES ----------------------
def login_page():
    st.markdown('<div class="title">🔐 Login to Smart Agriculture</div>', unsafe_allow_html=True)

    username = st.text_input("👤 Username")
    password = st.text_input("🔒 Password", type="password")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Login ✅"):
            if username in st.session_state.users and st.session_state.users[username] == password:
                st.success(f"Welcome {username}! 🌿")
                st.session_state.logged_in = True
                st.session_state.username = username
                st.session_state.page = "main"
            else:
                st.error("❌ Invalid username or password")

    with col2:
        if st.button("Register 📝"):
            st.session_state.page = "register"

def register_page():
    st.markdown('<div class="title">📝 Create a New Account</div>', unsafe_allow_html=True)

    new_user = st.text_input("👤 Choose a Username")
    new_pass = st.text_input("🔐 Choose a Password", type="password")
    confirm_pass = st.text_input("🔐 Confirm Password", type="password")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Register ✅"):
            if new_user == "" or new_pass == "":
                st.error("🚫 Please fill in all fields")
            elif new_user in st.session_state.users:
                st.warning("⚠️ Username already exists!")
            elif new_pass != confirm_pass:
                st.error("🚫 Passwords do not match")
            else:
                st.session_state.users[new_user] = new_pass
                st.success("🎉 Registered successfully. Please login.")
                st.session_state.page = "login"

    with col2:
        if st.button("Back to Login 🔙"):
            st.session_state.page = "login"

def main_page():
    st.markdown('<div class="title">🌾 Welcome to Smart Agriculture Dashboard</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="subtitle">Logged in as: <strong>{st.session_state.username}</strong></div>', unsafe_allow_html=True)

    st.markdown("""---""")
    st.markdown("""
        <div class="subtitle">🛠️ What You Can Do:</div>
        - 🔍 Predict **Crop Production**  
        - ✅ Get **Crop Recommendations**  
        - 📸 Detect **Plant Diseases** from leaf images
    """, unsafe_allow_html=True)

    tabs = st.tabs(["📊 Crop Production", "🌱 Crop Recommendation", "🦠 Disease Detection"])

    # -------- Tab 1: Crop Prediction --------
    with tabs[0]:
        st.subheader("📊 Soil & Crop Production Prediction")
        df = load_crop_data()
        model, le_state, le_district, le_season, le_crop = train_crop_model(df)

        col1, col2 = st.columns(2)
        with col1:
            state = st.selectbox("🌍 State", sorted(df['State_Name'].unique()))
            district = st.selectbox("🏙️ District", sorted(df['District_Name'].unique()))
            season = st.selectbox("☀️ Season", sorted(df['Season'].unique()))
            crop = st.selectbox("🌿 Crop", sorted(df['Crop'].unique()))
            crop_year = st.number_input("📅 Crop Year", min_value=2000, max_value=2025, value=2023)

        with col2:
            temperature = st.slider("🌡️ Temperature (°C)", 10.0, 45.0, 25.0)
            humidity = st.slider("💧 Humidity (%)", 10.0, 100.0, 60.0)
            soil_moisture = st.slider("🌱 Soil Moisture (%)", 5.0, 80.0, 30.0)
            area = st.number_input("📐 Area (in hectares)", value=5000.0)

        if st.button("Predict Production 🔮"):
            input_data = pd.DataFrame([[ 
                le_state.transform([state])[0],
                le_district.transform([district])[0],
                crop_year,
                le_season.transform([season])[0],
                le_crop.transform([crop])[0],
                temperature,
                humidity,
                soil_moisture,
                area
            ]], columns=[
                'State_Name_enc', 'District_Name_enc', 'Crop_Year', 'Season_enc',
                'Crop_enc', 'Temperature', 'Humidity', 'Soil_Moisture', 'Area'
            ])
            prediction = model.predict(input_data)[0]
            st.success(f"🌾 Estimated Production: **{prediction:.2f} tonnes**")
            st.info(f"💰 Estimated Income (₹20/kg): ₹{prediction * 1000 * 20:,.2f}")

    # -------- Tab 2: Crop Recommendation --------
    with tabs[1]:
        st.subheader("🌱 Recommended Crop Based on Season and Soil")
        season = st.selectbox("🌦️ Select Season", ['Kharif', 'Rabi', 'Whole Year'])
        soil = st.selectbox("🧱 Select Soil Type", ['Sandy', 'Loamy', 'Clayey', 'Black'])
        yield_val = st.slider("📈 Previous Yield (%)", 0, 100, 70)

        if st.button("Get Recommendation 🌾"):
            if season == "Kharif" and soil in ["Loamy", "Clayey"]:
                crop = "Rice"
            elif season == "Rabi" and soil == "Black":
                crop = "Wheat"
            elif yield_val > 80:
                crop = "Sugarcane"
            else:
                crop = "Maize"
            st.success(f"✅ Best Recommended Crop: **{crop}**")

    # -------- Tab 3: Disease Detection --------
    with tabs[2]:
        st.subheader("🦠 Plant Disease Detection")
        st.markdown("📸 Upload leaf images and we’ll detect plant disease using deep learning.")

        cnn_model = load_cnn_model()
        class_names = [
            "Apple Scab", "Apple Black Rot", "Grape Esca",
            "Tomato Bacterial Spot", "Potato Early Blight", "Healthy Leaf"
        ]

        files = st.file_uploader("📁 Upload Leaf Image(s)", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

        if files:
            for file in files:
                st.markdown("---")
                st.image(Image.open(file), caption=f"Preview: {file.name}", width=250)

                img = Image.open(file).convert("RGB").resize((224, 224))
                arr = tf.keras.preprocessing.image.img_to_array(img)
                arr = np.expand_dims(arr, axis=0) / 255.0

                preds = cnn_model.predict(arr)
                label = class_names[np.argmax(preds)]
                conf = np.max(preds) * 100

                st.success(f"✅ Detected: `{label}`")
                st.info(f"📊 Confidence: `{conf:.2f}%`")

    if st.button("Logout 🚪"):
        st.session_state.logged_in = False
        st.session_state.page = "login"
        st.success("Logged out successfully.")

    st.markdown('<div class="footer">Made with ❤️ by <strong>Your Name</strong> | Powered by <em>Streamlit + ML</em></div>', unsafe_allow_html=True)

# ---------------------- APP NAVIGATION ----------------------
def run_app():
    if st.session_state.page == "login":
        login_page()
    elif st.session_state.page == "register":
        register_page()
    elif st.session_state.page == "main":
        if st.session_state.logged_in:
            main_page()
        else:
            st.session_state.page = "login"
            login_page()

# ---------------------- RUN ----------------------
if __name__ == "__main__":
    run_app()
