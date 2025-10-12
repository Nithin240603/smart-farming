import streamlit as st
import pandas as pd
import numpy as np
import os
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

# ---------------------- PAGE CONFIG ----------------------
st.set_page_config(page_title="🌾 Smart Agriculture System", layout="wide")

# ---------------------- STYLING ----------------------
st.markdown("""
    <style>
    .main { background-color: #f0f8ff; }
    .title { font-size:40px; font-weight:bold; color:#228B22; }
    .subtitle { font-size:24px; color:#2e8b57; font-weight:600; }
    .footer { text-align:center; font-size:14px; margin-top: 30px; }
    </style>
""", unsafe_allow_html=True)

# ---------------------- SESSION INIT ----------------------
if 'users' not in st.session_state: st.session_state.users = {}
if 'logged_in' not in st.session_state: st.session_state.logged_in = False
if 'username' not in st.session_state: st.session_state.username = ""
if 'page' not in st.session_state: st.session_state.page = "login"

# ---------------------- LOADERS ----------------------
@st.cache_data
def load_crop_data():
    return pd.read_csv("crop_data_2000_rows.csv")

@st.cache_resource
def load_or_train_cnn():
    model_path = "crop_disease_cnn1.h5"
    if os.path.exists(model_path):
        return load_model(model_path)
    else:
        datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
        train_data = datagen.flow_from_directory(
            'plant/',
            target_size=(224, 224),
            batch_size=32,
            subset='training',
            class_mode='categorical'
        )
        val_data = datagen.flow_from_directory(
            'plant/',
            target_size=(224, 224),
            batch_size=32,
            subset='validation',
            class_mode='categorical'
        )
        model = Sequential([
            tf.keras.layers.Input(shape=(224, 224, 3)),
            Conv2D(32, (3, 3), activation='relu'),
            MaxPooling2D(2, 2),
            Conv2D(64, (3, 3), activation='relu'),
            MaxPooling2D(2, 2),
            Flatten(),
            Dense(64, activation='relu'),
            Dense(train_data.num_classes, activation='softmax')
        ])
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        model.fit(train_data, epochs=5, validation_data=val_data)
        model.save(model_path)
        return model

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
        if st.button("Login"):
            if username in st.session_state.users and st.session_state.users[username] == password:
                st.session_state.logged_in = True
                st.session_state.username = username
                st.session_state.page = "main"
                st.success(f"Welcome {username}!")
            else:
                st.error("Invalid credentials.")
    with col2:
        if st.button("Register"):
            st.session_state.page = "register"

def register_page():
    st.markdown('<div class="title">📝 Create an Account</div>', unsafe_allow_html=True)
    new_user = st.text_input("👤 New Username")
    new_pass = st.text_input("🔐 New Password", type="password")
    confirm_pass = st.text_input("🔐 Confirm Password", type="password")
    if st.button("Create Account"):
        if new_user == "" or new_pass == "":
            st.warning("Fill all fields.")
        elif new_pass != confirm_pass:
            st.warning("Passwords don't match.")
        elif new_user in st.session_state.users:
            st.warning("User already exists.")
        else:
            st.session_state.users[new_user] = new_pass
            st.success("Account created.")
            st.session_state.page = "login"
    if st.button("Back"):
        st.session_state.page = "login"

def main_page():
    st.markdown(f'<div class="title">🌾 Welcome, {st.session_state.username}</div>', unsafe_allow_html=True)
    st.markdown("---")
    tabs = st.tabs(["📊 Crop Prediction", "🌱 Crop Recommendation", "🌿 Disease Detection"])

    # ------- Crop Production Prediction -------
    with tabs[0]:
        st.subheader("📊 Predict Crop Production")
        df = load_crop_data()
        model, le_state, le_district, le_season, le_crop = train_crop_model(df)
        col1, col2 = st.columns(2)
        with col1:
            state = st.selectbox("State", sorted(df["State_Name"].unique()))
            district = st.selectbox("District", sorted(df["District_Name"].unique()))
            season = st.selectbox("Season", sorted(df["Season"].unique()))
            crop = st.selectbox("Crop", sorted(df["Crop"].unique()))
            year = st.slider("Year", 2000, 2025, 2023)
        with col2:
            temp = st.slider("Temperature (°C)", 10.0, 50.0, 25.0)
            humid = st.slider("Humidity (%)", 10.0, 100.0, 60.0)
            moisture = st.slider("Soil Moisture (%)", 5.0, 80.0, 30.0)
            area = st.number_input("Area (ha)", value=1000.0)

        if st.button("Predict"):
            input_df = pd.DataFrame([[
                le_state.transform([state])[0],
                le_district.transform([district])[0],
                year,
                le_season.transform([season])[0],
                le_crop.transform([crop])[0],
                temp, humid, moisture, area
            ]], columns=['State_Name_enc', 'District_Name_enc', 'Crop_Year', 'Season_enc',
                         'Crop_enc', 'Temperature', 'Humidity', 'Soil_Moisture', 'Area'])
            pred = model.predict(input_df)[0]
            st.success(f"🌾 Estimated Production: {pred:.2f} tonnes")
            st.info(f"💰 Estimated Income (₹20/kg): ₹{pred* 1000 * 20:,.2f}")

    # ------- Crop Recommendation -------
    with tabs[1]:
        st.subheader("🌱 Recommended Crop")
        season = st.selectbox("Select Season", ['Kharif', 'Rabi', 'Whole Year'])
        soil = st.selectbox("Soil Type", ['Sandy', 'Loamy', 'Clayey', 'Black'])
        yield_percent = st.slider("Previous Yield (%)", 0, 100, 70)
        if st.button("Recommend Crop"):
            if season == "Kharif" and soil in ["Loamy", "Clayey"]:
                crop = "Rice"
            elif season == "Rabi" and soil == "Black":
                crop = "Wheat"
            elif yield_percent > 80:
                crop = "Sugarcane"
            else:
                crop = "Maize"
            st.success(f"✅ Recommended Crop: {crop}")

    # ------- Disease Detection -------
    with tabs[2]:
        st.subheader("🌿 Plant Disease Detection")
        uploaded_files = st.file_uploader("Upload Leaf Image(s)", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
        cnn_model = load_or_train_cnn()
        class_names = os.listdir("plant/")
        if uploaded_files:
            for file in uploaded_files:
                st.image(Image.open(file), caption="Leaf Preview", width=250)
                img = Image.open(file).convert("RGB").resize((224, 224))
                arr = tf.keras.preprocessing.image.img_to_array(img)
                arr = np.expand_dims(arr, axis=0) / 255.0
                pred = cnn_model.predict(arr)
                label = class_names[np.argmax(pred)]
                conf = np.max(pred) * 100
                st.success(f"🦠 Detected: {label}")
                st.info(f"Confidence: {conf:.2f}%")

    if st.button("Logout"):
        st.session_state.logged_in = False
        st.session_state.page = "login"
 
# ---------------------- NAVIGATION ----------------------
def run():
    if st.session_state.page == "login":
        login_page()
    elif st.session_state.page == "register":
        register_page()
    elif st.session_state.page == "main":
        if st.session_state.logged_in:
            main_page()
        else:
            st.session_state.page = "login"

# ---------------------- RUN ----------------------
if __name__ == "__main__":
    run()
