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
import spacy
import random

# ---------------------- PAGE CONFIG ----------------------
st.set_page_config(page_title="\U0001F33E Smart Agriculture System", layout="wide")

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

# ---------------------- CHATBOT ----------------------
nlp = spacy.load("en_core_web_sm")

def get_agri_response(user_query):
    responses = {
        "fertilizer": [
            "Use NPK-based fertilizers for balanced growth.",
            "Apply urea or ammonium nitrate if nitrogen-deficient.",
            "Compost and manure are excellent organic fertilizers.",
            "Add potassium-rich fertilizers for better fruits."
        ],
        "pesticide": [
            "Use neem oil for natural pest control.",
            "Try insecticidal soap for aphids or whiteflies.",
            "Copper sulfate fungicides help fight fungi.",
            "Use ladybugs to naturally manage aphids."
        ],
        "irrigation": [
            "Drip irrigation conserves water and supports health.",
            "Use sprinklers but avoid overwatering.",
            "Harvest rainwater for sustainable farming.",
            "Soil moisture sensors help automate watering."
        ],
        "soil": [
            "Loamy soil with pH 6–7 suits most crops.",
            "Clay soils retain water but need drainage.",
            "Add compost to sandy soil for better retention.",
            "Use lime to neutralize acidic soil."
        ],
        "yield": [
            "Give plants space for light and air.",
            "Avoid waterlogging to protect health.",
            "High-quality seeds improve yields.",
            "Crop rotation maintains fertility."
        ],
        "general": [
            "Ensure sunlight and water for healthy crops.",
            "Monitor pests and diseases early.",
            "Use crop rotation to prevent pests.",
            "Try cover crops to maintain soil health."
        ]
    }

    doc = nlp(user_query.lower())
    for token in doc:
        if token.lemma_ in responses:
            return random.choice(responses[token.lemma_])

    for key in responses:
        if key in user_query.lower():
            return random.choice(responses[key])

    return "Sorry, I couldn't understand your question. Try asking about fertilizers, irrigation, soil, etc."

# ---------------------- PRODUCT TAB ----------------------
def farming_products_tab():
    st.title("\U0001F6D2 Farming Products")
    st.markdown("Explore essential tools, fertilizers, and more:")

    products = [
        {"name": "Tractor", "desc": "High-performance tractors.", "img": "download.jpeg", "link": "https://www.amazon.in/s?k=tractor+farming"},
        {"name": "Fertilizer Pack", "desc": "Organic & chemical fertilizers.", "img": "download2.jpeg", "link": "https://www.amazon.in/s?k=organic+fertilizer"},
        {"name": "Pesticides", "desc": "Protect from pests.", "img": "download3.jpeg", "link": "https://www.amazon.in/s?k=plant+pesticide"},
        {"name": "Drip Irrigation Kit", "desc": "Water-efficient kits.", "img": "download4.jpeg", "link": "https://www.amazon.in/s?k=drip+irrigation+kit"},
        {"name": "Soil Testing Kit", "desc": "Instant soil analysis.", "img": "download5.jpeg", "link": "https://www.amazon.in/s?k=soil+testing+kit"},
        {"name": "Crop Net", "desc": "Shield crops from birds.", "img": "download6.jpeg", "link": "https://www.amazon.in/s?k=crop+protection+net"}
    ]

    cols = st.columns(3)
    for i, product in enumerate(products):
        with cols[i % 3]:
            st.image(product["img"], width=200)
            st.markdown(f"**{product['name']}**")
            st.caption(product["desc"])
            st.markdown(f"[\U0001F517 Buy Now]({product['link']})")

# ---------------------- MAIN PAGE ----------------------
def main_page():
    st.markdown(f'<div class="title">\U0001F33E Welcome, {st.session_state.username}</div>', unsafe_allow_html=True)
    st.markdown("---")

    tabs = st.tabs(["\U0001F4CA Crop Prediction", "\U0001F331 Crop Recommendation", "\U0001F33F Disease Detection", "\U0001F916 AgriGPT", "\U0001F6D2 Products"])

    with tabs[0]:
        st.subheader("\U0001F4CA Predict Crop Production")
        df = load_crop_data()
        model, le_state, le_district, le_season, le_crop = train_crop_model(df)

        col1, col2 = st.columns(2)
        with col1:
            state = st.selectbox("State", sorted(df["State_Name"].unique()))
            district = st.selectbox("District", sorted(df["District_Name"].unique()))
            season = st.selectbox("Season", sorted(df["Season"].unique()))
            crop = st.selectbox("Crop", sorted(df["Crop"].unique()))
            year = st.number_input("Crop Year", 2000, 2025)
            area = st.number_input("Area (ha)", 1, 10000)
        with col2:
            temp = st.number_input("Temperature (°C)", 10.0, 40.0)
            humid = st.number_input("Humidity (%)", 30, 100)
            moisture = st.number_input("Soil Moisture (%)", 10, 100)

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
            st.success(f"\U0001F33E Estimated Production: {pred:.2f} tonnes")
            st.info(f"\U0001F4B0 Estimated Income (₹20/kg): ₹{pred * 1000 * 20:,.2f}")
            if pred < 30:
                st.warning("⚠️ Your predicted yield is lower than expected. Here are some suggestions to improve:")
                suggestions = [
                    "✅ **Use organic compost to enrich soil quality**.",
                    "✅ **Apply nitrogen-rich fertilizers like urea or ammonium sulfate.**",
                    "✅ **Implement drip irrigation to avoid water stress.**",
                    "✅ **Adopt crop rotation with legumes to enhance soil fertility.**",
                    "✅ **Ensure pest and weed control using recommended pesticides.**"
                ]
                for tip in suggestions:
                    st.markdown(tip)

    with tabs[1]:
        st.subheader("\U0001F331 Recommended Crops")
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

    with tabs[3]:
        st.subheader("\U0001F916 AgriGPT Chatbot")
        domain = st.selectbox("Select Domain", ["General", "Fertilizer", "Pesticide", "Irrigation", "Soil", "Yield"])
        user_query = st.text_input("Ask anything about farming:")
        if user_query:
            query = f"{domain}: {user_query}" if domain != "General" else user_query
            response = get_agri_response(query)
            st.success(response)

    with tabs[4]:
        farming_products_tab()

# ---------------------- LOGIN PAGE ----------------------
def login_page():
    st.markdown('<div class="title">\U0001F69C Smart Agriculture Login</div>', unsafe_allow_html=True)
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    if st.button("Login"):
        if username and password:
            st.session_state.logged_in = True
            st.session_state.username = username
            st.session_state.page = "main"
        else:
            st.error("Please enter both username and password")

# ---------------------- RUN APP ----------------------
if st.session_state.page == "login":
    login_page()
elif st.session_state.page == "main":
    main_page()
