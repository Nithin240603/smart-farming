import streamlit as st
import random
import spacy

# Load spaCy NLP model
nlp = spacy.load('en_core_web_sm')

# Streamlit Page Configuration
st.set_page_config(page_title="AgriGPT", layout="centered")
st.markdown("<h1 style='text-align:center;'>🌾 AgriGPT - Smart Farming Assistant</h1>", unsafe_allow_html=True)
st.markdown("<hr>", unsafe_allow_html=True)

# Field Selection Dropdown
field_options = ["Crop_Type", "Fertilizer_Used", "Yield", "Irrigation_Type", "Soil_Type", "Season", "Water_Usage"]
selected_field = st.selectbox("Select a Field to Query", field_options)

# User input
user_input = st.text_input(f"Ask anything related to {selected_field} or any other farming-related query:")

# Predefined answers for each field with crop-specific data
responses = {
    "Crop_Type": {
        "Cotton": "Cotton is a high-water-use crop with a long growing season.",
        "Carrot": "Carrot grows well in loose, well-drained soils.",
        "Sugarcane": "Sugarcane requires plenty of water and heat to thrive.",
        "Tomato": "Tomato is sensitive to frost, often grown in greenhouses.",
        "Soybean": "Soybean fixes nitrogen in the soil, making it beneficial for crop rotation.",
        "Rice": "Rice requires ample water and is often grown in flooded fields.",
        "Maize": "Maize is commonly grown in warmer climates and needs plenty of sun.",
        "Barley": "Barley is tolerant to a wide range of soils and is commonly used in brewing.",
        "Wheat": "Wheat needs a moderate climate and well-drained soil for optimal growth.",
        "Potato": "Potato prefers cooler climates and well-drained, loose soil."
    },
    "Fertilizer_Used": {
        "Cotton": "Cotton uses about 8.14 tons of fertilizer.",
        "Carrot": "Carrot uses about 4.77 tons of fertilizer.",
        "Sugarcane": "Sugarcane uses about 2.91 tons of fertilizer.",
        "Tomato": "Tomato uses about 3.32 tons of fertilizer.",
        "Soybean": "Soybean uses about 1.83 tons of fertilizer.",
        "Rice": "Rice uses about 8.02 tons of fertilizer.",
        "Maize": "Maize uses about 0.57 tons of fertilizer.",
        "Barley": "Barley uses about 2.19 tons of fertilizer.",
        "Wheat": "Wheat uses about 6.95 tons of fertilizer.",
        "Potato": "Potato uses about 9.95 tons of fertilizer."
    },
    "Yield": {
        "Cotton": "The yield of Cotton is 14.44 tons.",
        "Carrot": "The yield of Carrot is 42.91 tons.",
        "Sugarcane": "The yield of Sugarcane is 33.44 tons.",
        "Tomato": "The yield of Tomato is 34.08 tons.",
        "Soybean": "The yield of Soybean is 44.93 tons.",
        "Rice": "The yield of Rice is 32.85 tons.",
        "Maize": "The yield of Maize is 39.96 tons.",
        "Barley": "The yield of Barley is 16.03 tons.",
        "Wheat": "The yield of Wheat is 30.7 tons.",
        "Potato": "The yield of Potato is 18.13 tons."
    },
    "Irrigation_Type": {
        "Sprinkler": "Sprinkler irrigation is suitable for crops like Cotton, Tomato, and Barley.",
        "Manual": "Manual irrigation is typically used for smaller fields like Carrot and Wheat.",
        "Flood": "Flood irrigation is common for crops like Rice and Sugarcane.",
        "Rain-fed": "Rain-fed irrigation is used for crops like Soybean and Maize.",
        "Drip": "Drip irrigation is efficient for crops like Tomato, Potato, and Soybean."
    },
    "Soil_Type": {
        "Loamy": "Loamy soil is ideal for a variety of crops, including Carrot and Tomato.",
        "Sandy": "Sandy soil is best for crops like Soybean and Maize.",
        "Clay": "Clay soil is used for crops like Rice and Wheat.",
        "Peaty": "Peaty soil is often used for high-moisture crops like Carrot and Rice.",
        "Silty": "Silty soil is good for crops like Potato and Barley."
    },
    "Season": {
        "Kharif": "Kharif crops are grown during the monsoon season and include Rice, Cotton, and Sugarcane.",
        "Rabi": "Rabi crops are grown during the cooler winter season and include Wheat, Barley, and Maize.",
        "Zaid": "Zaid crops are grown during the short summer season and include Tomato, Barley, and Soybean."
    },
    "Water_Usage": {
        "Cotton": "Cotton uses 76,648.2 cubic meters of water.",
        "Carrot": "Carrot uses 68,725.54 cubic meters of water.",
        "Sugarcane": "Sugarcane uses 75,538.56 cubic meters of water.",
        "Tomato": "Tomato uses 45,401.23 cubic meters of water.",
        "Soybean": "Soybean uses 40,583.57 cubic meters of water.",
        "Rice": "Rice uses 85,208.71 cubic meters of water.",
        "Maize": "Maize uses 60,202.14 cubic meters of water.",
        "Barley": "Barley uses 25,132.48 cubic meters of water.",
        "Wheat": "Wheat uses 42,874.34 cubic meters of water.",
        "Potato": "Potato uses 41,862.86 cubic meters of water."
    }
}

# General responses for random queries
general_responses = [
    "Farming is the backbone of agriculture and provides essential food for the world.",
    "Soil health is crucial for sustainable farming. Organic farming methods help maintain soil fertility.",
    "Did you know? Rice is one of the most water-intensive crops, especially in the Kharif season.",
    "The choice of irrigation system significantly affects crop yield. Drip irrigation is very efficient.",
    "Farming technologies like drones and AI are helping increase crop yield and sustainability.",
    "The world's food supply relies on diverse crop types and efficient water management."
]

# Function to determine user intent using spaCy
def get_intent(query):
    # Process the query with spaCy NLP model
    doc = nlp(query.lower())
    
    # Check if the query matches any crop name or parameter
    crops = list(responses[selected_field].keys())
    
    for crop in crops:
        if crop.lower() in query.lower():
            return crop
    return None

# Function to generate a response based on the user input and intent
def generate_response(query):
    # Determine the intent of the user's query
    crop_name = get_intent(query)
    
    if crop_name:
        return responses[selected_field].get(crop_name, "Sorry, I don't have information on that specific crop.")
    else:
        return random.choice(general_responses)

# Handle user query and response
if user_input:
    response = generate_response(user_input)
    st.session_state.chat.append(("You", user_input))
    st.session_state.chat.append(("AgriGPT", response))

# Display the chat history
if 'chat' not in st.session_state:
    st.session_state.chat = []

for sender, msg in st.session_state.chat:
    color = "#DCF8C6" if sender == "You" else "#F1F0F0"
    align = "right" if sender == "You" else "left"
    st.markdown(
        f"<div style='background-color:{color}; padding:10px; border-radius:10px; text-align:{align}; margin:5px;'><b>{sender}:</b> {msg}</div>",
        unsafe_allow_html=True
    )
