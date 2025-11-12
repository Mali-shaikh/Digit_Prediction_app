import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="✏️",
    layout="centered"
)

# Custom CSS for clean design
st.markdown("""
    <style>
        .main {
            background-color: #f8f9fa;
            padding: 2rem;
            border-radius: 20px;
            box-shadow: 0 0 25px rgba(0,0,0,0.1);
        }
        h1 {
            text-align: center;
            color: #2b2b2b;
        }
        .prediction-box {
            font-size: 2.5rem;
            font-weight: 600;
            color: #2E86C1;
            text-align: center;
            margin-top: 20px;
            padding: 15px;
            border-radius: 15px;
            background-color: #EAF2F8;
        }
        footer {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

# App header
st.markdown("<h1>🧠 Handwritten Digit Recognition</h1>", unsafe_allow_html=True)
st.write("Upload an image of a handwritten digit (0–9) and let the model predict it!")

# Load the trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model('digit_model.h5')

model = load_model()

# File uploader
uploaded_file = st.file_uploader("Upload a digit image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Open and process image
    image = Image.open(uploaded_file).convert('L')  # Convert to grayscale
    image = image.resize((28, 28))

    st.image(image, caption='🖼️ Uploaded Image', use_container_width=True)

    # Preprocess image
    img_array = np.array(image)
    img_array = img_array.reshape(1, 28, 28) / 255.0

    # Make prediction
    with st.spinner('🔍 Analyzing your image...'):
        prediction = model.predict(img_array)
        result = np.argmax(prediction)
    
    st.markdown(f"<div class='prediction-box'>Predicted Digit: {result}</div>", unsafe_allow_html=True)

else:
    st.info("👆 Upload a JPG, PNG, or JPEG image to start.")
