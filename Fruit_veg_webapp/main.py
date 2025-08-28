import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="Fruits & Vegetables Recognition",
    page_icon="🍎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load model and labels once (not changing prediction part)
model = tf.keras.models.load_model("trained_model.h5")
with open("labels.txt") as f:
    labels = [line.strip() for line in f.readlines()]

def model_prediction(test_image):
    # prediction code unchanged as per request
    img = Image.open(test_image).resize((64, 64))
    input_arr = tf.keras.preprocessing.image.img_to_array(img)
    input_arr = np.array([input_arr])  # batch dimension
    predictions = model.predict(input_arr)
    return np.argmax(predictions), np.max(predictions)

# Sidebar selection
st.sidebar.title("Dashboard")
app_mode = st.sidebar.selectbox("Select Page", ["Home", "About Project", "Prediction"])

if app_mode == "Home":
    st.title("Fruits & Vegetables Recognition System")
    st.write("Welcome! Upload an image on the Prediction page to see the model in action.")
    st.image("home_img.jpg", use_column_width=True)

elif app_mode == "About Project":
    st.header("About the Project")

    st.markdown("""
    This project presents a Fruits & Vegetables Recognition system powered by a Convolutional Neural Network (CNN), developed using TensorFlow and Keras.  
    The model is designed to classify images into 34 categories encompassing common fruits and vegetables with high accuracy, supporting applications such as smart retail, automated dietary tracking, and agricultural monitoring.

    ### Model Architecture and Training

    - The CNN model consists of multiple convolutional, pooling, and fully connected layers optimized for image feature extraction and classification.  
    - Input images are resized to 64×64 pixels to standardize input data and reduce computational complexity.  
    - The model was trained using the Adam optimizer with a cross-entropy loss function, ensuring robust convergence.  
    - Data augmentation techniques such as rotation, zoom, and flip were applied to improve generalization and performance on unseen data.

    ### Dataset Overview

    The dataset includes a diverse range of 34 classes divided into fruits and vegetables:

    **Fruits:**  
    Banana, Apple, Pear, Grapes, Orange, Kiwi, Watermelon, Pomegranate, Pineapple, Mango

    **Vegetables:**  
    Cucumber, Carrot, Capsicum, Onion, Potato, Lemon, Tomato, Radish, Beetroot, Cabbage, Lettuce, Spinach, Soybean, Cauliflower, Bell Pepper, Chili Pepper, Turnip, Corn, Sweetcorn, Sweet Potato, Paprika, Jalapeño, Ginger, Garlic, Peas, Eggplant

    ### Dataset Structure

    The dataset is organized into three subsets to facilitate the training process and evaluate model performance thoroughly:

    - **Training Set:** 100 images per class  
    - **Validation Set:** 10 images per class  
    - **Test Set:** 10 images per class  

    All images are preprocessed to uniform 64×64 pixel dimensions. This normalized input size ensures consistent training and reliable inference results.

    ### Applications and Use Cases

    This recognition system can be integrated into:

    - Smart retail solutions for automated product identification and inventory management.  
    - Dietary and nutritional tracking apps that identify foods visually.  
    - Agricultural automation systems for crop monitoring and management.

    The user-friendly Streamlit interface allows easy image upload and instant classification results, empowering users to utilize the model without technical expertise.
    """)


elif app_mode == "Prediction":
    st.header("Model Prediction")
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)
        if st.button("Predict"):
            with st.spinner('Predicting...'):
                pred_index, confidence = model_prediction(uploaded_file)
                st.success(f"Prediction: **{labels[pred_index]}** with confidence: {confidence:.2%}")

