
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

#---------------------------------------
# page config
#---------------------------------------

st.set_page_config(
    page_title="RecycleVision",
    page_icon = "♻️",
    layout = "centered"
)

#----------------------------------------
# load model
#----------------------------------------

## Load the Trained Model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("best_model (1).h5")
model = load_model()

## Define Class Names
class_names = ['cardboard', 'glass', 'metal', 'organic', 'paper', 'plastic']

## Image Preprocessing Function
def preprocess_image(image):
    image = image.resize((224,224))
    image = np.array(image)/255.0
    image = np.expand_dims(image,axis=0)
    return image 

#---------------------------------------
# Sidebar Navigation
#--------------------------------------

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "GO TO",
    ["Introduction", "About the model", "Upload and Predict", "How Results Work"]
)

#-----------------------------------------
# INTRODUCTION PAGE
#-----------------------------------------
if page == "Introduction":
    st.title("♻️ RecycleVision")
    st.subheader("AI-Based Garbage Classification System")

    st.write("""
             RecycleVision is a deep learning application that automatically classifies 
    garbage images into categories like plastic, metal, glass, paper, cardboard, 
    and organic waste.
    
    This project aims to support smart recycling and environmental sustainability."""
             )
    
#-----------------------------------------
# ABOUT MODEL Model
#----------------------------------------
elif page == "About the model":
    st.title("About The Model")

    st.write("""
             - Model Type: Convolutional Neural Network (CNN)
    - Technique: Transfer Learning
    - Base Model: MobileNetV2
    - Training Dataset: Garbage Classification (6 classes)
    - Evaluation Metric: F1-score."""
             )    
   
    st.success("MobileNetV2 was selected based on highest F1-score and balanced performance.")

# -------------------------------
# UPLOAD & PREDICT PAGE
# -------------------------------
elif page == "Upload and Predict":

    st.title("Upload & Predict")

    uploded_file = st.file_uploader(
        "upload a grabage image",
        type = ["jpg", "jpeg", "png"]
    )

    if uploded_file is not None:
        image = Image.open(uploded_file)
        st.image(image,caption="uploaded image",use_column_width=True)

        processed_image = preprocess_image(image)
        predictions = model.predict(processed_image)[0]

        predicted_index = np.argmax(predictions)
        predicted_classes = class_names[predicted_index]
        confidence =predictions[predicted_index]*100

        st.subheader(f"predicted category : **{predicted_classes}**")
        st.write(f"confidence: **{confidence}**")

        st.subheader("Top 3 predictions")
        top_3_indices = np.argsort(predictions)[-3:][::-1]

        for i in top_3_indices:
            st.write(f"{class_names[i]} : {predictions[i]*100:.2f}%")

# -------------------------------
# HOW RESULTS WORK PAGE
# -------------------------------
elif page == "How Results Work":

    st.title("How Results Are Generated")
    st.write("""
    - The uploaded image is resized to 224*224 pixels.
    - Pixel values are normalized between 0 and 1.
    - The trained CNN extracts features from the image.
    - The final layer uses Softmax to generate probabilities.
    - The class with highest probability is shown as prediction.
    """)

    st.info("Confidence score represents how sure the model is about its prediction.")            


