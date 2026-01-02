# ♻️ RecycleVision – Garbage Image Classification Using Deep Learning

RecycleVision is a deep learning–based web application that classifies garbage images into different waste categories such as **plastic, metal, glass, paper, cardboard, and organic waste**.  
The project aims to support **smart recycling** and **environmental sustainability** by automating waste segregation using computer vision.

---

## 🚀 Features

- Upload an image of garbage
- Predict the waste category using a trained CNN model
- Display prediction confidence score
- Show top-3 predicted classes
- User-friendly web interface built with Streamlit
- Deployed on Streamlit Cloud

---

## 🧠 Model & Technique

- **Approach:** Deep Learning (Convolutional Neural Networks)
- **Technique:** Transfer Learning
- **Models Trained:**
  - MobileNetV2
  - ResNet50
  - EfficientNetB0
- **Final Model Selected:** EfficientNetB0 (based on highest F1-score and balanced performance)
- **Frameworks:** TensorFlow, Keras

---

## 📂 Dataset

- **Source:** Kaggle – Garbage Classification Dataset
- **Classes (6):**
  - Cardboard
  - Glass
  - Metal
  - Organic
  - Paper
  - Plastic
- Images were resized, normalized, and augmented before training.

---

## ⚙️ Data Preprocessing

- Image resizing to **224 × 224**
- Pixel normalization (0–1)
- Data augmentation:
  - Rotation
  - Flipping
  - Zoom
- Class distribution analyzed using EDA

---

## 📊 Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

The final model was selected based on **macro F1-score** to ensure balanced performance across all classes.

---

## 🌐 Streamlit Application

The Streamlit app provides:
- Sidebar navigation
- Image upload functionality
- Real-time prediction
- Confidence score
- Top-3 predictions for interpretability

---

## 🛠️ Tech Stack

- Python 3.11
- TensorFlow / Keras
- NumPy
- Pillow
- Scikit-learn
- Matplotlib
- Streamlit

---

## 📦 Project Structure

