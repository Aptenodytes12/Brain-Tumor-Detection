pip install streamlit tensorflow pillow

import streamlit as st
from PIL import Image, ImageOps
import numpy as np
import tensorflow as tf

# Load your trained CNN model
model = tf.keras.models.load_model("cnn_model_BT.h5")

# Function to preprocess image
def preprocess_image(image: Image.Image):
    image = ImageOps.fit(image, (224, 224), Image.Resampling.LANCZOS)
    image_array = np.asarray(image)
    normalized_image_array = image_array / 255.0  # normalize to [0, 1]
    return np.expand_dims(normalized_image_array, axis=0)

# Interface layout
st.title("🧠 Brain Tumor Detection from CT Scan")
st.write("Upload a CT scan image to check for brain tumor.")

# Image uploader
uploaded_file = st.file_uploader("Choose a CT scan image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption='Uploaded CT Scan', use_column_width=True)

    with st.spinner("Predicting..."):
        processed_image = preprocess_image(image)
        prediction = model.predict(processed_image)[0]

        # Assuming binary classification: 0 = No Tumor, 1 = Tumor
        if prediction > 0.5:
            st.error("🧠 Tumor Detected with {:.2f}% confidence".format(prediction[0] * 100))
        else:
            st.success("✅ No Tumor Detected with {:.2f}% confidence".format((1 - prediction[0]) * 100))


