
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.title("Fashion Image Classification 👗")
st.write("Upload a clothing image to predict its category.")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("fashion_cnn_model (2).keras")

model = load_model()

classes = [
    "T-shirt/Top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle Boot"
]

file = st.file_uploader("Upload clothing image", type=["jpg", "jpeg", "png"])

if file:
    img = Image.open(file).convert("L")
    st.image(img, caption="Uploaded Image")

    img = img.resize((28, 28))
    arr = np.array(img) / 255.0
    arr = arr.reshape(1, 28, 28, 1)

    result = model.predict(arr)
    index = np.argmax(result)

    st.success("Predicted Category: " + classes[index])
    st.write("Confidence:", round(float(result[0][index]) * 100, 2), "%")
