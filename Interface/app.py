# Packages 
import tensorflow as tf
from tensorflow.keras.models import load_model
import streamlit as st
import numpy as np
from PIL import Image
from pathlib import Path

# Chemin absolu vers le modèle 
_HERE = Path(__file__).resolve().parent
MODEL_PATH = str(_HERE /"Models_Save"/"Image_classify.keras")

# Titre de page 
st.set_page_config(
    page_title="FRUITS & VEGETABLES CLASSIFIER",
    page_icon="🍎",
    layout="centered"
)

st.title("🍎 Fruits & Vegetables Classifier")

# Chargement du modèle 
@st.cache_resource
def load_classification_model():
    return load_model(MODEL_PATH)

model = load_classification_model()

data_cat = [
    "apple", "banana", "beetroot", "bell pepper", "cabbage",
    "capsicum", "carrot", "cauliflower", "chilli pepper", "corn",
    "cucumber", "eggplant", "garlic", "ginger", "grapes",
    "jalepeno", "kiwi", "lemon", "lettuce", "mango",
    "onion", "orange", "paprika", "pear", "peas",
    "pineapple", "pomegranate", "potato", "raddish", "soy beans",
    "spinach", "sweetcorn", "sweetpotato", "tomato", "turnip",
    "watermelon"
]

img_height = 180
img_width = 180

# Upload de l'image 
uploaded_file = st.file_uploader(
    "Choisissez une image",
    type=["jpg", "jpeg", "png", "bmp", "webp"],
    help="Formats acceptés : JPG, PNG, BMP, WEBP"
)

if uploaded_file is not None:

    # Affichage de l'image 
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Image chargée", use_container_width=True)

    # Preprocessing 
    image_resized = image.resize((img_width, img_height))
    img_array = tf.keras.utils.img_to_array(image_resized)
    img_batch = tf.expand_dims(img_array, axis=0)   

    # Prédiction 
    with st.spinner("Analyse en cours..."):
        predictions = model.predict(img_batch, verbose=0)
        score = tf.nn.softmax(predictions[0]).numpy()

    predicted_label = data_cat[np.argmax(score)]
    confidence = round(float(np.max(score)) * 100, 2)

    # Résultat
    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.metric(label="Prédiction", value=predicted_label.capitalize())

    with col2:
        st.metric(label="Confiance", value=f"{confidence} %")

    # Top 3 des prédictions
    st.subheader("Top 3 des prédictions")
    top3_indices = np.argsort(score)[::-1][:3]

    for i, idx in enumerate(top3_indices):
        label = data_cat[idx].capitalize()
        proba = float(score[idx]) * 100
        is_top = i == 0
        
        # Affichage propre des barres de progression
        st.markdown(f"**{label}**" if is_top else label)
        st.progress(float(score[idx]), text=f"{proba:.2f} %")

else:
    # Message d'accueil
    st.info("Téléchargez une image pour commencer la classification.")

# Signature
st.divider()
st.markdown("<p style='text-align: center; color: gray;'>Author : @Madiba</p>", unsafe_allow_html=True)