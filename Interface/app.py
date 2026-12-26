# Packages 
import os

import requests
import streamlit as st
from PIL import Image

# Adresse de l'API de prédiction (définie par docker-compose)
API_URL = os.getenv("API_URL", "http://localhost:8000/predict")
API_TIMEOUT = 30

# Titre de page 
st.set_page_config(
    page_title="FRUITS & VEGETABLES CLASSIFIER",
    page_icon="🍎",
    layout="centered"
)

st.title("🍎 Fruits & Vegetables Classifier")

# Appel de l'API
def predict(file):
    response = requests.post(
        API_URL,
        files={"file": (file.name, file.getvalue(), file.type)},
        timeout=API_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()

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

    # Prédiction 
    try:
        with st.spinner("Analyse en cours..."):
            result = predict(uploaded_file)
    except requests.HTTPError as e:
        st.error(f"L'API a refusé la requête (code {e.response.status_code}).")
        st.stop()
    except requests.RequestException:
        st.error("L'API de prédiction est injoignable. Vérifiez qu'elle est démarrée.")
        st.stop()

    # Résultat
    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.metric(label="Prédiction", value=result["prediction"])

    with col2:
        st.metric(label="Confiance", value=f"{result['confidence']} %")

    # Top 3 des prédictions
    st.subheader("Top 3 des prédictions")

    for i, item in enumerate(result["top_3"]):
        label = item["label"]
        proba = item["probability"]
        is_top = i == 0
        
        # Affichage propre des barres de progression
        st.markdown(f"**{label}**" if is_top else label)
        st.progress(min(proba / 100, 1.0), text=f"{proba:.2f} %")

else:
    # Message d'accueil
    st.info("Téléchargez une image pour commencer la classification.")

# Signature
st.divider()
st.markdown("<p style='text-align: center; color: gray;'>Author : @Madiba</p>", unsafe_allow_html=True)