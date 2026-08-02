"""Streamlit user interface for Fashion-MNIST inference."""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from PIL import Image

from fashion_mnist.inference import load_predictor, preprocess_image


MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/fashion_mnist_cnn.pt"))

st.set_page_config(
    page_title="Fashion-MNIST · PyTorch",
    page_icon="👕",
    layout="centered",
)

@st.cache_resource
def get_predictor(path: str):
    return load_predictor(path)


st.title("👕 Classification Fashion-MNIST")
st.caption("Réseau convolutif PyTorch · 10 catégories de vêtements")
st.write(
    "Chargez une image centrée d'un vêtement, idéalement sur un fond uni. "
    "L'application détoure et recadre automatiquement le vêtement avant de le "
    "convertir au format 28 × 28 pixels utilisé par Fashion-MNIST."
)

if not MODEL_PATH.is_file():
    st.error(f"Modèle introuvable : `{MODEL_PATH}`")
    st.info("Entraînez-le d'abord avec la commande suivante :")
    st.code("python train.py --epochs 10", language="bash")
    st.stop()

try:
    predictor = get_predictor(str(MODEL_PATH))
except Exception as error:
    st.error("Le fichier du modèle n'a pas pu être chargé.")
    st.exception(error)
    st.stop()

source = st.radio(
    "Source de l'image",
    ("Importer un fichier", "Utiliser la caméra"),
    horizontal=True,
)
if source == "Importer un fichier":
    uploaded_file = st.file_uploader(
        "Image de vêtement", type=("png", "jpg", "jpeg", "webp")
    )
else:
    uploaded_file = st.camera_input("Prendre une photo")

if uploaded_file is None:
    st.info("Ajoutez une image pour lancer la prédiction.")
    st.stop()

try:
    input_image = Image.open(uploaded_file)
    _, prepared_image = preprocess_image(input_image, predictor.mean, predictor.std)
    predictions = predictor.predict(input_image)
except Exception as error:
    st.error("Cette image ne peut pas être analysée.")
    st.exception(error)
    st.stop()

original_column, processed_column = st.columns(2)
with original_column:
    st.image(input_image, caption="Image originale", use_container_width=True)
with processed_column:
    st.image(
        prepared_image.resize((280, 280), Image.Resampling.NEAREST),
        caption="Aperçu d'une des vues analysées (28 × 28)",
        use_container_width=True,
    )

best_label, best_probability = predictions[0]
st.subheader(f"Prédiction : {best_label}")
st.metric("Confiance", f"{best_probability:.1%}")

st.write("**Trois classes les plus probables**")
for label, probability in predictions[:3]:
    st.write(f"{label} — {probability:.1%}")
    st.progress(probability)

st.caption(
    "Pour une photo produit, la confiance moyenne plusieurs cadrages. "
    "Elle reste une probabilité Softmax produite par le modèle et "
    "elle ne garantit pas que la prédiction soit correcte."
)
