import os
import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

try:
    from google import genai
except ImportError:
    genai = None

APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "models" / "animal_disease_model.keras"
LABELS_PATH = APP_DIR / "models" / "class_names.json"
IMAGE_SIZE = (224, 224)

st.set_page_config(page_title="Animal Disease AI Assistant", page_icon="🐾", layout="wide")
st.title("🐾 Animal Disease Image Classifier")
st.caption("Educational decision-support prototype — not a veterinary diagnosis or prescription.")

with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input(
        "Gemini API key (optional)",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
        help="You can also set GEMINI_API_KEY as an environment variable or Streamlit secret."
    )
    st.divider()
    st.write("**Model status**")
    st.write("Ready" if MODEL_PATH.exists() and LABELS_PATH.exists() else "Model files not found")

@st.cache_resource
def load_model_and_labels():
    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        return None, None
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    return model, labels

model, class_names = load_model_and_labels()

st.info(
    "This app classifies an uploaded animal-condition image using a model trained on your labeled dataset. "
    "It does not predict future outbreaks or confirm disease. Image-only predictions can be wrong."
)

if model is None:
    st.warning(
        "No trained model found. First prepare the dataset and run `python train_model.py`. "
        "The trained model and class_names.json will be saved in the models folder."
    )

uploaded = st.file_uploader("Upload a clear animal/condition image", type=["jpg", "jpeg", "png", "webp"])
if uploaded:
    try:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded image", width=360)
    except Exception as exc:
        st.error(f"Could not read image: {exc}")
        st.stop()

    animal_name = st.text_input("Animal type (optional)", placeholder="e.g. Dog, Cat, Cow")
    age = st.text_input("Age (optional)", placeholder="e.g. 2 years")
    symptoms = st.text_area("Observed symptoms (optional)", placeholder="Describe symptoms, duration, appetite, behaviour...")
    if st.button("Analyze image", type="primary", disabled=(model is None)):
        resized = image.resize(IMAGE_SIZE)
        array = np.asarray(resized, dtype=np.float32)
        batch = np.expand_dims(array, axis=0)
        with st.spinner("Running image classifier..."):
            probs = model.predict(batch, verbose=0)[0]
        top_idx = np.argsort(probs)[::-1][:3]
        best_idx = int(top_idx[0])
        predicted = class_names[best_idx]
        confidence = float(probs[best_idx]) * 100

        st.subheader("Model output")
        st.metric("Top predicted class", predicted, f"{confidence:.1f}% model score")
        st.caption("The score is not a clinically validated probability. Review the alternatives below.")
        st.write("Top predictions")
        for idx in top_idx:
            st.write(f"- **{class_names[int(idx)]}** — {float(probs[int(idx)])*100:.1f}%")

        if confidence < 50:
            st.warning("Low model score. Do not rely on this result; arrange a veterinary examination.")

        st.subheader("Care information")
        st.warning(
            "This is not a diagnosis. Do not start, stop, or change medicines based on this app. "
            "A licensed veterinarian must examine the animal and decide whether tests or treatment are needed."
        )
        if api_key and genai is not None:
            prompt = f"""
You are providing general animal-health education, not a diagnosis.
A machine-learning image classifier's top label is: {predicted}
Classifier score: {confidence:.1f}% (not clinically validated).
Animal type: {animal_name or 'not supplied'}
Age: {age or 'not supplied'}
User-reported symptoms: {symptoms or 'not supplied'}

Write a cautious, plain-language educational response with:
1. What this condition label generally refers to (say it is unconfirmed).
2. Other possible explanations and why a physical exam/testing may be needed.
3. Safe, non-drug supportive steps while arranging veterinary advice.
4. Warning signs that require urgent veterinary care.
5. Questions/information to share with a veterinarian.

Do NOT prescribe medicines, provide drug names as a treatment recommendation, calculate doses,
recommend antibiotics/antiparasitics/steroids, or suggest human medicines. Explicitly say that
only a veterinarian can select medication after examination and diagnosis.
"""
            try:
                with st.spinner("Preparing general educational information..."):
                    client = genai.Client(api_key=api_key)
                    result = client.models.generate_content(
                        model="gemini-2.5-flash",
                        contents=prompt
                    )
                st.markdown(result.text or "No response was returned.")
            except Exception as exc:
                st.error(f"Gemini request failed: {exc}")
        elif api_key and genai is None:
            st.error("Install the Google GenAI package: pip install google-genai")
        else:
            st.info("Add a Gemini API key in the sidebar to generate general care information. The classifier works without it.")

st.divider()
st.caption("For emergencies (difficulty breathing, collapse, seizures, severe bleeding, inability to urinate, or rapid deterioration), contact an emergency veterinary service immediately.")
