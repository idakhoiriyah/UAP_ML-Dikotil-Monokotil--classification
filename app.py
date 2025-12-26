import json
from pathlib import Path
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="UAP Klasifikasi Citra", layout="centered")

st.title("🖼️ UAP Pembelajaran Mesin")
st.subheader("Klasifikasi Citra Dikotil dan Monokotil")

# ======================
# Load label
# ======================
LABELS_PATH = Path("models/labels.json")
labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))

# ======================
# Pilihan model
# ======================
MODEL_OPTIONS = {
    "CNN Base (Non-Pretrained)": "models/cnn_base.keras",
    "ResNet50 (Pretrained)": "models/resnet50.keras",
    "MobileNetV2 (Pretrained)": "models/mobilenetv2.keras",
}

@st.cache(allow_output_mutation=True)
def load_model(model_path):
    return tf.keras.models.load_model(model_path)


# ======================
# Upload gambar
# ======================
uploaded_file = st.file_uploader(
    "Upload gambar daun (jpg/png)",
    type=["jpg", "jpeg", "png"]
)

model_name = st.selectbox("Pilih Model", list(MODEL_OPTIONS.keys()))

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Gambar Input")

    if st.button("🔍 Prediksi"):
        with st.spinner("Memproses gambar..."):
            model = load_model(MODEL_OPTIONS[model_name])

            img = image.resize((224, 224))
            img_array = np.array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            prediction = model.predict(img_array)
            pred_index = np.argmax(prediction)
            confidence = prediction[0][pred_index]

            st.success("Prediksi selesai!")

            st.write(f"**Model:** {model_name}")
            st.write(f"**Hasil Prediksi:** {labels[pred_index]}")
            st.write(f"**Confidence:** {confidence:.4f}")

else:
    st.info("Silakan upload gambar terlebih dahulu.")
