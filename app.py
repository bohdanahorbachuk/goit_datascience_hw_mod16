import os
# --- Обмеження потоків TensorFlow для macOS ---
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"

import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
import matplotlib.pyplot as plt
import pickle

st.set_page_config(page_title="🧠 Класифікація Fashion MNIST", layout="wide")
st.title("🧠 Класифікація зображень Fashion MNIST")

MODEL_DIR = "data/models"

# --- Назви класів Fashion MNIST ---
class_names = [
    "Футболка/топ", "Штани", "Светр", "Сукня", "Пальто",
    "Сандалі", "Сорочка", "Кросівки", "Сумка", "Черевики"
]

# --- Завантаження моделі ---
def load_model(model_path):
    model = tf.keras.models.load_model(model_path, compile=False)
    return model

# --- Вибір моделі ---
model_choice = st.selectbox(
    "Оберіть модель для класифікації",
    ["CNN (28×28×1)", "VGG16 (48×48×3)"]
)

# --- Визначення файлів ---
if "CNN" in model_choice:
    model_file = "cnn_model.h5"
    history_file = "cnn_history.pkl"
else:
    model_file = "vgg16_model.h5"
    history_file = "vgg_history.pkl"

model_path = os.path.join(MODEL_DIR, model_file)

# --- Перевірка наявності файлу ---
if not os.path.exists(model_path):
    st.error(f"❌ Не знайдено файл моделі: {model_file}")
    st.stop()

# --- Завантаження моделі ---
with st.spinner(f"🔄 Завантаження моделі **{model_file}**..."):
    model = load_model(model_path)
st.success(f"✅ Модель **{model_choice}** успішно завантажена!")

# --- Попередня обробка зображення ---
def preprocess_image(img, model_type):
    """Підготовка зображення під відповідну модель"""
    if model_type == "CNN (28×28×1)":
        img = img.convert("L")  # grayscale
        img = img.resize((28, 28))
        img_array = np.array(img) / 255.0
        img_array = img_array.reshape(1, 28, 28, 1)
    else:
        img = img.convert("RGB")
        img = img.resize((48, 48))
        img_array = np.array(img) / 255.0
        img_array = img_array.reshape(1, 48, 48, 3)
    return img_array

# --- Візуалізація історії навчання ---
def plot_history(history_dict, title="Модель"):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))

    axs[0].plot(history_dict.get("loss", []), label="Train Loss")
    axs[0].plot(history_dict.get("val_loss", []), label="Val Loss")
    axs[0].set_title(f"{title} — Втрати")
    axs[0].legend()

    axs[1].plot(history_dict.get("accuracy", []), label="Train Accuracy")
    axs[1].plot(history_dict.get("val_accuracy", []), label="Val Accuracy")
    axs[1].set_title(f"{title} — Точність")
    axs[1].legend()

    plt.tight_layout()
    st.pyplot(fig)

# --- Завантаження зображення та передбачення ---
uploaded_file = st.file_uploader("📁 Завантажте зображення одягу", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file)
        st.image(image, caption="🖼 Завантажене зображення", use_container_width=True)

        # Підготовка
        img_array = preprocess_image(image, model_choice)

        # Передбачення
        preds = model.predict(img_array)
        pred_class = int(np.argmax(preds))
        pred_class_name = class_names[pred_class]
        confidence = float(np.max(preds))

        st.markdown(f"### ✅ Передбачений клас: **{pred_class_name}** (ймовірність {confidence:.2f})")

        st.write("📊 Ймовірності по всіх класах:")
        for i, p in enumerate(preds[0]):
            st.write(f"{class_names[i]}: {p:.3f}")

    except Exception as e:
        st.error(f"❌ Помилка при обробці зображення: {e}")

# --- Відображення графіків історії навчання ---
st.subheader("📈 Графіки навчання")

if st.checkbox("Показати історію навчання"):
    try:
        with open(os.path.join(MODEL_DIR, history_file), "rb") as f:
            history_obj = pickle.load(f)

        # Якщо це об'єкт History — беремо словник усередині
        history_dict = history_obj.history if hasattr(history_obj, "history") else history_obj

        plot_history(history_dict, title=model_choice)

    except FileNotFoundError:
        st.warning(f"⚠️ Файл '{history_file}' не знайдено.")
    except Exception as e:
        st.error(f"❌ Помилка при відображенні графіків: {e}")
