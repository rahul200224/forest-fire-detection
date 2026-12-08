"""Run:  python -m src.predict path/to/image.jpg"""
import sys
import cv2
import numpy as np
import tensorflow as tf
from src.config import IMG_SIZE, MODEL_PATH, THRESHOLD


def load_model(path=MODEL_PATH):
    return tf.keras.models.load_model(path)


def predict_rgb(model, rgb_image):
    """rgb_image: numpy array (H, W, 3), uint8. Returns P(fire) in [0, 1]."""
    img = cv2.resize(rgb_image, IMG_SIZE).astype("float32")
    return float(model.predict(img[None, ...], verbose=0)[0][0])


if __name__ == "__main__":
    model = load_model()
    bgr = cv2.imread(sys.argv[1])
    prob = predict_rgb(model, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    print(f"P(fire) = {prob:.3f} ->", "FIRE" if prob >= THRESHOLD else "NO FIRE")
