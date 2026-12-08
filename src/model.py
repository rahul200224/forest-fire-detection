"""Transfer-learning model: MobileNetV2 (ImageNet) + small classifier head."""
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from src.config import IMG_SIZE


def build_model():
    inputs = layers.Input(shape=IMG_SIZE + (3,))

    # Augmentation (only active during training) -> fights overfitting
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.1)(x)
    x = layers.RandomZoom(0.15)(x)
    x = layers.RandomContrast(0.2)(x)

    # Scale pixels 0..255 -> -1..1 (what MobileNetV2 expects), inside the model
    x = layers.Rescaling(1 / 127.5, offset=-1)(x)

    base = MobileNetV2(include_top=False, weights="imagenet", input_shape=IMG_SIZE + (3,))
    base.trainable = False                       # phase 1: freeze
    x = base(x, training=False)                  # keep BatchNorm in inference mode

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)   # probability of FIRE
    return models.Model(inputs, outputs), base


def compile_model(model, lr):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="binary_crossentropy",
        metrics=["accuracy",
                 tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.Recall(name="recall"),
                 tf.keras.metrics.AUC(name="auc")],
    )
