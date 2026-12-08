"""Load images from folders into tf.data pipelines."""
import tensorflow as tf
from src.config import IMG_SIZE, BATCH_SIZE, CLASS_NAMES, DATA_DIR


def load_split(split, shuffle):
    ds = tf.keras.utils.image_dataset_from_directory(
        f"{DATA_DIR}/{split}",
        class_names=CLASS_NAMES,      # forces no_fire=0, fire=1
        label_mode="binary",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        seed=42,
    )
    return ds.prefetch(tf.data.AUTOTUNE)   # overlap data loading with training


def load_all():
    return load_split("train", True), load_split("val", False), load_split("test", False)
