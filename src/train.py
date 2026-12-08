"""Run:  python -m src.train"""
import os
import tensorflow as tf
from src.config import *
from src.data import load_all
from src.model import build_model, compile_model


def main():
    os.makedirs("models", exist_ok=True)
    train_ds, val_ds, _ = load_all()
    model, base = build_model()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(MODEL_PATH, monitor="val_auc", mode="max", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2),
    ]

    # Phase 1: train only the new head
    compile_model(model, LR_HEAD)
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_HEAD, callbacks=callbacks)

    # Phase 2: unfreeze the last 30 layers and fine-tune with a tiny learning rate
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    compile_model(model, LR_FINE)
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_FINE, callbacks=callbacks)

    model.save(MODEL_PATH)
    print("Saved model to", MODEL_PATH)


if __name__ == "__main__":
    main()
