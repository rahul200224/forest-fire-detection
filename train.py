"""Forest fire detection: two-phase transfer learning with MobileNetV2."""
import argparse
import json
import os

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

IMG_SIZE = (224, 224)
# "no_fire" -> 0, "fire" -> 1, so sigmoid output = P(fire)
CLASS_NAMES = ["no_fire", "fire"]


def load_split(path, batch_size, shuffle):
    ds = keras.utils.image_dataset_from_directory(
        path,
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        image_size=IMG_SIZE,
        batch_size=batch_size,
        shuffle=shuffle,
        seed=42,
    )
    return ds.prefetch(tf.data.AUTOTUNE)


def build_model():
    augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.15),
            layers.RandomContrast(0.2),
        ],
        name="augmentation",
    )

    backbone = keras.applications.MobileNetV2(
        input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet"
    )
    backbone.trainable = False

    inputs = keras.Input(shape=IMG_SIZE + (3,))
    x = augmentation(inputs)
    x = keras.applications.mobilenet_v2.preprocess_input(x)
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inputs, outputs), backbone


def compile_model(model, lr):
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="auc"),
        ],
    )


def callbacks(ckpt_path):
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max", patience=5, restore_best_weights=True
        ),
        keras.callbacks.ModelCheckpoint(
            ckpt_path, monitor="val_auc", mode="max", save_best_only=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7
        ),
    ]


def class_weights(train_ds):
    counts = {0: 0, 1: 0}
    for _, y in train_ds:
        ones = int(tf.reduce_sum(y).numpy())
        counts[1] += ones
        counts[0] += int(y.shape[0]) - ones
    total = counts[0] + counts[1]
    return {k: total / (2.0 * max(v, 1)) for k, v in counts.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="models")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--epochs1", type=int, default=10)
    p.add_argument("--epochs2", type=int, default=15)
    p.add_argument("--unfreeze", type=int, default=30)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    train_ds = load_split(f"{args.data}/train", args.batch, True)
    val_ds = load_split(f"{args.data}/val", args.batch, False)

    weights = class_weights(train_ds)
    print("class weights:", weights)

    model, backbone = build_model()
    ckpt = os.path.join(args.out, "fire_model.keras")

    # Phase 1: backbone frozen, train the head only
    compile_model(model, 1e-3)
    h1 = model.fit(
        train_ds, validation_data=val_ds, epochs=args.epochs1,
        class_weight=weights, callbacks=callbacks(ckpt),
    )

    # Phase 2: unfreeze last N backbone layers, fine-tune with a tiny lr
    backbone.trainable = True
    for layer in backbone.layers[: -args.unfreeze]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    compile_model(model, 1e-5)
    h2 = model.fit(
        train_ds, validation_data=val_ds, epochs=args.epochs2,
        class_weight=weights, callbacks=callbacks(ckpt),
    )

    model.save(ckpt)
    history = {"phase1": h1.history, "phase2": h2.history}
    with open(os.path.join(args.out, "history.json"), "w") as f:
        json.dump(history, f, default=float, indent=2)
    print("saved", ckpt)


if __name__ == "__main__":
    main()
