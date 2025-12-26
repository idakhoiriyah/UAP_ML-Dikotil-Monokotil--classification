import json
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers


DATA_DIR = Path("data/split")
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10

MODEL_OUT = Path("models/cnn_base.keras")
LABELS_OUT = Path("models/labels.json")


def main():
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "train",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=True,
        seed=42,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "val",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False,
    )

    class_names = train_ds.class_names
    print("Class names:", class_names)

    LABELS_OUT.parent.mkdir(parents=True, exist_ok=True)
    LABELS_OUT.write_text(json.dumps(class_names, ensure_ascii=False), encoding="utf-8")
    print(f"Saved labels to: {LABELS_OUT}")

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    num_classes = len(class_names)

    model = tf.keras.Sequential([
        layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
        layers.Rescaling(1./255),

        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),

        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),

        layers.Conv2D(128, 3, activation="relu"),
        layers.MaxPooling2D(),

        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.summary()

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
    )

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_OUT)
    print(f"Saved model to: {MODEL_OUT}")

    Path("reports").mkdir(exist_ok=True)
    import pandas as pd
    pd.DataFrame(history.history).to_csv("reports/cnn_base_history.csv", index=False)
    print("Saved history: reports/cnn_base_history.csv")


if __name__ == "__main__":
    main()
