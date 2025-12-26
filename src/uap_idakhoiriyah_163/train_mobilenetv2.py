import json
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers

DATA_DIR = Path("data/split")
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 5

MODEL_OUT = Path("models/mobilenetv2.keras")
LABELS_PATH = Path("models/labels.json")

def main():
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    num_classes = len(labels)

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

    base_model = tf.keras.applications.MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )
    base_model.trainable = False  # FREEZE

    model = tf.keras.Sequential([
        layers.Rescaling(1./255),
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS
    )

    MODEL_OUT.parent.mkdir(exist_ok=True)
    model.save(MODEL_OUT)
    print(f"Saved model to {MODEL_OUT}")

if __name__ == "__main__":
    main()
