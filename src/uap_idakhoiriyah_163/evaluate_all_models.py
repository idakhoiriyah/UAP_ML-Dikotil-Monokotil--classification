import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt

DATA_DIR = Path("data/split")
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

LABELS_PATH = Path("models/labels.json")
OUT_DIR = Path("reports")
OUT_DIR.mkdir(exist_ok=True)

MODELS = {
    "cnn_base": Path("models/cnn_base.keras"),
    "resnet50": Path("models/resnet50.keras"),
    "mobilenetv2": Path("models/mobilenetv2.keras"),
}

def eval_one(model_name, model_path, labels, test_ds):
    model = tf.keras.models.load_model(model_path)

    y_true, y_pred = [], []
    for x_batch, y_batch in test_ds:
        probs = model.predict(x_batch, verbose=0)
        preds = np.argmax(probs, axis=1)
        y_true.extend(y_batch.numpy().tolist())
        y_pred.extend(preds.tolist())

    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=labels, digits=4)
    cm = confusion_matrix(y_true, y_pred)

    # simpan report
    (OUT_DIR / f"{model_name}_report.txt").write_text(
        f"Accuracy: {acc:.4f}\n\n{report}\nConfusion Matrix:\n{cm}",
        encoding="utf-8"
    )

    # plot confusion matrix
    plt.figure()
    plt.imshow(cm)
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks(range(len(labels)), labels, rotation=45, ha="right")
    plt.yticks(range(len(labels)), labels)

    for i in range(len(labels)):
        for j in range(len(labels)):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")

    plt.tight_layout()
    plt.savefig(OUT_DIR / f"{model_name}_cm.png", dpi=200)
    plt.close()

    return acc

def main():
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))

    test_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "test",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False,
    )

    results = {}

    for name, path in MODELS.items():
        if not path.exists():
            print(f"SKIP {name}: model not found -> {path}")
            continue

        print(f"Evaluating {name} ...")
        results[name] = eval_one(name, path, labels, test_ds)

    print("\n=== ACCURACY SUMMARY ===")
    for k, v in results.items():
        print(f"{k}: {v:.4f}")

    summary = "\n".join([f"{k}: {v:.4f}" for k, v in results.items()])
    (OUT_DIR / "summary.txt").write_text(summary, encoding="utf-8")

    print("\nSaved summary to reports/summary.txt")

if __name__ == "__main__":
    main()
