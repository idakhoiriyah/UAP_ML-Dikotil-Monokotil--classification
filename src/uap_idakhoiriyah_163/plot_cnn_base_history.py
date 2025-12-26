from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

HIST = Path("reports/cnn_base_history.csv")
OUT_DIR = Path("reports")
OUT_DIR.mkdir(exist_ok=True)

def main():
    df = pd.read_csv(HIST)

    # Loss
    plt.figure()
    plt.plot(df["loss"], label="train_loss")
    plt.plot(df["val_loss"], label="val_loss")
    plt.title("Loss Curve - CNN Base")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "cnn_base_loss.png", dpi=200)
    plt.close()

    # Accuracy
    plt.figure()
    plt.plot(df["accuracy"], label="train_acc")
    plt.plot(df["val_accuracy"], label="val_acc")
    plt.title("Accuracy Curve - CNN Base")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "cnn_base_acc.png", dpi=200)
    plt.close()

    print("Saved:")
    print(" - reports/cnn_base_loss.png")
    print(" - reports/cnn_base_acc.png")

if __name__ == "__main__":
    main()
