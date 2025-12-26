import random
import shutil
from pathlib import Path

random.seed(42)

RAW_DIR = Path("data/raw")          # isi: dikotil/, monokotil/
OUT_DIR = Path("data/split")        # output: train/val/test
SPLIT = {"train": 0.8, "val": 0.1, "test": 0.1}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}

def list_images(folder: Path):
    return [p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS]

def main():
    classes = [p.name for p in RAW_DIR.iterdir() if p.is_dir()]
    if not classes:
        raise RuntimeError(f"Tidak ada folder kelas di {RAW_DIR}. Buat: data/raw/dikotil dan data/raw/monokotil")

    for split in SPLIT:
        for cls in classes:
            (OUT_DIR / split / cls).mkdir(parents=True, exist_ok=True)

    for cls in classes:
        cls_dir = RAW_DIR / cls
        images = list_images(cls_dir)
        if len(images) == 0:
            raise RuntimeError(f"Folder kelas '{cls}' kosong: {cls_dir}")

        random.shuffle(images)

        n = len(images)
        n_train = int(SPLIT["train"] * n)
        n_val = int(SPLIT["val"] * n)

        split_map = {
            "train": images[:n_train],
            "val": images[n_train:n_train+n_val],
            "test": images[n_train+n_val:],
        }

        for split, items in split_map.items():
            for src in items:
                dst = OUT_DIR / split / cls / src.name
                shutil.copy2(src, dst)

        print(f"[{cls}] total={n} train={len(split_map['train'])} val={len(split_map['val'])} test={len(split_map['test'])}")

    print("\nSelesai! Dataset sudah di-split ke data/split/")

if __name__ == "__main__":
    main()
