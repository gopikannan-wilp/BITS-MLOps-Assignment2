import random
import shutil
from pathlib import Path

from PIL import Image

random.seed(42)

RAW = Path("data/raw")
OUT = Path("data/processed")


def collect(label):
    """Collect images only from the folder belonging to the requested class."""

    folder_map = {
        "cat": RAW / "Cats",
        "dog": RAW / "Dogs",
    }

    folder = folder_map[label]

    if not folder.exists():
        raise FileNotFoundError(f"Dataset folder not found: {folder}")

    valid_extensions = {".jpg", ".jpeg", ".png"}

    return sorted(
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in valid_extensions
    )


def save_group(files, label, split):
    """Resize images to 224x224 RGB and save them in the processed dataset."""

    dest = OUT / split / label
    dest.mkdir(parents=True, exist_ok=True)

    saved = 0
    skipped = 0

    for i, p in enumerate(files):
        try:
            with Image.open(p) as img:
                img = img.convert("RGB")
                img = img.resize((224, 224))
                img.save(dest / f"{label}_{i:05d}.jpg")
                saved += 1
        except Exception as exc:
            print(f"Skipping invalid image: {p} ({exc})")
            skipped += 1

    return saved, skipped


def main():

    if OUT.exists():
        shutil.rmtree(OUT)

    for label in ["cat", "dog"]:

        files = collect(label)

        random.shuffle(files)

        n = len(files)

        train_end = int(0.8 * n)
        val_end = int(0.9 * n)

        train_files = files[:train_end]
        val_files = files[train_end:val_end]
        test_files = files[val_end:]

        print(f"\nProcessing {label}")
        print(f"Total images: {n}")
        print(
            f"Planned split -> "
            f"Train: {len(train_files)}, "
            f"Validation: {len(val_files)}, "
            f"Test: {len(test_files)}"
        )

        train_saved, train_skipped = save_group(
            train_files, label, "train"
        )

        val_saved, val_skipped = save_group(
            val_files, label, "val"
        )

        test_saved, test_skipped = save_group(
            test_files, label, "test"
        )

        print(
            f"Successfully saved -> "
            f"Train: {train_saved}, "
            f"Validation: {val_saved}, "
            f"Test: {test_saved}"
        )

        print(
            f"Skipped invalid images -> "
            f"{train_skipped + val_skipped + test_skipped}"
        )


if __name__ == "__main__":
    main()
