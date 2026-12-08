import random
import shutil
from pathlib import Path

SRC = Path("/Users/rahulchauhan/Desktop/Forest Fire Dataset")
OUT = Path("data")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def images_in(folder):
    return sorted(p for p in folder.rglob("*")
                  if p.suffix.lower() in IMG_EXT and not p.name.startswith("."))


def label_for(folder_name):
    return "no_fire" if "no" in folder_name.lower() else "fire"


def class_folders(split_dir):
    return sorted(d for d in split_dir.iterdir()
                  if d.is_dir() and not d.name.startswith("."))


def copy_files(files, dest, prefix):
    dest.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(files):
        shutil.copy(f, dest / f"{prefix}_{i:05d}{f.suffix.lower()}")


def main():
    train_dir, test_dir = SRC / "Training", SRC / "Testing"
    if not train_dir.exists() or not test_dir.exists():
        raise SystemExit("ERROR: Training / Testing folders not found inside the dataset")
    if (OUT / "train").exists():
        raise SystemExit("ERROR: data/train already exists. Delete the contents of data and rerun.")

    for split_dir in (train_dir, test_dir):
        folders = class_folders(split_dir)
        print(f"{split_dir.name}: class folders ->", [d.name for d in folders])
        if len(folders) != 2:
            raise SystemExit("ERROR: expected exactly 2 class folders. Send me this output.")
        if {label_for(d.name) for d in folders} != {"fire", "no_fire"}:
            raise SystemExit("ERROR: could not tell fire from no_fire. Send me this output.")

    rng = random.Random(42)
    for d in class_folders(train_dir):
        label = label_for(d.name)
        files = images_in(d)
        rng.shuffle(files)
        n_val = int(len(files) * 0.15)
        copy_files(files[:n_val], OUT / "val" / label, label)
        copy_files(files[n_val:], OUT / "train" / label, label)
        print(f"  {d.name} -> {label}: train {len(files) - n_val}, val {n_val}")

    for d in class_folders(test_dir):
        label = label_for(d.name)
        files = images_in(d)
        copy_files(files, OUT / "test" / label, label)
        print(f"  {d.name} -> {label}: test {len(files)}")

    print("Done. Check the data folder.")


main()