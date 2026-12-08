"""Build data/{train,val,test}/{fire,no_fire} from ANY dataset folder layout."""
import argparse
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
NO_FIRE_HINT = re.compile(r"(^|[^a-z])(no|non|not|without|normal|safe|neutral)[^a-z]*fire|nofire|no_fire|nonfire", re.I)


def label_for(path: Path, root: Path):
    parts = [p.lower() for p in path.relative_to(root).parts[:-1]]
    for part in reversed(parts):
        if NO_FIRE_HINT.search(part) or part in {"normal", "non fire", "nofire"}:
            return "no_fire"
        if "fire" in part or "smoke" in part:
            return "fire"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--out", default="data")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root, out = Path(args.dataset), Path(args.out)
    if not root.exists():
        raise SystemExit(f"Dataset folder not found: {root.resolve()}")

    by_label, unknown = defaultdict(list), []
    for f in root.rglob("*"):
        if f.is_file() and f.suffix.lower() in IMG_EXT:
            lab = label_for(f, root)
            (by_label[lab] if lab else unknown).append(f)

    print("Found:", {k: len(v) for k, v in by_label.items()}, "| unlabelled:", len(unknown))
    if set(by_label) != {"fire", "no_fire"}:
        folders = sorted({str(p.parent.relative_to(root)) for p in root.rglob("*") if p.suffix.lower() in IMG_EXT})
        raise SystemExit("Could not find both classes. Image folders seen:\n  " + "\n  ".join(folders[:20]))

    if out.exists():
        shutil.rmtree(out)
    rng = random.Random(args.seed)
    totals = Counter()
    for label, files in by_label.items():
        rng.shuffle(files)
        n = len(files)
        n_test, n_val = int(n * args.test), int(n * args.val)
        splits = {"test": files[:n_test], "val": files[n_test:n_test + n_val], "train": files[n_test + n_val:]}
        for split, items in splits.items():
            dest = out / split / label
            dest.mkdir(parents=True, exist_ok=True)
            for i, f in enumerate(items):
                shutil.copy2(f, dest / f"{i:06d}{f.suffix.lower()}")
            totals[(split, label)] = len(items)

    for split in ("train", "val", "test"):
        print(f"{split:5s} fire={totals[(split, 'fire')]:5d}  no_fire={totals[(split, 'no_fire')]:5d}")
    print("Done. Now run: python train.py --data", out)


if __name__ == "__main__":
    main()
