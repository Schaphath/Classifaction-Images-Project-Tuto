"""Prépare les images de Fruits_Vegetables/ pour l'entraînement.

- applique le même prétraitement que Api/api.py (Pillow, RGB, 180 x 180) ;
- retire de train les images présentes en validation ou en test (dans le jeu
  Kaggle, presque toutes le sont) et les répétitions ;
- garde le test d'origine et tire une nouvelle validation dans train, car la
  validation d'origine est contenue dans le test ;
- écrit le résultat dans Fruits_Vegetables/prepared.npz.

Appelé par src/retrain.py ; utilisable seul : python src/prepare_data.py
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

DATA_DIR = Path("Fruits_Vegetables")
OUTPUT = DATA_DIR / "prepared.npz"
SPLITS = ("train", "validation", "test")
IMG_SIZE = 180
HASH_SIZE = 16
MAX_DISTANCE = 10  # bits différents (sur 256) tolérés entre deux doublons
VALIDATION_PART = 0.1
SEED = 42


def load(path):
    """Image prétraitée exactement comme dans l'API."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((IMG_SIZE, IMG_SIZE)))


def fingerprint(image):
    """Empreinte visuelle (dHash) de 256 bits."""
    small = Image.fromarray(image).convert("L").resize((HASH_SIZE + 1, HASH_SIZE))
    gray = np.asarray(small, dtype=int)
    return (gray[:, 1:] > gray[:, :-1]).ravel().astype(np.int32)


def close_pairs(a, b):
    """Matrice booléenne : a[i] et b[j] sont-elles la même image ?"""
    return a.sum(1)[:, None] + b.sum(1)[None] - 2 * a @ b.T <= MAX_DISTANCE


def clean_split(x, y):
    """Construit des jeux train / validation / test sans image commune."""
    h = {s: np.stack([fingerprint(i) for i in x[s]]) for s in SPLITS}
    leaked = close_pairs(h["train"], np.concatenate([h["validation"], h["test"]])).any(1)
    repeated = np.tril(close_pairs(h["train"], h["train"]), -1).any(1)
    print(f"test présentes en train : {close_pairs(h['test'], h['train']).any(1).sum()} / {len(y['test'])}")
    print(f"retirées de train : {leaked.sum()} fuites, {(repeated & ~leaked).sum()} répétitions")

    keep = np.flatnonzero(~leaked & ~repeated)
    rng = np.random.default_rng(SEED)
    val = []
    for c in np.unique(y["train"]):
        idx = rng.permutation(keep[y["train"][keep] == c])
        val.extend(idx[:max(1, round(len(idx) * VALIDATION_PART))])
    train = np.setdiff1d(keep, val)
    val = np.sort(val)
    return {
        "x_train": x["train"][train], "y_train": y["train"][train],
        "x_validation": x["train"][val], "y_validation": y["train"][val],
        "x_test": x["test"], "y_test": y["test"],
    }


def prepare():
    classes = sorted(p.name for p in (DATA_DIR / "train").iterdir() if p.is_dir())
    x, y = {}, {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for split in SPLITS:
            found = sorted(p.name for p in (DATA_DIR / split).iterdir() if p.is_dir())
            if found != classes:
                raise SystemExit(f"Classes différentes dans {split}")
            files = [(p, i) for i, c in enumerate(classes)
                     for p in sorted((DATA_DIR / split / c).iterdir()) if p.is_file()]
            x[split] = np.stack(list(pool.map(load, [p for p, _ in files], chunksize=16)))
            y[split] = np.array([i for _, i in files])
            print(f"{split} : {len(files)} images", flush=True)

    data = clean_split(x, y)
    for split in SPLITS:
        print(f"{split} final : {len(data[f'y_{split}'])} images")
    np.savez(OUTPUT, classes=np.array(classes), **data)


if __name__ == "__main__":
    prepare()
