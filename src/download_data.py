"""Télécharge le jeu d'images Kaggle (2,1 Go) dans Fruits_Vegetables/."""
import shutil
import tempfile
import urllib.request
import zipfile

from prepare_data import DATA_DIR

URL = "https://www.kaggle.com/api/v1/datasets/download/kritikseth/fruit-and-vegetable-image-recognition"


def download():
    if (DATA_DIR / "train").exists():
        print("Images déjà présentes, téléchargement ignoré")
        return
    print("Téléchargement des images (2,1 Go)...", flush=True)
    DATA_DIR.mkdir(exist_ok=True)
    # Extraction dans un dossier temporaire : un téléchargement interrompu ne
    # laisse pas de jeu de données incomplet.
    with tempfile.TemporaryDirectory(dir=DATA_DIR) as tmp:
        with urllib.request.urlopen(URL, timeout=60) as response, open(f"{tmp}/data.zip", "wb") as f:
            shutil.copyfileobj(response, f, 1024 * 1024)
        with zipfile.ZipFile(f"{tmp}/data.zip") as archive:
            archive.extractall(f"{tmp}/images")
        for split in ("validation", "test", "train"):  # train en dernier : il marque la fin
            shutil.move(f"{tmp}/images/{split}", DATA_DIR / split)


if __name__ == "__main__":
    download()
