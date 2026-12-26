"""Entraîne un modèle, l'évalue sur le test et le met en service s'il est meilleur.

Utilisation (après src/prepare_data.py) :
    python src/train.py                réseau préentraîné MobileNetV2
    python src/train.py --model cnn    réseau du notebook

Les mesures sont écrites dans Models_Save/metrics_<modèle>.json. Le modèle utilisé
par l'API (Image_classify.keras, metrics.json) n'est remplacé que si la précision
de validation est au moins égale à celle du modèle en place.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

DATA = Path("Fruits_Vegetables/prepared.npz")
MODEL_DIR = Path("Models_Save")
SEED = 42
BATCH_SIZE = 32


def fit(model, train, validation, epochs, patience, learning_rate=1e-3):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    return model.fit(
        *train, validation_data=validation, epochs=epochs, batch_size=BATCH_SIZE, verbose=2,
        callbacks=[tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True)],
    ).history


def train_cnn(train, validation, n_classes):
    """Réseau du notebook, entraîné de zéro."""
    model = tf.keras.Sequential([
        layers.Rescaling(1. / 255),
        layers.Conv2D(16, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.Flatten(),
        layers.Dropout(0.2),
        layers.Dense(128, activation="relu"),
        layers.Dense(n_classes),
    ])
    history = fit(model, train, validation, epochs=25, patience=5)
    return model.layers, history


def train_mobilenet(train, validation, n_classes):
    """MobileNetV2 préentraîné sur ImageNet et figé ; seule la dernière couche apprend."""
    shape = train[0].shape[1:]
    extractor = tf.keras.Sequential([
        tf.keras.Input(shape),
        layers.Rescaling(1. / 127.5, offset=-1),  # pixels entre -1 et 1
        tf.keras.applications.MobileNetV2(
            input_shape=shape, include_top=False, weights="imagenet", pooling="avg"),
    ])
    extractor.trainable = False

    # Le réseau étant figé, ses sorties sont calculées une seule fois.
    # Chaque image d'entraînement est aussi utilisée en miroir.
    x, y = train
    features = np.concatenate([
        extractor.predict(x, verbose=0), extractor.predict(x[:, :, ::-1], verbose=0)])
    head = tf.keras.Sequential([layers.Dropout(0.3), layers.Dense(n_classes)])
    history = fit(
        head, (features, np.concatenate([y, y])),
        (extractor.predict(validation[0], verbose=0), validation[1]),
        epochs=100, patience=8)
    return [*extractor.layers, *head.layers], history


MODELS = {"cnn": train_cnn, "mobilenet": train_mobilenet}


def evaluate(model, x, y, classes):
    ranking = np.argsort(-model.predict(x, batch_size=BATCH_SIZE, verbose=0), axis=1)
    correct = ranking == y[:, None]
    return {
        "test_accuracy": round(float(correct[:, 0].mean()), 4),
        "test_top3_accuracy": round(float(correct[:, :3].any(1).mean()), 4),
        "test_accuracy_by_class": {
            c: round(float(correct[y == i, 0].mean()), 2) for i, c in enumerate(classes)},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, default="mobilenet")
    name = parser.parse_args().model

    tf.keras.utils.set_random_seed(SEED)
    d = np.load(DATA)
    classes = [str(c) for c in d["classes"]]
    train = d["x_train"], d["y_train"]
    validation = d["x_validation"], d["y_validation"]

    trained_layers, history = MODELS[name](train, validation, len(classes))
    # Modèle complet et non compilé : pixels bruts en entrée, logits en sortie
    # (l'API applique le softmax), sans l'état de l'optimiseur.
    model = tf.keras.Sequential([tf.keras.Input(train[0].shape[1:]), *trained_layers])

    best = int(np.argmin(history["val_loss"]))
    metrics = {
        "model": name,
        "epochs": len(history["loss"]),
        "best_epoch": best + 1,
        "train_accuracy": round(history["accuracy"][best], 4),
        "validation_accuracy": round(history["val_accuracy"][best], 4),
        **evaluate(model, d["x_test"], d["y_test"], classes),
    }
    report = json.dumps(metrics, indent=2)
    print(report)

    MODEL_DIR.mkdir(exist_ok=True)
    (MODEL_DIR / f"metrics_{name}.json").write_text(report, encoding="utf-8")
    current = MODEL_DIR / "metrics.json"
    if current.exists():
        in_service = json.loads(current.read_text(encoding="utf-8"))["validation_accuracy"]
        if metrics["validation_accuracy"] < in_service:
            print(f"Modèle en place conservé (validation : {in_service})")
            return
    model.save(MODEL_DIR / "Image_classify.keras")
    current.write_text(report, encoding="utf-8")
    print("Nouveau modèle mis en service")


if __name__ == "__main__":
    main()
