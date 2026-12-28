"""Entraînement et évaluation du modèle (utilisés par src/retrain.py)."""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

PARAMS = {
    "architecture": "MobileNetV2",
    "dropout": 0.3,
    "learning_rate": 1e-3,
    "batch_size": 32,
    "max_epochs": 100,
    "patience": 8,
    "seed": 42,
}


def train_model(train, validation, n_classes):
    """MobileNetV2 préentraîné sur ImageNet et figé ; seule la dernière couche apprend.

    Renvoie un modèle complet : pixels bruts en entrée, logits en sortie (l'API
    applique le softmax), et l'historique de l'entraînement.
    """
    tf.keras.utils.set_random_seed(PARAMS["seed"])
    x, y = train
    shape = x.shape[1:]
    extractor = tf.keras.Sequential([
        tf.keras.Input(shape),
        layers.Rescaling(1. / 127.5, offset=-1),  # pixels entre -1 et 1
        tf.keras.applications.MobileNetV2(
            input_shape=shape, include_top=False, weights="imagenet", pooling="avg"),
    ])
    extractor.trainable = False

    # Le réseau étant figé, ses sorties sont calculées une seule fois.
    # Chaque image d'entraînement est aussi utilisée en miroir.
    features = np.concatenate([
        extractor.predict(x, verbose=0), extractor.predict(x[:, :, ::-1], verbose=0)])
    head = tf.keras.Sequential([layers.Dropout(PARAMS["dropout"]), layers.Dense(n_classes)])
    head.compile(
        optimizer=tf.keras.optimizers.Adam(PARAMS["learning_rate"]),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    history = head.fit(
        features, np.concatenate([y, y]),
        validation_data=(extractor.predict(validation[0], verbose=0), validation[1]),
        epochs=PARAMS["max_epochs"], batch_size=PARAMS["batch_size"], verbose=2,
        callbacks=[tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=PARAMS["patience"], restore_best_weights=True)],
    ).history

    # Modèle non compilé : le fichier ne contient pas l'état de l'optimiseur
    model = tf.keras.Sequential([tf.keras.Input(shape), *extractor.layers, *head.layers])
    return model, history


def evaluate(model, x, y, classes):
    ranking = np.argsort(-model.predict(x, verbose=0), axis=1)
    correct = ranking == y[:, None]
    return {
        "test_accuracy": round(float(correct[:, 0].mean()), 4),
        "test_top3_accuracy": round(float(correct[:, :3].any(1).mean()), 4),
        "test_accuracy_by_class": {
            c: round(float(correct[y == i, 0].mean()), 2) for i, c in enumerate(classes)},
    }
