"""Réentraîne le modèle et propose une version candidate.

Lancé par une personne : docker compose run --rm trainer

Étapes : données, entraînement, évaluation, comparaison avec le modèle en service,
enregistrement dans MLflow. Rien n'est mis en production ici : une personne doit
valider la version candidate avec src/promote.py.
"""
import hashlib
import tempfile
from pathlib import Path

import mlflow
import numpy as np
import tensorflow as tf

from download_data import download
from prepare_data import OUTPUT, prepare
from registry import MODEL_DIR, MODEL_FILE, MODEL_NAME, register_candidate
from train import PARAMS, evaluate, train_model

MIN_ACCURACY = 0.75  # exigée même en l'absence de modèle en service


def is_acceptable(candidate, in_service):
    """Le candidat atteint-il le minimum, sans faire moins bien que l'existant ?"""
    return candidate >= max(MIN_ACCURACY, in_service or 0)


def main():
    download()
    prepare()
    data = np.load(OUTPUT)
    classes = [str(c) for c in data["classes"]]
    test = data["x_test"], data["y_test"]

    mlflow.set_experiment(MODEL_NAME)
    with mlflow.start_run() as run, tempfile.TemporaryDirectory() as tmp:
        mlflow.log_params({
            **PARAMS,
            "data_sha256": hashlib.sha256(OUTPUT.read_bytes()).hexdigest()[:16],
            **{f"images_{s}": len(data[f"y_{s}"]) for s in ("train", "validation", "test")},
        })
        model, history = train_model(
            (data["x_train"], data["y_train"]),
            (data["x_validation"], data["y_validation"]), len(classes))
        for name, values in history.items():
            for epoch, value in enumerate(values, start=1):
                mlflow.log_metric(name, value, step=epoch)

        # Évaluation du fichier enregistré, celui que l'API chargera
        path = Path(tmp) / MODEL_FILE
        model.save(path)
        best = int(np.argmin(history["val_loss"]))
        metrics = {
            "validation_accuracy": round(history["val_accuracy"][best], 4),
            **evaluate(tf.keras.models.load_model(path), *test, classes),
        }
        # Le modèle en service est réévalué sur les mêmes images de test
        in_service = None
        if (MODEL_DIR / MODEL_FILE).exists():
            current = tf.keras.models.load_model(MODEL_DIR / MODEL_FILE)
            in_service = evaluate(current, *test, classes)["test_accuracy"]
            mlflow.log_metric("in_service_test_accuracy", in_service)

        mlflow.log_metrics({k: v for k, v in metrics.items() if not isinstance(v, dict)})
        mlflow.log_dict(metrics, "metrics.json")
        mlflow.log_artifact(str(path), "model")
        accepted = is_acceptable(metrics["test_accuracy"], in_service)
        mlflow.set_tag("decision", "candidat" if accepted else "rejeté")

    print(f"\nPrécision sur le test : {metrics['test_accuracy']:.1%} "
          f"(en service : {'aucun modèle' if in_service is None else f'{in_service:.1%}'})")
    if not accepted:
        print("Modèle rejeté : il n'est pas meilleur, rien ne change en production.")
        return
    version = register_candidate(run)
    print(f"Version {version} candidate. Pour la mettre en production après examen :\n"
          '  docker compose run --rm trainer src/promote.py --approved-by "Votre nom"')


if __name__ == "__main__":
    main()
