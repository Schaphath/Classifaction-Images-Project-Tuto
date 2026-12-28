"""Réglages communs du registre de modèles MLflow."""
import os
from pathlib import Path

import mlflow
from mlflow.exceptions import RestException

MODEL_NAME = "fruits-classifier"
CANDIDATE = "candidat"
PRODUCTION = "production"
MODEL_FILE = "Image_classify.keras"
MODEL_DIR = Path(os.getenv("MODEL_DIR", "Models_Save"))  # dossier lu par l'API

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))


def register_candidate(run):
    """Crée une version du modèle à partir d'un entraînement et la marque candidate."""
    client = mlflow.MlflowClient()
    try:
        client.create_registered_model(MODEL_NAME)
    except RestException as error:
        if error.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
    version = client.create_model_version(
        MODEL_NAME, source=f"{run.info.artifact_uri}/model", run_id=run.info.run_id).version
    client.set_registered_model_alias(MODEL_NAME, CANDIDATE, version)
    return version
