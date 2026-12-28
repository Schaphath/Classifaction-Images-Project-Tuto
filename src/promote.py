"""Met en production une version du modèle, après validation par une personne.

    docker compose run --rm trainer src/promote.py --approved-by "Nom"
    docker compose run --rm trainer src/promote.py --approved-by "Nom" --version 1

Sans --version, la version candidate est utilisée. Avec --version, on peut revenir
à une version antérieure. L'API charge le nouveau modèle en moins d'une minute.
"""
import argparse
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import mlflow

from registry import CANDIDATE, MODEL_DIR, MODEL_FILE, MODEL_NAME, PRODUCTION


def publish(model_path, metadata, target=MODEL_DIR):
    """Remplace les fichiers lus par l'API, sans état intermédiaire illisible.

    metrics.json est écrit en dernier : c'est lui qui déclenche le rechargement.
    """
    target.mkdir(exist_ok=True)
    new_model, new_metadata = target / "model.tmp", target / "metadata.tmp"
    shutil.copyfile(model_path, new_model)
    new_metadata.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(new_model, target / MODEL_FILE)
    os.replace(new_metadata, target / "metrics.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--approved-by", required=True, help="personne qui valide la mise en production")
    parser.add_argument("--version", help="version à publier (par défaut : la candidate)")
    args = parser.parse_args()

    client = mlflow.MlflowClient()
    try:
        version = (client.get_model_version(MODEL_NAME, args.version) if args.version
                   else client.get_model_version_by_alias(MODEL_NAME, CANDIDATE))
    except mlflow.MlflowException as error:
        raise SystemExit(f"Version introuvable dans MLflow : {error.message}")

    with tempfile.TemporaryDirectory() as tmp:
        files = Path(mlflow.artifacts.download_artifacts(run_id=version.run_id, dst_path=tmp))
        metrics = json.loads((files / "metrics.json").read_text(encoding="utf-8"))
        approval = {
            "approved_by": args.approved_by,
            "approved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        publish(files / "model" / MODEL_FILE, {"version": version.version, **approval, **metrics})

    for key, value in approval.items():
        client.set_model_version_tag(MODEL_NAME, version.version, key, value)
    client.set_registered_model_alias(MODEL_NAME, PRODUCTION, version.version)
    print(f"Version {version.version} en production (test : {metrics['test_accuracy']:.1%})")


if __name__ == "__main__":
    main()
