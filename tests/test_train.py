import json

import numpy as np
import pytest

from promote import publish
from retrain import MIN_ACCURACY, is_acceptable
from train import evaluate


def test_evaluate():
    class Model:
        def predict(self, x, **kwargs):
            return np.array([[9, 5, 4, 0]] * 4)

    result = evaluate(Model(), None, np.array([0, 1, 2, 3]), ["a", "b", "c", "d"])
    assert result["test_accuracy"] == 0.25
    assert result["test_top3_accuracy"] == 0.75
    assert result["test_accuracy_by_class"] == {"a": 1, "b": 0, "c": 0, "d": 0}


@pytest.mark.parametrize("candidate, in_service, expected", [
    (0.86, None, True),
    (MIN_ACCURACY - 0.01, None, False),  # trop faible, même sans modèle en service
    (0.86, 0.86, True),
    (0.85, 0.86, False),
    (MIN_ACCURACY - 0.01, 0.5, False),
])
def test_candidate_decision(candidate, in_service, expected):
    assert is_acceptable(candidate, in_service) is expected


def test_publish_replaces_model_and_version(tmp_path):
    target = tmp_path / "Models_Save"
    for version in ("1", "2"):
        source = tmp_path / f"v{version}.keras"
        source.write_text(f"modèle {version}")
        publish(source, {"version": version}, target)
        assert (target / "Image_classify.keras").read_text() == f"modèle {version}"
        assert json.loads((target / "metrics.json").read_text())["version"] == version
    assert len(list(target.iterdir())) == 2  # aucun fichier temporaire oublié
