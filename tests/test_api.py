import io
import json
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from prometheus_client import REGISTRY

import api


class FakeModel:
    """Remplace le vrai modèle : garde l'entrée reçue et prédit toujours « kiwi »."""

    def __call__(self, batch):
        self.batch = np.asarray(batch)
        logits = np.zeros((1, len(api.DATA_CAT)), dtype="float32")
        logits[0, api.DATA_CAT.index("kiwi")] = 5
        logits[0, api.DATA_CAT.index("lemon")] = 3
        return logits


@pytest.fixture
def model(monkeypatch):
    fake = FakeModel()
    monkeypatch.setattr(api, "model", fake)
    monkeypatch.setattr(api, "model_version", "1")
    return fake


@pytest.fixture
def client(model):
    return TestClient(api.app)  # sans « with » : le vrai modèle n'est pas chargé


def image_bytes(fmt="PNG", mode="RGB"):
    rng = np.random.default_rng(0)
    image = Image.fromarray(rng.integers(0, 256, (300, 200, 3), dtype="uint8"))
    buffer = io.BytesIO()
    image.convert(mode).save(buffer, fmt)
    return buffer.getvalue()


def send(client, content, content_type="image/png"):
    return client.post("/predict", files={"file": ("image", content, content_type)})


def test_health(client):
    assert client.get("/").json() == {
        "status": "healthy", "model_loaded": True, "model_version": "1"}


def test_prediction(client):
    response = send(client, image_bytes())
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] == "Kiwi"
    assert [p["label"] for p in body["top_3"]][:2] == ["Kiwi", "Lemon"]
    assert len(body["top_3"]) == 3
    # softmax de [5, 3, 0 x 34]
    expected = 100 * np.exp(5) / (np.exp(5) + np.exp(3) + 34)
    assert body["confidence"] == pytest.approx(expected, abs=0.01)


@pytest.mark.parametrize("fmt, mode", [
    ("JPEG", "RGB"), ("PNG", "RGBA"), ("PNG", "L"), ("WEBP", "RGB"), ("BMP", "RGB")])
def test_accepted_formats(client, model, fmt, mode):
    response = send(client, image_bytes(fmt, mode), f"image/{fmt.lower()}")
    assert response.status_code == 200
    assert model.batch.shape == (1, 180, 180, 3)


def test_unsupported_type(client):
    assert send(client, b"bonjour", "text/plain").status_code == 400


@pytest.mark.parametrize("content", [
    b"", b"pas une image", image_bytes("PNG")[:2000], image_bytes("JPEG")[:2000]],
    ids=["vide", "texte", "png tronqué", "jpeg tronqué"])
def test_corrupted_image(client, content):
    assert send(client, content).status_code == 400


def test_file_too_large(client, monkeypatch):
    monkeypatch.setattr(api, "MAX_FILE_SIZE", 100)
    assert send(client, image_bytes()).status_code == 413


def test_model_failure_is_a_server_error(client, monkeypatch):
    def broken(*args, **kwargs):
        raise ValueError("panne")
    monkeypatch.setattr(api, "model", broken)
    assert send(client, image_bytes()).status_code == 500


def test_missing_model_stops_startup(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "MODEL_PATH", tmp_path / "absent.keras")
    with pytest.raises(RuntimeError, match="introuvable"):
        with TestClient(api.app):
            pass


def test_same_preprocessing_as_training(client, model, tmp_path):
    """L'API doit donner au modèle les mêmes pixels que l'entraînement."""
    from prepare_data import load

    path = tmp_path / "image.png"
    path.write_bytes(image_bytes())
    send(client, path.read_bytes())
    np.testing.assert_array_equal(model.batch[0], load(path))


def metric(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0


def test_metrics(client):
    def values():
        return [metric("predict_requests_total", status="200"),
                metric("predict_requests_total", status="400"),
                metric("predictions_total", label="kiwi"),
                metric("prediction_confidence_count"),
                metric("predict_latency_seconds_count")]

    before = values()
    send(client, image_bytes())
    send(client, b"pas une image")
    assert np.subtract(values(), before).tolist() == [1, 1, 1, 1, 2]
    assert "predict_requests_total" in client.get("/metrics").text


class PublishedModel:
    """Modèle lu sur le disque, avant sa compilation par l'API."""

    output_shape = (None, len(api.DATA_CAT))

    def __call__(self, batch, training):
        assert training is False
        return api.tf.zeros((1, len(api.DATA_CAT)))


@pytest.fixture
def published(monkeypatch, tmp_path):
    """Dossier de modèles dont on publie les versions une à une."""
    monkeypatch.setattr(api, "MODEL_PATH", tmp_path / "Image_classify.keras")
    monkeypatch.setattr(api, "METADATA_PATH", tmp_path / "metrics.json")
    for name in ("model", "model_version", "loaded_stamp"):
        monkeypatch.setattr(api, name, None)
    loads = []

    def publish(version, model):
        def fake_load(path):
            loads.append(version)
            if isinstance(model, Exception):
                raise model
            return model
        monkeypatch.setattr(api.tf.keras.models, "load_model", fake_load)
        api.MODEL_PATH.touch()
        api.METADATA_PATH.write_text(json.dumps({"version": version, "test_accuracy": 0.8}))
        os.utime(api.METADATA_PATH, ns=(version, version))
    publish.loads = loads
    return publish


def test_new_version_is_reloaded_once(published):
    for version in (1, 2):
        published(version, PublishedModel())
        api.reload_if_published()
        api.reload_if_published()
    assert published.loads == [1, 2]
    assert api.model_version == "2"
    assert hasattr(api.model, "get_concrete_function")  # réseau compilé, sinon très lent
    assert metric("model_info", version="2") == 1
    assert metric("model_info", version="1") == 0


def test_unreadable_version_keeps_previous_model(published):
    published(1, PublishedModel())
    api.reload_if_published()
    working = api.model
    published(2, ValueError("fichier illisible"))
    api.reload_if_published()
    assert api.model is working
    assert api.model_version == "1"
    assert metric("model_reload_failed") == 1
    published(3, PublishedModel())
    api.reload_if_published()
    assert api.model_version == "3"
    assert metric("model_reload_failed") == 0
