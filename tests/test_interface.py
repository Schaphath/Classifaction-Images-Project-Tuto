import io
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests
import streamlit as st
from PIL import Image
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parent.parent / "Interface" / "app.py")
RESULT = {
    "prediction": "Kiwi", "confidence": 90.5,
    "top_3": [{"label": "Kiwi", "probability": 90.5},
              {"label": "Lemon", "probability": 8.0},
              {"label": "Pear", "probability": 1.5}],
}


@pytest.fixture
def upload(monkeypatch):
    """Simule le dépôt d'une image dans l'interface."""
    buffer = io.BytesIO()
    Image.new("RGB", (50, 50), "green").save(buffer, "PNG")
    file = io.BytesIO(buffer.getvalue())
    file.name, file.type = "kiwi.png", "image/png"
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: file)
    return file


def run_app():
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    return app


def test_home_page():
    assert "Téléchargez une image" in run_app().info[0].value


def test_shows_api_result(upload, monkeypatch):
    post = Mock(return_value=Mock(json=lambda: RESULT))
    monkeypatch.setattr(requests, "post", post)
    app = run_app()
    assert [m.value for m in app.metric] == ["Kiwi", "90.5 %"]
    assert post.call_args.kwargs["files"]["file"] == ("kiwi.png", upload.getvalue(), "image/png")


def test_api_unreachable(upload, monkeypatch):
    monkeypatch.setattr(requests, "post", Mock(side_effect=requests.ConnectionError))
    app = run_app()
    assert "injoignable" in app.error[0].value
    assert not app.metric


def test_api_error(upload, monkeypatch):
    response = requests.Response()
    response.status_code = 500
    monkeypatch.setattr(requests, "post", Mock(return_value=response))
    assert "500" in run_app().error[0].value
