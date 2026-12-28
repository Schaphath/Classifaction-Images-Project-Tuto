import io
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from PIL import Image
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel

# 1. Configuration des chemins et variables globales
_HERE = Path(__file__).resolve().parent
MODEL_DIR = Path(os.getenv("MODEL_DIR", _HERE.parent / "Models_Save"))
MODEL_PATH = MODEL_DIR / "Image_classify.keras"
METADATA_PATH = MODEL_DIR / "metrics.json"  # version et scores, écrits par src/promote.py
RELOAD_INTERVAL = 30  # secondes entre deux recherches d'un nouveau modèle
MAX_FILE_SIZE = 10 * 1024 * 1024

IMG_HEIGHT = 180
IMG_WIDTH = 180

DATA_CAT = [
    "apple", "banana", "beetroot", "bell pepper", "cabbage",
    "capsicum", "carrot", "cauliflower", "chilli pepper", "corn",
    "cucumber", "eggplant", "garlic", "ginger", "grapes",
    "jalepeno", "kiwi", "lemon", "lettuce", "mango",
    "onion", "orange", "paprika", "pear", "peas",
    "pineapple", "pomegranate", "potato", "raddish", "soy beans",
    "spinach", "sweetcorn", "sweetpotato", "tomato", "turnip",
    "watermelon"
]

# 2. Métriques lues par Prometheus
REQUESTS = Counter("predict_requests_total", "Requêtes de prédiction", ["status"])
LATENCY = Histogram("predict_latency_seconds", "Durée des requêtes de prédiction")
PREDICTIONS = Counter("predictions_total", "Prédictions par classe", ["label"])
CONFIDENCE = Histogram("prediction_confidence", "Confiance de la classe prédite",
                       buckets=[i / 10 for i in range(1, 11)])
MODEL_INFO = Gauge("model_info", "Version du modèle en service", ["version"])
MODEL_ACCURACY = Gauge("model_test_accuracy", "Précision sur le test du modèle en service")
RELOAD_FAILED = Gauge("model_reload_failed", "1 si le dernier modèle publié n'a pas pu être chargé")
for status in ("200", "400", "500"):
    REQUESTS.labels(status)  # séries présentes dès le démarrage


# 3. Chargement du modèle, au démarrage puis à chaque nouvelle version publiée
logger = logging.getLogger("uvicorn.error")
model = None
model_version = None
loaded_stamp = None

def published_stamp():
    return METADATA_PATH.stat().st_mtime_ns if METADATA_PATH.exists() else None

def load_model():
    global model, model_version, loaded_stamp
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Le fichier du modèle est introuvable à l'emplacement : {MODEL_PATH}")

    stamp = published_stamp()
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8")) if stamp else {}
    new_model = tf.keras.models.load_model(str(MODEL_PATH))
    if new_model.output_shape[-1] != len(DATA_CAT):
        raise RuntimeError(f"Le modèle doit prédire {len(DATA_CAT)} classes")

    # Compilation du réseau, faite ici pour ne pas ralentir la première requête
    signature = [tf.TensorSpec((1, IMG_HEIGHT, IMG_WIDTH, 3), tf.float32)]
    compiled = tf.function(lambda batch: new_model(batch, training=False), input_signature=signature)
    compiled(tf.zeros(signature[0].shape))

    model, model_version, loaded_stamp = compiled, str(metadata.get("version", "inconnue")), stamp
    MODEL_INFO.clear()
    MODEL_INFO.labels(model_version).set(1)
    MODEL_ACCURACY.set(metadata.get("test_accuracy", float("nan")))
    logger.info("Modèle chargé, version %s", model_version)

def reload_if_published():
    if published_stamp() == loaded_stamp:
        return
    try:
        load_model()
        RELOAD_FAILED.set(0)
    except Exception:
        # Le modèle précédent reste en service
        RELOAD_FAILED.set(1)
        logger.exception("Nouveau modèle illisible, version %s conservée", model_version)

@asynccontextmanager
async def lifespan(app):
    load_model()
    stop = threading.Event()

    def watch():
        while not stop.wait(RELOAD_INTERVAL):
            reload_if_published()

    threading.Thread(target=watch, daemon=True).start()
    yield
    stop.set()


# 4. Initialisation de l'API FastAPI
app = FastAPI(
    title="Fruits & Vegetables Classification API",
    description="API de fruits et légumes",
    version="1.0.0",
    lifespan=lifespan
    )

@app.middleware("http")
async def observe_predictions(request: Request, call_next):
    """Compte et chronomètre les requêtes de prédiction."""
    if request.url.path != "/predict":
        return await call_next(request)
    start, status = time.perf_counter(), 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        REQUESTS.labels(str(status)).inc()
        LATENCY.observe(time.perf_counter() - start)


# 5. Schéma de réponse pour documenter proprement l'API
class PredictionDetail(BaseModel):
    label: str
    probability: float

class PredictResponse(BaseModel):
    prediction: str
    confidence: float
    top_3: List[PredictionDetail]


# 6. Points d'entrée pour la vérification de l'état de l'API et les métriques
@app.get("/", tags=["Health"])
def health_check():
    return {"status": "healthy", "model_loaded": model is not None, "model_version": model_version}

@app.get("/metrics", tags=["Health"])
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# 7. Point d'entrée principal : La prédiction d'image
@app.post("/predict", response_model=PredictResponse, tags=["Machine Learning"])
def predict(file: UploadFile = File(...)):
    # Vérification du format du fichier envoyé
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg", "image/webp", "image/bmp"]:
        raise HTTPException(status_code=400, detail="Format d'image non supporté. Fournir un fichier JPG, PNG, WEBP ou BMP.")

    if file.size > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="Image trop volumineuse (10 Mo maximum).")

    # Lire les octets du fichier et ouvrir l'image avec Pillow
    image_bytes = file.file.read()
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        # Pillow lève des erreurs de types variés selon le format et le défaut
        raise HTTPException(status_code=400, detail="Image illisible ou corrompue.")

    try:
        # Prétraitement de l'image (Strictement identique à l'entraînement)
        image_resized = image.resize((IMG_WIDTH, IMG_HEIGHT))
        img_array = tf.keras.utils.img_to_array(image_resized)
        
        # La normalisation des pixels est intégrée au modèle
        img_batch = tf.expand_dims(img_array, axis=0)  # Forme requise : (1, 180, 180, 3)

        # Inférence (Prédiction)
        predictions = model(img_batch)
        
        # Le modèle renvoie des scores bruts : softmax pour obtenir des probabilités
        score = tf.nn.softmax(predictions[0]).numpy()

        # Extraction des résultats majeurs
        best_idx = np.argmax(score)
        predicted_label = DATA_CAT[best_idx].capitalize()
        confidence = float(score[best_idx]) * 100

        # Top 3 des prédictions
        top3_indices = np.argsort(score)[::-1][:3]
        top_3_list = [
            PredictionDetail(label=DATA_CAT[idx].capitalize(), probability=round(float(score[idx]) * 100, 2))
            for idx in top3_indices
        ]

        PREDICTIONS.labels(DATA_CAT[best_idx]).inc()
        CONFIDENCE.observe(float(score[best_idx]))

        # Retourner la réponse structurée
        return PredictResponse(
            prediction=predicted_label,
            confidence=round(confidence, 2),
            top_3=top_3_list
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors du traitement de l'image : {str(e)}")
