# Etape 1 : Construction et installation des dépendances 
FROM python:3.11-slim AS builder

WORKDIR /install

# Dépendances système nécessaires 
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copie du fichier des dépendances spécifique à l'API
COPY Api/requirements.txt ./requirements.txt

# Installation des packages
RUN pip install --upgrade pip && \
    pip install --prefix=/install/packages --no-cache-dir -r requirements.txt


# Etape 2 : Image finale 
FROM python:3.11-slim AS runtime

# Création d'un utilisateur non-root pour exécuter l'API
RUN groupadd -r apiuser && useradd -r -g apiuser apiuser

WORKDIR /app

# Dépendances système minimales pour l'exécution et le healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Packages Python pré-installés depuis le builder
COPY --from=builder /install/packages /usr/local

# Copie du code de l'API. Le modèle n'est pas dans l'image : il est monté
# dans /app/Models_Save (voir docker-compose.yml)
COPY Api/api.py .

# Sécurisation des permissions pour l'utilisateur non-root
RUN chown -R apiuser:apiuser /app

USER apiuser

# Variables d'environnement pour optimiser Python et TensorFlow sur CPU
ENV MODEL_DIR=/app/Models_Save \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    TF_ENABLE_ONEDNN_OPTS=1

# Port d'éccoute 
EXPOSE 8000

# Vérification de l'état de l'API 
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 \
    CMD curl -f http://localhost:8000/ || exit 1

# Lancer API
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]


# Etape 3 : image d'entraînement, avec les mêmes versions de librairies que l'API
FROM runtime AS trainer

USER root
WORKDIR /work

COPY src/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ ./src/

ENV MODEL_DIR=/work/Models_Save
HEALTHCHECK NONE
ENTRYPOINT ["python"]
CMD ["src/retrain.py"]

