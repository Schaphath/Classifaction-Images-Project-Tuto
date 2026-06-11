# Etape 1 : Construction et installation des dépendances 
FROM python:3.11-slim AS builder

WORKDIR /install

# Dépendances système nécessaires 
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copie du fichier des dépendances spécifique à l'API
COPY requirements.txt .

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

# Copie du code de l'API et du dossier contenant le modèle
COPY api.py .
COPY Models_Save/ ./models_save/

# Sécurisation des permissions pour l'utilisateur non-root
RUN chown -R apiuser:apiuser /app

USER apiuser

# Variables d'environnement pour optimiser Python et TensorFlow sur CPU
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    TF_ENABLE_ONEDNN_OPTS=1

# Port d'éccoute 
EXPOSE 8000

# Vérification de l'état de l'API 
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/ || exit 1

# Lancer API
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]

