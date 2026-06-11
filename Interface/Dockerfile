# Etape 1 : installation des dépendances Python
FROM python:3.11-slim AS builder

WORKDIR /install

# Dépendances système nécessaires
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copie et installation des dépendances
COPY requirements.txt .

RUN pip install --upgrade pip && \
    pip install --prefix=/install/packages --no-cache-dir -r requirements.txt

# Etape 2 : image finale 
FROM python:3.11-slim AS runtime

# Utilisateur non-root
RUN groupadd -r appuser && useradd -r -g appuser appuser

WORKDIR /app

# Dépendances runtime 
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Copie des packages Python depuis le builder
COPY --from=builder /install/packages /usr/local

# Copie du code de l'application
COPY app.py .

# Configuration Streamlit pour la production
RUN mkdir -p /home/appuser/.streamlit && chown -R appuser:appuser /home/appuser

# Copie de la configuration 
COPY streamlit-config.toml /home/appuser/.streamlit/config.toml

# Donner la propriété du dossier /app à l'utilisateur non-root
RUN chown -R appuser:appuser /app

USER appuser

# Variables d'environnement standard pour Python
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

EXPOSE 8501

# Healthcheck sur l'endpoint Streamlit
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Lancement de l'application
CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]