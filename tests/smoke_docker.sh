#!/usr/bin/env bash
# Démarre l'application et le monitoring, puis vérifie qu'ils fonctionnent ensemble.
# Sans modèle dans Models_Save/ (cas de la CI), un modèle non entraîné est créé.
set -euo pipefail
export MSYS_NO_PATHCONV=1  # Git Bash sous Windows

mkdir -p Models_Save
if [ ! -f Models_Save/Image_classify.keras ]; then
  docker run --rm -i --user root --entrypoint python \
    -v "$(pwd -W 2>/dev/null || pwd)/Models_Save:/out" fruits_classifier_api:v1.0 - <<'PY'
import tensorflow as tf
layers = tf.keras.layers
tf.keras.Sequential([
    tf.keras.Input((180, 180, 3)), layers.Rescaling(1 / 255),
    layers.GlobalAveragePooling2D(), layers.Dense(36),
]).save("/out/Image_classify.keras")
PY
fi

docker compose up -d --no-build --wait --wait-timeout 420
curl -fsS http://127.0.0.1:8000/
curl -fsS -F "file=@Banana.jpg;type=image/jpeg" http://127.0.0.1:8000/predict | grep '"top_3"'
# L'interface joint bien l'API par le réseau Docker
docker compose exec -T streamlit python -c \
  "import os, requests; requests.get(os.environ['API_URL'].replace('/predict', '/'), timeout=30).raise_for_status()"

# Prometheus lit la prédiction, a chargé les alertes et connaît Alertmanager
wait_for() {  # wait_for <description> <texte attendu> <arguments de curl...>
  local label=$1 expected=$2; shift 2
  for _ in $(seq 30); do
    if curl -fsS "$@" 2>/dev/null | grep -q "$expected"; then echo "OK : $label"; return; fi
    sleep 3
  done
  echo "ÉCHEC : $label"; return 1
}
wait_for "métriques collectées" '"value":\[[^]]*"[1-9]' -G http://127.0.0.1:9090/api/v1/query \
  --data-urlencode 'query=sum(predictions_total)'
wait_for "alertes chargées" ConfianceFaible http://127.0.0.1:9090/api/v1/rules
wait_for "Alertmanager relié" alertmanager:9093 http://127.0.0.1:9090/api/v1/alertmanagers
wait_for "tableau de bord Grafana" '"uid":"fruits"' \
  -u "admin:${GRAFANA_PASSWORD:-admin}" http://127.0.0.1:3000/api/search
wait_for "MLflow" OK http://127.0.0.1:5000/health
echo "Test Docker réussi"
