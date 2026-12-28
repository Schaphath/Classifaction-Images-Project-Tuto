#!/usr/bin/env bash
# Vérifie les configurations de Prometheus et d'Alertmanager, et teste les alertes.
set -euo pipefail
export MSYS_NO_PATHCONV=1
dir="$(pwd -W 2>/dev/null || pwd)/monitoring"

docker run --rm --entrypoint sh -v "$dir/prometheus:/etc/prometheus:ro" -w /etc/prometheus \
  prom/prometheus:v3.17.0 -c "promtool check config prometheus.yml && promtool test rules alerts_test.yml"
docker run --rm --entrypoint amtool -v "$dir/alertmanager:/etc/alertmanager:ro" \
  prom/alertmanager:v0.35.1 check-config /etc/alertmanager/alertmanager.yml
