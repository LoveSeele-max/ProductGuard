#!/usr/bin/env bash
# Opt in at shell launch, with an additional per-request checkbox.
set -euo pipefail
cd "$(dirname "$0")/.."
export PG_IDLE_CONTAINER_ID="$(sudo -n docker inspect -f '{{.Id}}' qwen3.8-27b-fp8-vllm)"
[[ "$PG_IDLE_CONTAINER_ID" =~ ^[0-9a-f]{64}$ ]]
exec bash app/start.sh
