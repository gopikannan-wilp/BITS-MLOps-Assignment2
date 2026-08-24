#!/usr/bin/env bash
set -euo pipefail
BASE_URL=${BASE_URL:-http://localhost:8000}

HEALTH=$(curl -fsS "$BASE_URL/health")
echo "$HEALTH"
python -c 'import json,sys; d=json.loads(sys.argv[1]); assert d["status"]=="ok" and d["model_loaded"] is True' "$HEALTH"

TEST_IMAGE=${TEST_IMAGE:-/tmp/mlops_smoke.jpg}
if [ ! -f "$TEST_IMAGE" ]; then
  python - "$TEST_IMAGE" <<'PY'
from PIL import Image
import sys
Image.new("RGB", (224,224), (128,128,128)).save(sys.argv[1])
PY
fi

PRED=$(curl -fsS -X POST "$BASE_URL/predict" -F "file=@${TEST_IMAGE}")
echo "$PRED"
python -c 'import json,sys; d=json.loads(sys.argv[1]); assert d["label"] in ("cat","dog"); assert set(d["probabilities"]); print("Smoke prediction passed")' "$PRED"
