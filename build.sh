#!/bin/sh
# Runs ONCE at image build time (with internet). At runtime the container is offline, so the embedding model is
# downloaded and cached here, into /opt/models, where vec.py looks first.
set -e
mkdir -p /opt/models
python - <<'PY'
from fastembed import TextEmbedding
m = TextEmbedding(model_name="BAAI/bge-small-en-v1.5", cache_dir="/opt/models")
vec = list(m.embed(["warm-up sentence"]))[0]
print("embedding model cached in /opt/models, dim =", len(vec))
PY
