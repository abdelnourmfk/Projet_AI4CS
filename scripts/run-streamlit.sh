#!/usr/bin/env bash

PORT=${1:-8502}
# Activate venv if present
if [ -f .venv/bin/activate ]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi
export PORT
echo "Starting Streamlit on port ${PORT}..."
streamlit run src/streamlit_app.py --server.port "${PORT}" --server.address 0.0.0.0