#!/usr/bin/env bash
# Start backend (API + built UI) on http://localhost:8000.  Dev mode: run `npm run dev` in frontend/ too (http://localhost:5173)
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then python3 -m venv --system-site-packages .venv && .venv/bin/pip install -r backend/requirements.txt; fi
if [ ! -d frontend/dist ]; then (cd frontend && npm install && npm run build); fi
exec .venv/bin/uvicorn main:app --app-dir backend --host 127.0.0.1 --port "${PORT:-8000}"
