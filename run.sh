#!/bin/sh
cd "$(dirname "$0")" || exit 1
[ -f .env ] || { cp .env.example .env; echo "Add your SARVAM_API_KEY to .env, then run this again."; exit 1; }
[ -f Smashpaper_v14.html ] || { echo "Put Smashpaper_v14.html in this folder."; exit 1; }
python3 -m pip install -r requirements.txt || exit 1
echo "Open http://127.0.0.1:8000 in your browser."
exec python3 -m uvicorn server.main:app --host 127.0.0.1 --port 8000
