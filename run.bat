@echo off
cd /d "%~dp0"
if not exist .env (copy .env.example .env & echo Add your SARVAM_API_KEY to the .env file, then run this again. & pause & exit /b 1)
if not exist Smashpaper_v14.html (echo Put Smashpaper_v14.html in this folder, next to run.bat. & pause & exit /b 1)
python -m pip install -r requirements.txt || (pause & exit /b 1)
echo Open http://127.0.0.1:8000 in your browser.
python -m uvicorn server.main:app --host 127.0.0.1 --port 8000
pause
