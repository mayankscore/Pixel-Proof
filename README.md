# PixelProof backend
Run these commands in PowerShell from the repository root with Python 3.11 and the local pixelproof PostgreSQL database.
```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python -m pip install -r backend/requirements.txt
cd backend
..\.venv\Scripts\python configure.py
..\.venv\Scripts\alembic upgrade head
..\.venv\Scripts\uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1
```
Open http://127.0.0.1:8000/docs to shield, list, download or verify photos. Startup loads the models. Model downloads require internet on first use. PixelProof uses the OpenAI CLIP ViT-B/32 and InsightFace buffalo_l recognition and detection checkpoints cached under D:\HuggingFace_Models\hub. Keep backend/.env private and back up its HMAC secret together with the database and storage. Original images retain their metadata.


