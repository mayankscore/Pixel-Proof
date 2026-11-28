"""Exercise the real models, watermark and HTTP routes with isolated temporary storage."""
import io
import os
import secrets
import tempfile
from pathlib import Path

def run():
    """Run an end-to-end smoke test against temporary database and storage directories."""
    import numpy as np
    from PIL import Image
    from fastapi.testclient import TestClient
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        os.environ.update(DATABASE_URL="sqlite:///"+(root/"smoke.db").as_posix(),
                          STORAGE_DIR=str(root/"storage"),WATERMARK_HMAC_SECRET=secrets.token_hex(32))
        from alembic.config import Config
        from alembic import command
        from main import app,engine
        command.upgrade(Config("alembic.ini"),"head")
        try:
            with TestClient(app) as client:
                photo=io.BytesIO()
                Image.fromarray(np.random.default_rng(4).integers(0,256,(384,384,3),dtype=np.uint8)).save(photo,"PNG")
                response=client.post("/api/v1/shields",files={"file":("test.png",photo.getvalue())},data={"strength":"low"})
                assert response.status_code==201,response.text
                record=response.json()
                assert record["faces_detected"]==0 and record["watermark_verified"],record
                data=client.get(record["download_url"]).content
                def verify(blob):
                    return client.post("/api/v1/verify",files={"file":("test.png",blob)}).json()["status"]
                assert verify(data)=="exact"
                output=io.BytesIO()
                Image.open(io.BytesIO(data)).save(output,"PNG",compress_level=0)
                assert verify(output.getvalue())=="watermark_match"
                assert verify(photo.getvalue())=="not_found"
                assert client.get("/api/v1/shields").json()[0]["id"]==record["id"]
                print("Shield, download, history and verification passed")
        finally:
            engine.dispose()

if __name__=="__main__":
    run()

