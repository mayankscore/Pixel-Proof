"""Interactive one-time setup for the database, storage, and HMAC secret."""

from getpass import getpass
from pathlib import Path
import os
import secrets
from urllib.parse import quote
import psycopg

# Refuse to overwrite an existing private configuration file.
settings=Path(__file__).with_name(".env")
if settings.exists():
    raise SystemExit("Configuration already exists.")

# Collect the database password and verify it before writing application settings.
password=getpass("Password for PostgreSQL role pixelproof_app: ")
with psycopg.connect(host="127.0.0.1",dbname="pixelproof",user="pixelproof_app",password=password):
    pass

# Store generated runtime paths and secrets outside of source control where supported.
storage=(Path(os.environ["LOCALAPPDATA"])/"PixelProof"/"storage").as_posix()
with settings.open("x",encoding="utf-8") as f:
    f.write(f"DATABASE_URL=postgresql+psycopg://pixelproof_app:{quote(password,safe='')}@127.0.0.1:5432/pixelproof\n")
    f.write(f"WATERMARK_HMAC_SECRET={secrets.token_hex(32)}\nSTORAGE_DIR='{storage}'\nHF_HUB_CACHE=D:/HuggingFace_Models/hub\n")

