"""PixelProof HTTP API and image processing request workflow."""

import hashlib
import io
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Literal
import cv2
import numpy as np
import torch

# FastAPI dependencies provide request parsing, validation, database sessions, and file responses.
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Query
from fastapi.responses import FileResponse
from PIL import Image, ImageOps, ImageCms, UnidentifiedImageError
from sqlalchemy import select, text
from sqlalchemy.orm import Session

# Application modules load the database model, watermark functions, and vision shielding engine.
from db import Shield, engine
from mark import embed, read
from vision import Vision

from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app):
    """Validate startup configuration, initialize the model once, and release it during shutdown."""
    global vision
    if not os.environ.get("WATERMARK_HMAC_SECRET"):
        raise RuntimeError("Set WATERMARK_HMAC_SECRET before starting PixelProof")
    vision = Vision()
    yield
    vision = None

app = FastAPI(title="PixelProof", lifespan=lifespan)
api = "/api/v1"
root = Path(os.environ["STORAGE_DIR"]).resolve()
# The lock and cached vision instance ensure shielding requests cannot run concurrently or reload models repeatedly.
lock = threading.Lock()
vision = None

def unpack(file,mb):
    """Read and validate an upload, normalize it to RGB, and return raw bytes, pixels, and extension."""
    # Bound the read ahead of decoding so oversized uploads are rejected before decompression.
    raw=file.file.read(mb*1024**2+1)
    if len(raw)>mb*1024**2:
        raise HTTPException(413,"Upload exceeds size limit")
    try:
        with Image.open(io.BytesIO(raw)) as im:
            # Reject unsupported formats and images too small for reliable face and watermark processing.
            ext={"JPEG":"jpg","PNG":"png","WEBP":"webp"}.get(im.format)
            if not ext or min(im.size)<256:
                raise HTTPException(400,"Use a JPEG, PNG or WebP with both sides at least 256 pixels")
            if im.width*im.height>24_000_000:
                raise HTTPException(413,"Image exceeds 24 megapixels")
            # Apply EXIF orientation and normalize embedded color profiles before NumPy conversion.
            im=ImageOps.exif_transpose(im)
            alpha=im.convert("RGBA").getchannel("A") if "A" in im.getbands() or "transparency" in im.info else None
            profile=im.info.get("icc_profile")
            if profile:
                im=ImageCms.profileToProfile(im.convert("RGB") if im.mode in ("RGBA","P") else im,io.BytesIO(profile),ImageCms.createProfile("sRGB"),outputMode="RGB")
            else:
                im=im.convert("RGB")
            if alpha is not None:
                im=Image.composite(im,Image.new("RGB",im.size,"white"),alpha)
            return raw,np.array(im),ext
    except Image.DecompressionBombError:
        raise HTTPException(413,"Image exceeds pixel limit")
    except (UnidentifiedImageError,OSError,ValueError,ImageCms.PyCMSError):
        raise HTTPException(400,"Cannot decode image")

def summary(row):
    """Serialize database fields and construct URLs for each downloadable image asset."""
    fields=("id","original_filename","strength","width","height","faces_detected","watermark_verified","processing_ms","created_at")
    base=f"{api}/shields/{row.id}"
    return {**{k:getattr(row,k) for k in fields},**{k+"_url":base+"/"+k for k in ("original","shielded","download")}}

@app.get(api+"/health")
def health():
    """Report API/database availability and whether GPU-ready vision models are loaded."""
    with engine.connect() as conn:
        conn.execute(text("select 1"))
    return {"status":"ok","device":"cuda" if torch.cuda.is_available() else "cpu","models_loaded":vision is not None}

@app.post(api+"/shields",status_code=201)
def shield(file:UploadFile=File(...),strength:Literal["low","medium","high"]=Form("medium")):
    """Upload an image, generate a shielded copy, embed an ID watermark, and persist the result."""
    global vision
    with lock, Session(engine,expire_on_commit=False) as db:
        start=time.monotonic()
        raw,img,ext=unpack(file,15)
        # Generate a collision-resistant short public ID and ensure it is unused.
        rid="px_"+secrets.token_hex(4)
        while db.get(Shield,rid):
            rid="px_"+secrets.token_hex(4)
        try:
            if vision is None:
                vision=Vision()
            # Apply face-aware adversarial perturbation at the requested strength.
            pixels,count=vision.shield(img,strength)
        except torch.cuda.OutOfMemoryError:
            raise HTTPException(503,"GPU memory exhausted. Retry after freeing GPU memory.")
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        # Authenticate and embed the public record ID into the shielded pixels.
        pixels=embed(pixels,rid)
        verified=read(pixels)==rid
        # Encode the final PNG once for both storage and SHA-256 hashing.
        stream=io.BytesIO()
        Image.fromarray(pixels).save(stream,format="PNG")
        png=stream.getvalue()
        original=f"originals/{rid}.{ext}"
        shielded=f"shielded/{rid}.png"
        written=[]
        try:
            # Persist original and shielded assets without overwriting an existing record.
            for rel,data in ((original,raw),(shielded,png)):
                path=root/rel
                path.parent.mkdir(parents=True,exist_ok=True)
                with path.open("xb") as f:
                    written.append(path)
                    f.write(data)
            # Create and flush the metadata record before returning it to the client.
            row=Shield(id=rid,original_filename=Path(file.filename or "upload").name[:255],
                original_path=original,shielded_path=shielded,strength=strength,width=img.shape[1],
                height=img.shape[0],faces_detected=count,watermark_verified=verified,
                original_sha256=hashlib.sha256(raw).hexdigest(),shielded_sha256=hashlib.sha256(png).hexdigest(),
                processing_ms=round((time.monotonic()-start)*1000))
            db.add(row)
            db.flush()
            result=summary(row)
            db.commit()
        except Exception:
            for path in written:
                path.unlink(missing_ok=True)
            raise
        return result

@app.get(api+"/shields")
def history(limit:int=Query(20,ge=1,le=100),offset:int=Query(0,ge=0)):
    """Return shield records newest-first with bounded pagination."""
    with Session(engine) as db:
        return [summary(r) for r in db.scalars(select(Shield).order_by(Shield.created_at.desc()).offset(offset).limit(limit))]

@app.get(api+"/shields/{rid}/{asset}")
def asset_file(rid:str,asset:Literal["original","shielded","download"]):
    """Resolve an original or shielded asset safely and serve it if present."""
    with Session(engine) as db:
        row=db.get(Shield,rid)
        if row:
            # Re-root and verify paths before serving to prevent directory traversal.
            path=(root/(row.original_path if asset=="original" else row.shielded_path)).resolve()
            if path.is_relative_to(root) and path.is_file():
                return FileResponse(path,filename=rid+".png" if asset=="download" else None)
    raise HTTPException(404,"Image unavailable")

@app.post(api+"/verify")
def verify(file:UploadFile=File(...)):
    """Classify an uploaded image as exact, modified-but-watermarked, or unrecognized."""
    def result(status,row=None):
        # Map machine-readable statuses to user-facing verification messages.
        messages={"exact":"Exact PixelProof file","watermark_match":"Watermark found, file differs","unverified":"Unverified","not_found":"No watermark found"}
        return {"status":status,"message":messages[status],"record_id":row.id if row else None,"created_at":row.created_at if row else None}
    raw,img,_=unpack(file,80)
    with Session(engine) as db:
        # Exact copies can be identified directly by the stored shielded SHA-256 digest.
        row=db.scalar(select(Shield).where(Shield.shielded_sha256==hashlib.sha256(raw).hexdigest()))
        if row:
            return result("exact",row)
        h,w=img.shape[:2]
        sizes=[(w,h)]
        # Try dimensions of recent shields with similar aspect ratios to tolerate rescaling.
        for a,b in db.execute(select(Shield.width,Shield.height).order_by(Shield.created_at.desc()).limit(100)):
            if (a,b) not in sizes and abs((a/b)/(w/h)-1)<=.01:
                sizes.append((a,b))
            if len(sizes)==6:
                break
        suspicious=False
        for size in sizes:
            rid=read(img if size==(w,h) else cv2.resize(img,size,interpolation=cv2.INTER_CUBIC))
            if rid:
                row=db.get(Shield,rid) if rid!="invalid" else None
                if row:
                    return result("watermark_match",row)
                suspicious=True
        return result("unverified" if suspicious else "not_found")
