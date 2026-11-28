import hashlib
import hmac
import os
import cv2
import numpy as np
from imwatermark import WatermarkEncoder, WatermarkDecoder
from reedsolo import RSCodec, ReedSolomonError

def tag(data):
    return hmac.digest(os.environ["WATERMARK_HMAC_SECRET"].encode(), b"PixelProof/v1"+data, hashlib.sha256)[:6]

def embed(rgb, identifier):
    data = b"\x01" + bytes.fromhex(identifier[3:])
    payload = bytes(RSCodec(10).encode(data + tag(data)))
    encoder = WatermarkEncoder()
    encoder.set_watermark("bytes",payload)
    return cv2.cvtColor(encoder.encode(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),"dwtDctSvd"),cv2.COLOR_BGR2RGB)

def read(rgb):
    raw = WatermarkDecoder("bytes",168).decode(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),"dwtDctSvd")
    try:
        data = bytes(RSCodec(10).decode(raw)[0])
    except ReedSolomonError:
        return None
    if data[0] != 1:
        return None
    if not hmac.compare_digest(data[5:],tag(data[:5])):
        return "invalid"
    return "px_"+data[1:5].hex()

