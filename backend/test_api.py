import base64
import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.detector import GRID, INFO, decode
from app.main import app

FRONT = Path(__file__).resolve().parents[1] / "frontend"
PHOTO = (FRONT / "public/coast.webp").read_bytes()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as api:
        yield api


def test_health(client):
    info = client.get("/health").json()
    assert info["model"] == "YOLOX-S" and len(set(info["classes"])) == 80
    assert INFO == json.loads((FRONT / "src/model.json").read_text())


def test_real_photo(client):
    r = client.post("/detect", files={"file": ("scene.webp", PHOTO)})
    assert r.status_code == 200
    data = r.json()
    assert data["image_width"] == 1536 and data["image_height"] == 1024
    assert {d["class_name"] for d in data["detections"]} == {"sports ball", "bicycle", "dog", "backpack"}
    sample = json.loads((FRONT / "src/sample.json").read_text())
    assert len(sample["detections"]) == len(data["detections"])
    for d, cached in zip(data["detections"], sample["detections"]):
        assert d["confidence"] == pytest.approx(cached["confidence"], abs=.005)
        assert d["bbox"] == pytest.approx(cached["bbox"], abs=.005)


def test_base64_and_cutoff(client):
    r = client.post("/detect_base64", data={"image_base64": base64.b64encode(PHOTO).decode(),
                                             "confidence_threshold": 0.95})
    assert [d["class_name"] for d in r.json()["detections"]] == ["bicycle"]


def test_annotation_and_exif(client):
    img = Image.new("RGB", (360, 240))
    exif = Image.Exif()
    exif[274] = 6
    buff = io.BytesIO()
    img.save(buff, "JPEG", exif=exif)
    r = client.post("/detect", files={"file": buff.getvalue()}, data={"return_image": "true"})
    assert r.headers["content-type"] == "image/jpeg"
    assert Image.open(io.BytesIO(r.content)).size == (240, 360)


def test_bad_input(client):
    assert client.post("/detect", files={"file": b"bad"}).status_code == 400
    assert client.post("/detect_base64", data={"image_base64": "??"}).status_code == 400
    assert client.post("/detect", files={"file": PHOTO}, data={"confidence_threshold": "1.1"}).status_code == 422
    assert client.post("/detect", files={"file": bytes(10*1024*1024 + 1)}).status_code == 413


def test_suppression_and_combined_score():
    raw = np.zeros((len(GRID), 85), np.float32)
    for idx, cid, score in [(0, 2, .99), (1, 7, .9), (2, 2, .85), (3, 1, .2)]:
        raw[idx, :5] = [20-idx, 20, 2, 2, .8]
        raw[idx, 5+cid] = score
    assert [d["class_name"] for d in decode(raw, 640, 640, .18)] == ["car"]
    raw[1, 0] -= 3
    assert len(decode(raw, 640, 640, .18)) == 2
