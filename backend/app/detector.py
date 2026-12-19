"""YOLOX-S release 0.1.1rc0, raw grid output and top-left letterboxing."""
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parents[1] / "model" / "onnx"
INFO = json.loads((ROOT / "model.json").read_text())
LABELS = INFO["classes"]
SIZE = INFO["input"]


def load_session():
    path = ROOT / "yolox_s.onnx"
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != INFO["sha256"]:
            raise RuntimeError("Unexpected model checksum")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def grid():
    for stride in (8, 16, 32):
        for y in range(SIZE // stride):
            for x in range(SIZE // stride):
                yield x, y, stride


GRID = np.array(list(grid()), dtype=np.float32)


def preprocess(image):
    w, h = image.size
    scale = SIZE / max(w, h)
    rw, rh = max(1, int(w * scale)), max(1, int(h * scale))
    # The official ONNX export expects raw BGR, padded to the bottom and right.
    blob = np.full((1, 3, SIZE, SIZE), 114, dtype=np.float32)
    small = image.resize((rw, rh), Image.Resampling.BILINEAR)
    blob[0, :, :rh, :rw] = np.asarray(small)[:, :, ::-1].transpose(2, 0, 1)
    return blob, rw, rh


def decode(output, rw, rh, threshold):
    ids = output[:, 5:].argmax(axis=1)
    scores = output[:, 4] * output[np.arange(len(ids)), ids + 5]
    order = np.flatnonzero((scores >= threshold) & (scores > 0))
    order = order[np.argsort(-scores[order])[:1500]]
    pred, cells = output[order], GRID[order]
    center = (pred[:, :2] + cells[:, :2]) * cells[:, 2:]
    half = np.exp(pred[:, 2:4]) * cells[:, 2:] / 2
    boxes = np.clip(np.hstack((center - half, center + half)) / [rw, rh, rw, rh], 0, 1)
    good = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes, order = boxes[good], order[good]
    ids, scores = ids[order], scores[order]
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = np.arange(len(boxes))
    detections = []
    while len(keep) and len(detections) < 100:
        i, rest = keep[0], keep[1:]
        x1, y1, x2, y2 = boxes[i]
        detections.append(dict(class_id=int(ids[i]), class_name=LABELS[ids[i]],
                               confidence=float(scores[i]), bbox=[y1, x1, y2, x2]))
        # Keep overlapping objects of different categories, e.g. a cyclist and a bike.
        overlap = np.minimum(boxes[rest, 2:], boxes[i, 2:]) - np.maximum(boxes[rest, :2], boxes[i, :2])
        intersection = np.maximum(0, overlap).prod(axis=1)
        iou = intersection / (areas[i] + areas[rest] - intersection)
        # Near-identical proposals can also disagree on the label (e.g. car/truck).
        keep = rest[iou <= np.where(ids[rest] == ids[i], 0.45, 0.85)]
    return detections


def detect(session, image, threshold):
    blob, rw, rh = preprocess(image)
    output = session.run(["output"], {"images": blob})[0][0]
    return decode(output, rw, rh, threshold)
