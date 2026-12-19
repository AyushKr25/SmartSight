"""Validate the production artifacts without contacting a hosting account."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
model = root / "backend/model/onnx"
dist = root / "frontend/dist"
info = json.loads((model / "model.json").read_text())
assert info == json.loads((root / "frontend/src/model.json").read_text())
assert len(set(info["classes"])) == 80
assert (dist / "index.html").is_file()
assert (dist / "coast.webp").is_file()
for file in [model / "yolox_s.onnx", dist / "models" / f"yolox-s-{info['sha256'][:10]}.onnx"]:
    with file.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == info["sha256"], file
for ext in ("wasm", "mjs"):
    assert (dist / "models" / f"ort-wasm-simd-threaded.{ext}").stat().st_size > 10000
print("Model, labels, sample and browser runtime verified.")
