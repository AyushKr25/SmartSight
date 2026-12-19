"""Smoke-test a running API. Only the bundled example is sent."""
import sys
from pathlib import Path

import httpx

if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
    with httpx.Client(base_url=url, timeout=120) as client:
        info = client.get("/health").raise_for_status().json()
        assert info["model"] == "YOLOX-S" and len(info["classes"]) == 80
        photo = Path(__file__).parent / "frontend/public/coast.webp"
        for origin in ("https://smart-sight-ai-beta.vercel.app", "https://smart-sight-bice.vercel.app"):
            response = client.post("/detect", headers={"Origin": origin},
                                   files={"file": ("coast.webp", photo.read_bytes(), "image/webp")})
            response.raise_for_status()
            assert response.headers["access-control-allow-origin"] == origin
            names = {d["class_name"] for d in response.json()["detections"]}
            assert names == {"bicycle", "dog", "sports ball", "backpack"}, names
            print(origin, sorted(names))
