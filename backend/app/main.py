"""SmartSight HTTP interface. File and base64 requests share the same detector."""
import asyncio
import base64
import binascii
import io
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image, ImageDraw, ImageOps
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from .detector import INFO, LABELS, detect, load_session

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 16_000_000
MAX_BASE64 = ((MAX_BYTES + 2) // 3) * 4


@asynccontextmanager
async def lifespan(app):
    app.state.session = load_session()
    app.state.slot = asyncio.Lock()
    yield
    del app.state.session


app = FastAPI(title="SmartSight", version="2.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ALLOWED_ORIGINS", (
        "https://smart-sight-ai-beta.vercel.app,https://smart-sight-bice.vercel.app,"
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173"
    )).split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class Detection(BaseModel):
    bbox: tuple[float, float, float, float]
    class_id: int
    class_name: str
    confidence: float


class Results(BaseModel):
    detections: list[Detection]
    image_width: int
    image_height: int


@app.get("/health")
async def health():
    return {"status": "healthy", "model": INFO["model"], "classes": LABELS}


def process(session, data, threshold, annotate):
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image exceeds 10 MB")
    try:
        with Image.open(io.BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as source:
            if source.width * source.height > MAX_PIXELS:
                raise HTTPException(413, "Image exceeds 16 megapixels")
            if getattr(source, "is_animated", False):
                raise HTTPException(400, "Choose a still image")
            image = source.convert("RGB")
            ImageOps.exif_transpose(image, in_place=True)
    except (OSError, ValueError, Image.DecompressionBombError, SyntaxError):
        raise HTTPException(400, "Cannot read image. Use JPEG, PNG or WebP.") from None
    detections = detect(session, image, threshold)
    if not annotate:
        return Results(detections=detections, image_width=image.width, image_height=image.height)

    draw = ImageDraw.Draw(image)
    for item in detections:
        y1, x1, y2, x2 = item["bbox"]
        x, y = x1 * image.width, y1 * image.height
        draw.rectangle([x, y, x2*image.width, y2*image.height], outline="yellow", width=3)
        draw.text((x+2, max(0, y-14)), f"{item['class_name']} {item['confidence']:.0%}",
                  fill="white", stroke_width=2, stroke_fill="black")
    buff = io.BytesIO()
    image.save(buff, format="JPEG", quality=90)
    return Response(content=buff.getvalue(), media_type="image/jpeg")


@app.post("/detect", response_model=Results, responses={200: {"content": {"image/jpeg": {}}}})
async def detect_file(request: Request, file: UploadFile = File(...),
                      confidence_threshold: float = Form(0.3, ge=0, le=1),
                      return_image: bool = Form(False)):
    async with request.app.state.slot:
        data = await file.read(MAX_BYTES+1)
        return await run_in_threadpool(process, request.app.state.session, data,
                                       confidence_threshold, return_image)


@app.post("/detect_base64", response_model=Results)
async def detect_base64(request: Request, image_base64: str = Form(...),
                        confidence_threshold: float = Form(0.3, ge=0, le=1)):
    if len(image_base64) > MAX_BASE64:
        raise HTTPException(413, "Image exceeds 10 MB")
    async with request.app.state.slot:
        try:
            data = base64.b64decode(image_base64, validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(400, "Invalid base64") from None
        return await run_in_threadpool(process, request.app.state.session, data,
                                       confidence_threshold, False)
