"""
FastAPI backend for object detection.
Serves the trained model via REST API.
"""

import os
import io
import json
import base64
from typing import List, Optional

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from PIL import Image
import cv2

# Configuration
MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'model')
MODEL_PATH = os.path.join(MODEL_DIR, 'saved_model.keras')
MODEL_INFO_PATH = os.path.join(MODEL_DIR, 'model_info.json')
LABEL_MAP_PATH = os.path.join(MODEL_DIR, 'label_map.json')

# Load model info
with open(MODEL_INFO_PATH, 'r') as f:
    MODEL_INFO = json.load(f)

CLASS_NAMES = MODEL_INFO['class_names']
NUM_CLASSES = MODEL_INFO['num_classes']
INPUT_SIZE = tuple(MODEL_INFO['input_size'])
CONFIDENCE_THRESHOLD = MODEL_INFO['confidence_threshold']

# Global model variable
model = None


def load_model():
    """Load the trained model at startup."""
    global model
    print(f"Loading model from {MODEL_PATH}...")
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    print("Model loaded successfully!")


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Preprocess PIL image for model input."""
    # Resize to model input size
    image = image.resize(INPUT_SIZE)
    # Convert to array and normalize
    img_array = np.array(image, dtype=np.float32) / 255.0
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def postprocess_predictions(predictions: dict, confidence_threshold: float = CONFIDENCE_THRESHOLD) -> List[dict]:
    """Convert model outputs to detection results."""
    boxes = predictions['boxes'][0]  # [10, 4]
    classes = predictions['classes'][0]  # [10, 5]
    confidence = predictions['confidence'][0]  # [10]
    
    results = []
    for d in range(boxes.shape[0]):
        if confidence[d] >= confidence_threshold:
            class_idx = int(np.argmax(classes[d]))
            class_score = float(classes[d, class_idx])
            if class_score > 0:
                results.append({
                    'bbox': boxes[d].tolist(),  # [ymin, xmin, ymax, xmax] normalized
                    'class_id': class_idx,
                    'class_name': CLASS_NAMES[class_idx],
                    'confidence': float(confidence[d] * class_score)
                })
    return results


def draw_boxes_on_image(image: Image.Image, detections: List[dict]) -> Image.Image:
    """Draw bounding boxes on PIL image."""
    img = np.array(image)
    h, w = img.shape[:2]
    
    for det in detections:
        ymin, xmin, ymax, xmax = det['bbox']
        # Convert normalized to pixel coordinates
        x1, y1 = int(xmin * w), int(ymin * h)
        x2, y2 = int(xmax * w), int(ymax * h)
        
        # Draw box
        color = (0, 255, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        
        # Draw label
        label = f"{det['class_name']}: {det['confidence']:.2f}"
        cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    return Image.fromarray(img)


# Pydantic models for API
class Detection(BaseModel):
    bbox: List[float]  # [ymin, xmin, ymax, xmax] normalized
    class_id: int
    class_name: str
    confidence: float


class DetectionResponse(BaseModel):
    detections: List[Detection]
    image_width: int
    image_height: int


class HealthResponse(BaseModel):
    status: str
    model: str
    classes: List[str]


# Create FastAPI app
app = FastAPI(
    title="Object Detection API",
    description="REST API for object detection using TensorFlow",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    load_model()


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        model=MODEL_INFO['model_type'],
        classes=CLASS_NAMES
    )


@app.post("/detect", response_model=DetectionResponse)
async def detect_objects(
    file: UploadFile = File(...),
    confidence_threshold: Optional[float] = Form(None),
    return_image: Optional[bool] = Form(False)
):
    """
    Detect objects in uploaded image.
    
    Args:
        file: Image file (JPEG, PNG)
        confidence_threshold: Optional confidence threshold (default from model config)
        return_image: If true, returns annotated image instead of JSON
    
    Returns:
        JSON with detections or annotated image
    """
    # Validate file type
    if not file.content_type or not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    # Read and preprocess image
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        original_width, original_height = image.size
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {str(e)}")
    
    # Preprocess
    img_array = preprocess_image(image)
    
    # Run inference
    try:
        predictions = model.predict(img_array, verbose=0)
        # Handle different model output formats
        if isinstance(predictions, dict):
            # Custom SSD model format
            detections = postprocess_predictions(
                predictions, 
                confidence_threshold or CONFIDENCE_THRESHOLD
            )
        else:
            # TF Hub SSD model format
            detections = postprocess_tfhub_predictions(
                predictions,
                confidence_threshold or CONFIDENCE_THRESHOLD
            )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")
    
    # Return annotated image if requested
    if return_image:
        annotated_image = draw_boxes_on_image(image, detections)
        
        # Convert to bytes
        img_byte_arr = io.BytesIO()
        annotated_image.save(img_byte_arr, format='JPEG', quality=90)
        img_byte_arr.seek(0)
        
        return StreamingResponse(
            img_byte_arr, 
            media_type="image/jpeg",
            headers={"Content-Disposition": f"inline; filename=detected_{file.filename}"}
        )
    
    # Return JSON response
    detection_objects = [
        Detection(
            bbox=det['bbox'],
            class_id=det['class_id'],
            class_name=det['class_name'],
            confidence=det['confidence']
        )
        for det in detections
    ]
    
    return DetectionResponse(
        detections=detection_objects,
        image_width=original_width,
        image_height=original_height
    )


def postprocess_tfhub_predictions(predictions, confidence_threshold=0.3):
    """Post-process TF Hub SSD model predictions."""
    # TF Hub SSD outputs: detection_boxes, detection_scores, detection_classes, num_detections
    if isinstance(predictions, dict):
        boxes = predictions.get('detection_boxes', predictions.get('boxes', []))
        scores = predictions.get('detection_scores', predictions.get('scores', []))
        classes = predictions.get('detection_classes', predictions.get('classes', []))
        num_detections = predictions.get('num_detections', [len(boxes)])[0]
    else:
        # Assume list/tuple format
        boxes = predictions[0] if len(predictions) > 0 else []
        scores = predictions[1] if len(predictions) > 1 else []
        classes = predictions[2] if len(predictions) > 2 else []
        num_detections = len(boxes)
    
    # Convert to numpy if needed
    if hasattr(boxes, 'numpy'):
        boxes = boxes.numpy()
    if hasattr(scores, 'numpy'):
        scores = scores.numpy()
    if hasattr(classes, 'numpy'):
        classes = classes.numpy()
    
    results = []
    num_dets = int(num_detections) if isinstance(num_detections, (int, float, np.number)) else len(boxes)
    
    for i in range(min(num_dets, len(boxes))):
        if scores[i] >= confidence_threshold:
            class_id = int(classes[i]) - 1  # TF Hub uses 1-indexed, we use 0-indexed
            if 0 <= class_id < NUM_CLASSES:
                results.append({
                    'bbox': boxes[i].tolist(),  # [ymin, xmin, ymax, xmax]
                    'class_id': class_id,
                    'class_name': CLASS_NAMES[class_id],
                    'confidence': float(scores[i])
                })
    return results


@app.post("/detect_base64")
async def detect_objects_base64(
    image_base64: str = Form(...),
    confidence_threshold: Optional[float] = Form(None)
):
    """
    Detect objects from base64 encoded image.
    
    Args:
        image_base64: Base64 encoded image string
        confidence_threshold: Optional confidence threshold
    
    Returns:
        JSON with detections
    """
    try:
        # Decode base64
        image_data = base64.b64decode(image_base64)
        image = Image.open(io.BytesIO(image_data))
        
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        original_width, original_height = image.size
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image: {str(e)}")
    
    # Preprocess and run inference
    img_array = preprocess_image(image)
    predictions = model.predict(img_array, verbose=0)
    detections = postprocess_predictions(
        predictions,
        confidence_threshold or CONFIDENCE_THRESHOLD
    )
    
    detection_objects = [
        Detection(
            bbox=det['bbox'],
            class_id=det['class_id'],
            class_name=det['class_name'],
            confidence=det['confidence']
        )
        for det in detections
    ]
    
    return DetectionResponse(
        detections=detection_objects,
        image_width=original_width,
        image_height=original_height
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)