# SmartSight

[Open SmartSight](https://smart-sight-ai-beta.vercel.app/) · [Alternate site](https://smart-sight-bice.vercel.app/) · [API reference](https://smartsight.onrender.com/docs)

Drop a photo, paste one from the clipboard, or use the camera. SmartSight labels objects from 80 COCO categories. Select a box or its thumbnail to inspect the position and size in pixels. Drag the confidence slider to filter results instantly, then save an annotated PNG or JSON.

![SmartSight showing a bicycle, ball, dog and backpack](screenshots/upload-interface.png)

[Inspecting a single object](screenshots/detection-results.png) · [Mobile layout](screenshots/mobile.png)

## Where photos go

**On this device** is the default. The first scan loads about 47 MB of model and runtime files. A Web Worker runs ONNX Runtime Web so the interface stays responsive. The example opens immediately using saved detector output for the included generated image. Uploading a file starts fresh inference.

**Server mode** sends the current and subsequent photos to the [SmartSight API](https://smartsight.onrender.com/health) on Render. Choose it in the processing menu below the viewer on devices that struggle with local inference. A sleeping instance may take a minute to respond. Reloading returns to local mode. The app does not save submitted photos to a database.

Use still JPEG, PNG or WebP images up to 10 MiB and 16 megapixels. Model scores are estimates. Small, occluded and unfamiliar objects can be missed or mislabeled.

## Detector and evaluation

SmartSight uses the official [YOLOX-S ONNX release](https://github.com/Megvii-BaseDetection/YOLOX/tree/main/demo/ONNXRuntime) from Megvii under the [Apache 2.0 license](backend/model/onnx/LICENSE). This release uses pretrained weights. No local training or resumable training job is required. The [previous five-class model and training experiments](https://github.com/AyushKr25/SmartSight/tree/e43ca7db2dc3049316e746e82f1b9eb67b670b86/backend) remain in Git history.

Both implementations preserve aspect ratio at 640 × 640, combine objectness and class probability before filtering, clip boxes to the original image and suppress duplicates. Same-class boxes use an overlap threshold of 0.45. A stricter 0.85 threshold catches almost identical boxes with competing labels. The browser and server can produce slightly different scores because of image resizing.

### Development comparison

We used the same 128 photos from [COCO128](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip), a subset of COCO train2017. Each prediction can match one annotation of the same class at intersection over union of at least 0.50. The table uses a 30% cutoff in each pipeline. The old pipeline applied it to objectness alone.

| Pipeline | Categories scored | Matches | Predictions | Labeled objects | Precision | Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Previous MobileNetV2 | Original five | 17 | 769 | 329 | 2.2% | 5.2% |
| YOLOX-S | Original five | 215 | 263 | 329 | 81.7% | 65.3% |
| YOLOX-S | All 80 | 564 | 732 | 929 | 77.0% | 60.7% |

The five common categories are person, bicycle, car, traffic light and dog. The default cutoff gave the highest all-category F1 of the seven settings checked. These are development results on training-split photos, with possible overlap with pretraining. They do not estimate accuracy on new photos. To rerun the current detector, extract COCO128 and run `python backend/benchmark.py path/to/coco128`.

## Run locally

Use Node.js 24 and Python 3.12. The frontend works independently in on-device mode.

```sh
cd frontend
npm ci
npm run dev
```

Open [localhost:5173](http://localhost:5173). To enable the API, start a second terminal at the repository root with an activated Python virtual environment.

```sh
python -m pip install -r backend/requirements-dev.txt
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

### Tests

Run the following from the repository root. The browser checks use Chrome with a simulated camera. Keep the local API running for the server test. Set `VITE_API_URL` to `http://127.0.0.1:8000` before building to test exclusively against localhost. Otherwise the production build uses Render for the explicit server-mode test with the included sample.

```sh
python -m pytest -q backend/test_api.py
python integration_test.py
cd frontend
npm run build
npx astryx doctor --built dist
npm test
cd ..
python validate_deployment.py
```

## API

- `GET /health` returns the loaded model name and ordered category list.
- `POST /detect` accepts multipart field `file`, optional `confidence_threshold` from 0 to 1 (default 0.30) and optional `return_image=true` for a JPEG.
- `POST /detect_base64` accepts form fields `image_base64` and `confidence_threshold`.

JSON responses include `image_width`, `image_height` and `detections`. Each detection has `class_id`, `class_name`, `confidence` and normalized `bbox` in top, left, bottom, right order. **Class IDs changed** to contiguous zero-based COCO indices. Use the category names or fetch the mapping from `/health`.

## Deployment

Both Vercel projects build `frontend` from `main` using Vite. The build reads the checked-in model from `backend/model/onnx` or downloads the pinned upstream release when only the frontend folder is available. It checks SHA-256 before publishing and serves the model and runtime from the same origin as the app. Set `VITE_API_URL` to override the production API origin.

The existing SmartSight web service on Render builds `backend/Dockerfile` with `backend` as its root and listens on `PORT`. The root Dockerfile also supports builds with the repository as context. Both load the same verified ONNX weights. Use `ALLOWED_ORIGINS` to override the comma-separated web origins. Verify a deployment with `python integration_test.py https://smartsight.onrender.com` and run the browser tests with `SITE` set to each deployed URL.
