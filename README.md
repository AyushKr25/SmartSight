# SmartSight — Object Detection Web Application

A full-stack web application for real-time object detection using TensorFlow, FastAPI, and React.

🔗 **Live Demo**: [https://smart-sight-ai-beta.vercel.app](https://smart-sight-ai-beta.vercel.app/)

## Screenshots

### Upload Interface
![Upload Interface](screenshots/upload-interface.png)

### Detection Results
![Detection Results](screenshots/detection-results.png)

## Project Overview

This application allows users to upload an image and detect objects within it using a fine-tuned MobileNetV2-based detection model. The backend runs TensorFlow inference and returns bounding boxes with class labels and confidence scores. The frontend displays the annotated image with detection results.

## Dataset

- **COCO 2017 val2017 set** (~1GB): Used for evaluation and demonstration
- **Classes selected for fine-tuning** (5 classes for practical training time):
  - person (1)
  - car (3)
  - dog (18)
  - bicycle (2)
  - traffic light (10)
  
These classes were chosen because they represent common, visually distinct objects that make for a clear demo. Training on all 80 COCO classes from scratch would require multi-GPU clusters running for days.

## Model Architecture

- **Base model**: MobileNetV2 pre-trained on ImageNet (Keras Applications)
- **Approach**: Transfer learning - frozen backbone + trained detection head, then fine-tuned last 20 layers
- **Training**: 200 steps on filtered COCO val2017 (3016 images, 14107 annotations)
- **Why transfer learning**: Training an 80-class detector from randomly initialized weights on full COCO requires ~100+ GPU hours. Fine-tuning a pretrained checkpoint on a class subset produces a working model in ~30-60 minutes on a single CPU/GPU.
- **Model size**: ~12MB (fits easily in Render free tier)

## Results

- **Classes detected**: person, bicycle, car, traffic light, dog
- **Model format**: Keras (.keras) + TensorFlow SavedModel for serving
- **API latency**: ~200-500ms per image on CPU
- **Note**: This is a demo model trained for 200 steps - mAP is low but detects prominent objects

## How to Run Locally

### Prerequisites
- Python 3.9+
- Node.js 18+
- Git

### Backend Setup
```bash
cd backend
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

The API will be available at `http://localhost:8000`
- API docs: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`

### Frontend Setup
```bash
cd frontend
npm install
npm run dev
```

The frontend will be available at `http://localhost:5173`

### Full Integration Test
1. Start backend: `cd backend && uvicorn app.main:app --reload`
2. Start frontend: `cd frontend && npm run dev`
3. Open `http://localhost:5173` in browser
4. Upload an image and click "Detect"

## Deployment

- **Backend**: Deployed on [Render](https://render.com) (Docker) — `https://smartsight.onrender.com`
- **Frontend**: Deployed on [Vercel](https://vercel.com) (Vite) — [https://smart-sight-ai-beta.vercel.app](https://smart-sight-ai-beta.vercel.app/)

### Backend (Render) Setup
1. Connect GitHub repo to Render
2. Create new Web Service from Dockerfile
3. Root Directory: `backend`
4. Set environment variable: `PORT=8000`
5. Health check path: `/health`

### Frontend (Vercel) Setup
1. Connect GitHub repo to Vercel
2. Root Directory: `frontend`
3. Framework preset: Vite
4. Build command: `npm run build`
5. Output directory: `dist`
6. Environment variable: `VITE_API_URL=https://smartsight.onrender.com`

### Environment Variables

**Backend (Render):**
- `PORT`: 8000 (set by Render)

**Frontend (Vercel):**
- `VITE_API_URL`: Backend URL (`https://smartsight.onrender.com`)

## Project Structure

```
SmartSight/
├── backend/
│   ├── app/              # FastAPI app code
│   ├── model/            # exported trained model
│   ├── training/         # training scripts
│   ├── requirements.txt
│   ├── Dockerfile
│   └── render.yaml
├── frontend/
│   ├── src/
│   ├── package.json
│   └── vercel.json
├── screenshots/          # app screenshots
├── .gitignore
├── README.md
└── LICENSE
```

