import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import Response
from ultralytics import YOLO

MODEL_PATH = "weights/best.pt"
CONF_THRESHOLD = 0.5

print("🚀 Loading YOLO model...")
model = YOLO(MODEL_PATH)

app = FastAPI()

@app.post("/infer")
async def infer(file: UploadFile = File(...)):
    contents = await file.read()

    np_img = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

    results = model.predict(frame, conf=CONF_THRESHOLD, verbose=False)
    annotated = results[0].plot()

    _, buffer = cv2.imencode(".jpg", annotated)

    return Response(
        content=buffer.tobytes(),
        media_type="image/jpeg"
    )