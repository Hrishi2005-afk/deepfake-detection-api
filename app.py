from fastapi import FastAPI, UploadFile, File
import torch
import torch.nn as nn
import timm
import numpy as np
import cv2
import os
from PIL import Image
from facenet_pytorch import MTCNN
import torchvision.transforms as T

app = FastAPI()

# ----------------------------
# Device
# ----------------------------
device = torch.device("cpu")  # HF Spaces = CPU

# ----------------------------
# Load model
# ----------------------------
model = timm.create_model("xception", pretrained=False)
model.fc = nn.Linear(model.fc.in_features, 1)

model.load_state_dict(
    torch.load("xception_deepfake.pth", map_location=device)
)

model.to(device)
model.eval()

# ----------------------------
# Face detector
# ----------------------------
mtcnn = MTCNN(
    image_size=224,
    margin=20,
    keep_all=False,
    device=device
)

# ----------------------------
# Helpers
# ----------------------------
def preprocess_image(img):
    face = mtcnn(img)
    if face is None:
        return None
    return face.unsqueeze(0).to(device)

def predict_tensor(x):
    with torch.no_grad():
        score = torch.sigmoid(model(x)).item()
    label = "Fake" if score >= 0.45 else "Real"
    return label, score

# ----------------------------
# IMAGE API
# ----------------------------
@app.post("/predict-image")
async def predict_image(file: UploadFile = File(...)):
    img = Image.open(file.file).convert("RGB")
    x = preprocess_image(img)

    if x is None:
        return {"error": "No face detected"}

    label, score = predict_tensor(x)
    return {
        "prediction": label,
        "confidence": round(score, 3)
    }

# ----------------------------
# VIDEO API
# ----------------------------
@app.post("/predict-video")
async def predict_video(file: UploadFile = File(...)):
    temp_path = "temp.mp4"

    with open(temp_path, "wb") as f:
        f.write(await file.read())

    cap = cv2.VideoCapture(temp_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    interval = fps  # 1 frame/sec

    scores = []
    count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if count % interval == 0:
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            x = preprocess_image(img)
            if x is not None:
                _, score = predict_tensor(x)
                scores.append(score)

        count += 1

    cap.release()
    os.remove(temp_path)

    if not scores:
        return {"error": "No face detected"}

    final_score = float(np.percentile(scores, 90))
    label = "Fake" if final_score >= 0.45 else "Real"

    return {
        "prediction": label,
        "confidence": round(final_score, 3)
    }
