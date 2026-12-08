"""
Fresh vs Rotten Produce API (FastAPI)

- The models are loaded ONCE when the server starts.
- GET  /health   -> checks that the server is running and lists the loaded models
- GET  /models   -> lists the models you can choose
- POST /predict  -> upload an image, get the top 3 classes
                    (choose the model with ?model_name=resnet50)
"""
import io
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, File, HTTPException, UploadFile
from tensorflow import keras

BASE = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE / "models"
IMG_SIZE = 224

# model name -> file name (only the files that exist will be loaded)
MODEL_FILES = {
    "custom_cnn": "custom_cnn.keras",
    "vgg16": "vgg16.keras",
    "resnet50": "resnet50.keras",
    "inceptionv3": "inceptionv3.keras",
    "efficientnetb0": "efficientnetb0.keras",
}

# the model used when the user does not choose one (change it to your best model)
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "efficientnetb0")

models = {}
class_names = []


@asynccontextmanager
async def lifespan(app):
    # this runs once, when the server starts
    with open(MODELS_DIR / "class_names.json") as f:
        class_names.extend(json.load(f))

    for name, file_name in MODEL_FILES.items():
        path = MODELS_DIR / file_name
        if path.exists():
            models[name] = keras.models.load_model(path)
            print(f"Loaded model: {name}")
        else:
            print(f"Skipped (file not found): {file_name}")

    if not models:
        raise RuntimeError("No model found in the models/ folder.")
    yield


app = FastAPI(title="Fresh vs Rotten Produce API", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "loaded_models": list(models.keys()),
            "default_model": DEFAULT_MODEL if DEFAULT_MODEL in models else list(models)[0]}


@app.get("/models")
def list_models():
    return {"available_models": list(models.keys())}


@app.post("/predict")
async def predict(file: UploadFile = File(...), model_name: str = ""):
    # 1) choose the model
    if model_name == "":
        model_name = DEFAULT_MODEL if DEFAULT_MODEL in models else list(models)[0]
    if model_name not in models:
        raise HTTPException(status_code=404,
                            detail=f"Model '{model_name}' not found. Choose from {list(models.keys())}")

    # 2) read and prepare the image (same size as in training, values 0-255)
    try:
        image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.")
    image = image.resize((IMG_SIZE, IMG_SIZE))
    x = np.expand_dims(np.array(image, dtype="float32"), axis=0)

    # 3) predict and return the top 3 classes
    probs = models[model_name].predict(x, verbose=0)[0]
    top3 = probs.argsort()[-3:][::-1]
    return {
        "model": model_name,
        "predictions": [
            {"class": class_names[i], "confidence": round(float(probs[i]), 4)}
            for i in top3
        ],
    }
