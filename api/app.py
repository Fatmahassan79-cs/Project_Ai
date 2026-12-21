"""
Fresh vs Rotten Produce API (FastAPI)

- Every *.keras file in the models/ folder is loaded ONCE when the server starts.
- GET  /health   -> checks that the server is running and lists the loaded models
- GET  /models   -> lists the models you can choose
- POST /predict  -> upload an image, get the top 3 classes
                    (choose the model with ?model_name=resnet50)
"""
import csv
import io
import json
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from tensorflow import keras

BASE = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE / "models"
IMG_SIZE = 224

models = {}          # model name -> loaded model
class_names = []     # class names in the same order used in training
default_model = None


def key_of(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def load_class_names():
    """Read the class names saved by the notebooks (or rebuild them from the split file)."""
    json_path = MODELS_DIR / "class_names.json"
    if json_path.exists():
        with open(json_path) as f:
            return json.load(f)
    csv_path = BASE / "data" / "split_train.csv"
    if csv_path.exists():
        with open(csv_path, newline="") as f:
            return sorted({row["label"] for row in csv.DictReader(f)})
    raise RuntimeError("class_names.json not found in models/ (and data/split_train.csv not found).")


def choose_default_model():
    """Use DEFAULT_MODEL if it is set, otherwise the model with the best macro-F1 in docs/comparison_table.csv."""
    wanted = os.getenv("DEFAULT_MODEL")
    if wanted and wanted in models:
        return wanted
    table = BASE / "docs" / "comparison_table.csv"
    if table.exists():
        with open(table, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r.get("f1_macro")]
        for r in sorted(rows, key=lambda r: float(r["f1_macro"]), reverse=True):
            for name in models:
                if key_of(name) == key_of(r["model"]):
                    return name
    return next(iter(models))


@asynccontextmanager
async def lifespan(app):
    # this runs once, when the server starts
    global default_model
    class_names.extend(load_class_names())

    for path in sorted(MODELS_DIR.glob("*.keras")):
        name = path.stem.lower().replace("_best", "")
        models[name] = keras.models.load_model(path)
        print(f"Loaded model: {name} ({path.name})")

    if not models:
        raise RuntimeError("No .keras model found in the models/ folder.")
    default_model = choose_default_model()
    print("Default model:", default_model)
    yield


app = FastAPI(title="Fresh vs Rotten Produce API", lifespan=lifespan)
# allow the page to call the API even when it is opened from another origin (file://, Live Server)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "loaded_models": list(models.keys()),
            "default_model": default_model, "num_classes": len(class_names)}


@app.get("/models")
def list_models():
    return {"available_models": list(models.keys()), "default_model": default_model}


@app.post("/predict")
async def predict(file: UploadFile = File(...), model_name: str = ""):
    # 1) choose the model
    if model_name == "":
        model_name = default_model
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
    if len(probs) != len(class_names):
        raise HTTPException(status_code=500,
                            detail=f"The model has {len(probs)} outputs but class_names has {len(class_names)} classes.")
    top3 = probs.argsort()[-3:][::-1]
    return {
        "model": model_name,
        "predictions": [
            {"class": class_names[i], "confidence": round(float(probs[i]), 4)}
            for i in top3
        ],
    }
