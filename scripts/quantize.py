"""Post-training quantization: .keras -> TFLite (dynamic range and float16).

Run from the project root:
    python scripts/quantize.py efficientnetb0
Compares size, test accuracy and inference time against the original model.
"""
import sys, time, os
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from pathlib import Path

name = sys.argv[1] if len(sys.argv) > 1 else "efficientnetb0"
N = 300            # test images used for the comparison
IMG = 224

model = tf.keras.models.load_model(f"models/{name}.keras")

def convert(float16=False):
    c = tf.lite.TFLiteConverter.from_keras_model(model)
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    if float16:
        c.target_spec.supported_types = [tf.float16]
    return c.convert()

variants = {"dynamic_int8": convert(False), "float16": convert(True)}
for k, blob in variants.items():
    open(f"models/{name}_{k}.tflite", "wb").write(blob)

# test sample (same split as the notebooks)
df = pd.read_csv("data/split_test.csv")
path_col = next(c for c in ("path", "filepath", "file_path", "image_path") if c in df.columns)
classes = __import__("json").load(open("models/class_names.json"))
df = df.sample(min(N, len(df)), random_state=42)

ROOT = Path(__file__).resolve().parent.parent

def fix_path(p):
    p = str(p).replace("\\", "/")

    while p.startswith("../"):
        p = p[3:]

    return str(ROOT / p)

df[path_col] = df[path_col].apply(fix_path)

print(df[path_col].head())


df[path_col] = df[path_col].apply(fix_path)
df[path_col] = df[path_col].str.replace( "../", "", regex=False)
print("Image exists:", os.path.exists(df[path_col].iloc[0]))

X = np.stack([np.array(Image.open(p).convert("RGB").resize((IMG, IMG)), dtype="float32") for p in df[path_col]])
y = np.array([classes.index(l) for l in df["label"]])

rows = []
t = time.time()
pred = model.predict(X, verbose=0).argmax(1)
dt = (time.time() - t) / len(X) * 1000
rows.append(("original .keras", os.path.getsize(f"models/{name}.keras") / 1e6, (pred == y).mean(), dt))

for k, blob in variants.items():
    it = tf.lite.Interpreter(model_content=blob)
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    out = []; t = time.time()
    for x in X:
        it.set_tensor(i["index"], x[None].astype(i["dtype"]))
        it.invoke()
        out.append(it.get_tensor(o["index"])[0].argmax())
    dt = (time.time() - t) / len(X) * 1000
    rows.append((k, len(blob) / 1e6, (np.array(out) == y).mean(), dt))

res = pd.DataFrame(rows, columns=["version", "size_mb", "accuracy", "ms_per_image"]).round(3)
print(res.to_string(index=False))
res.to_csv(f"docs/quantization_{name}.csv", index=False)
