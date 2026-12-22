"""Small Streamlit front end for the Fresh vs Rotten Produce API.

1) Start the API:      python -m uvicorn api.app:app --reload
2) Start this page:    python -m streamlit run frontend/streamlit_app.py
"""
import requests
import streamlit as st

API = st.sidebar.text_input("API address", "http://127.0.0.1:8000")

st.title("Fresh vs Rotten Produce")
st.write("Upload a photo or take one with the camera, and the model tells you if it is fresh or rotten.")

# --- models list from the API ---
try:
    info = requests.get(f"{API}/models", timeout=5).json()
except Exception:
    st.error(f"Cannot reach the API at {API}. Start it first with: python -m uvicorn api.app:app --reload")
    st.stop()

models = info["available_models"]
model = st.sidebar.selectbox("Model", models, index=models.index(info["default_model"]))

# --- image input ---
tab_upload, tab_camera = st.tabs(["Upload", "Camera"])
with tab_upload:
    image = st.file_uploader("Image", type=["jpg", "jpeg", "png", "webp"])
with tab_camera:
    photo = st.camera_input("Take a photo")
image = photo or image

if image is not None:
    st.image(image, use_container_width=True)
    with st.spinner("Classifying..."):
        r = requests.post(f"{API}/predict", params={"model_name": model},
                          files={"file": (image.name, image.getvalue(), image.type)}, timeout=180)
    if r.status_code != 200:
        st.error(r.json().get("detail", "Request failed"))
    else:
        preds = r.json()["predictions"]
        top = preds[0]
        rotten = top["class"].startswith("rotten")
        label = f"{'Rotten' if rotten else 'Fresh'} {top['class'].removeprefix('fresh').removeprefix('rotten')}"
        (st.error if rotten else st.success)(f"{label}  ({top['confidence']*100:.1f}%)")
        for p in preds:
            st.write(f"{p['class']}  -  {p['confidence']*100:.1f}%")
            st.progress(min(max(p["confidence"], 0.0), 1.0))
