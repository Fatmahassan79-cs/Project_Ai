# Fresh vs Rotten Produce API

A small FastAPI service that classifies an image of a fruit or vegetable
(18 classes) as fresh or rotten, using the models trained in the notebooks.

## Setup
1. Download the saved models from the Google Drive link in `models/README.md`
   and put them in the `models/` folder (`*.keras` files and `class_names.json`).
2. Install the requirements:
   `pip install -r requirements.txt`

## Run
From the **main project folder** (not inside `api/`):

    uvicorn api.app:app --reload

To choose the default model: `set DEFAULT_MODEL=resnet50` (Windows) before running.

## Endpoints
| Method | Path | Description |
|---|---|---|
| GET | `/health` | Server status and the loaded models |
| GET | `/models` | The models you can choose |
| POST | `/predict` | Upload an image, returns the top 3 classes. Optional: `?model_name=vgg16` |

Open `http://127.0.0.1:8000/docs` to test it from the browser.

Example with curl:

    curl -X POST "http://127.0.0.1:8000/predict?model_name=resnet50" -F "file=@apple.jpg"

Example response:

    {"model": "resnet50",
     "predictions": [{"class": "rottenapples", "confidence": 0.93},
                     {"class": "freshapples", "confidence": 0.05},
                     {"class": "rottenbanana", "confidence": 0.01}]}

## Notes
- All models are loaded once when the server starts, not on every request.
- The images are resized to 224x224 and sent as values 0-255, because the
  preprocessing (rescaling) is inside the models.
