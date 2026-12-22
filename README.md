# Fresh vs Rotten Produce Classification

Course: DSC 311 - AI Skills Projects (Fall 2026)

## Description
This project classifies images of fruits and vegetables as **fresh or rotten** using deep learning and computer vision. The task has **18 classes**: fresh and rotten versions of apples, bananas, bitter gourd, capsicum, cucumber, okra, oranges, potato and tomato.

We compare two baselines trained from scratch (an MLP and a Custom CNN) with several pretrained models (transfer learning) under the **same data split, seed, input size, batch size and number of epochs**, so the comparison is fair. We also explain the predictions with Grad-CAM and provide a FastAPI service with a small web front end (including a real-time camera mode) and a quantization experiment.

## Dataset
- **Source:** Fresh and Rotten Fruits and Vegetables dataset from Kaggle: *(put the Kaggle link here)*
- **Classes:** 18 (see above). The images come in `Train` and `Test` folders.
- **Cleaning (important):**
  - The original dataset contains pre-made augmented copies (`rotated_by_`, `saltandpepper_`, `translation_`, `vertical_flip_`) of the same images in both Train and Test. We removed them to avoid data leakage.
  - We removed exact duplicate images (MD5 hash) and fixed folder names with spelling mistakes (`patato`, `tamto`).
  - Result: 30,357 images became **13,725** images.
- **Split:** we merged Train and Test and created our own **stratified 70 / 15 / 15** split (train / validation / test) with `seed = 42`. The split is saved in `data/split_train.csv`, `data/split_val.csv` and `data/split_test.csv`, and all models use these files.
- **Class imbalance:** the biggest class (`freshtomato`, 1857 images) is about 9 times bigger than the smallest (`freshoranges`, 206 images). We use **class weights** and report **macro-F1**.
- The images are not uploaded to GitHub because of their size. Download them from Kaggle and put them in `data/`.

## Project Structure
```
Project_Ai/
├── api/
│   ├── app.py         FastAPI service
│   ├── test_api.py    simple test client
│   └── static/
│       └── index.html Small front end (upload + live camera)
├── scripts/
│   └── quantize.py    TFLite quantization experiment
├── data/          split_*.csv files (images are not uploaded)
├── docs/          result tables (CSV) and figures
├── models/        saved models (download link below) and class_names.json
├── notebooks/     one notebook per model + shared and comparison notebooks
├── requirements.txt
└── README.md
```

## Notebooks
| Notebook | Content |
|---|---|
| `00_data_and_baselines.ipynb` | Data cleaning, EDA, split, OpenCV technique (CLAHE / HSV), data pipeline, MLP and Custom CNN baselines |
| `01_vgg16.ipynb` | VGG16 |
| `02_resnet50.ipynb` | ResNet50 |
| `03_mobilenet.ipynb` | MobileNetV2 |
| `04_efficientnetb0.ipynb` | EfficientNetB0 |
| `05_inceptionv3.ipynb` | InceptionV3 |
| `07_comparison.ipynb` | Reads all result files and builds the final comparison table and figures (`docs/comparison_table.csv`) |

*(Edit this table to match the notebook file names that are in the repository.)*

Each pretrained model uses two steps: **feature extraction** (frozen base, train only the new head) and then **fine-tuning** (unfreeze the last block with a very small learning rate).

## Experimental Setup
| Setting | Value |
|---|---|
| Library | TensorFlow / Keras |
| Random seed | 42 |
| Input size | 224 x 224 x 3 |
| Batch size | 32 |
| Feature extraction | 5 epochs, Adam, learning rate 1e-3 |
| Fine-tuning | 5 epochs, Adam, learning rate 1e-5 |
| Baselines | 5 epochs (`EPOCHS_BASE`), Adam |
| Loss | Sparse categorical cross-entropy |
| Augmentation (train only) | Horizontal flip, rotation, brightness, contrast |
| Imbalance handling | Class weights (from the training set only) |

## How to Run
1. Clone the repository and install the requirements:
   ```
   git clone https://github.com/Fatmahassan79-cs/Project_Ai.git
   cd Project_Ai
   pip install -r requirements.txt
   ```
2. Download the dataset from Kaggle (link above) and put it in `data/`.
3. Run `notebooks/00_data_and_baselines.ipynb` first. It creates the `split_*.csv` files that all the other notebooks use.
4. Run the model notebooks (`01` to `05`) in any order, then `07_comparison.ipynb`. Training is much faster on a GPU (for example Google Colab). If the image paths in the CSV files are different on your computer, set `DATA_ROOT` in the data cell of each notebook.
5. Each notebook saves its results in `docs/` and its model in `models/`.
6. (Optional) Start the web app and API, see the next section.

## Results
*(Fill this table after running the notebooks. Copy it from the comparison table in the notebooks.)*

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Parameters | Training time (s) | Inference (ms/image) |
|---|---|---|---|---|---|---|---|
| MLP | | | | | | | |
| Custom CNN | | | | | | | |
| VGG16 | | | | | | | |
| ResNet50 | | | | | | | |
| MobileNetV2 | | | | | | | |
| EfficientNetB0 | | | | | | | |
| InceptionV3 | | | | | | | |

**Best model:** *(name, and why: accuracy compared with size and speed)*

*(Add the comparison plot and the confusion matrix of the best model here, for example `![comparison](docs/comparison.png)`.)*

## Explainability (Grad-CAM)
*(Add Grad-CAM examples of correct and wrong predictions here, and write what the model looks at, for example the spots or the color change on the rotten produce.)*

## Bonus Features

| Bonus | Where | Status |
|---|---|---|
| FastAPI backend | `api/app.py` | Done |
| Small front end | `api/static/index.html` | Done |
| Real-time | "Start live camera" button in the front end | Done |
| Quantization | `scripts/quantize.py` | Done *(add the results below)* |

### FastAPI backend and front end
The service loads every `.keras` file in `models/` once at startup and returns the top 3 classes for an image. Run it from the project root:

```
python -m uvicorn api.app:app --reload
```

- `http://127.0.0.1:8000` opens the web page: choose a model, upload / drop / paste an image, and press **Classify**.
- `http://127.0.0.1:8000/docs` opens the Swagger page to test the API.
- Endpoints: `GET /health`, `GET /models`, `POST /predict` (optional `?model_name=resnet50`).
- The default model is the one with the best macro-F1 in `docs/comparison_table.csv` (or set the `DEFAULT_MODEL` environment variable).

*(Add a screenshot of the web page here, for example `![front end](docs/frontend.png)`.)*

### Real-time camera
Press **Start live camera** in the web page. The browser sends a frame to `/predict` about every 0.3 second and shows the prediction live. The camera needs `localhost` or HTTPS and the browser permission.

### Quantization
```
python scripts/quantize.py efficientnetb0
```
It converts the model to TFLite (dynamic range and float16) and compares size, accuracy and speed on 300 test images. Results are saved in `docs/quantization_efficientnetb0.csv`.

| Version | Size (MB) | Accuracy | ms / image |
|---|---|---|---|
| Original `.keras` | | | |
| TFLite dynamic range | | | |
| TFLite float16 | | | |

## Saved Models
The trained models are not uploaded to GitHub because the files are large.
**Download link:** *(put the Google Drive link here)* and put the files in the `models/` folder.

## Team Members and Roles
| Member | Student ID | Role |
|---|---|---|
| | | Data and preprocessing (cleaning, EDA, split, OpenCV) and baselines |
| | | VGG16 |
| | | ResNet50 |
| | | MobileNetV2 |
| | | EfficientNetB0 |
| | | InceptionV3, FastAPI, front end, comparison notebook |

*(Write the real names and make the roles match the Git commit history. Delete extra rows if the team has fewer members.)*

## Limitations
- Imbalanced classes: the small classes have fewer test images, so their metrics are less stable.
- Each model was trained once with one seed, so there are no confidence intervals.
- The number of epochs is small to keep the same budget for all models and to fit on Google Colab.
- The images are mostly clean images of a single item, so results may be lower on real photos.
