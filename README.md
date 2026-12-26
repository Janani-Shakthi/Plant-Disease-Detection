# PlantCare AI — Plant Disease Detection

PlantCare AI is an image-based plant leaf classification project built with **Python, Streamlit, OpenCV, TensorFlow/Keras and a convolutional neural network (CNN)**.

The application accepts a leaf image and uses the project's existing trained CNN model to predict one of three supported disease classes. This repository preserves the original model architecture and training workflow while introducing a redesigned Streamlit interface.

> **Project status:** The PlantCare AI UI redesign is merged into the `main` branch. The updated application and dependency configuration have not yet been run on a local machine or deployment environment. Model-loading compatibility and prediction behaviour still require verification.

## Supported classes

| Plant | Model class | Disease label |
|---|---|---|
| Corn | `Corn-Common_rust` | Common rust |
| Potato | `Potato-Early_blight` | Early blight |
| Tomato | `Tomato-Bacterial_spot` | Bacterial spot |

The classifier is limited to these three classes. It should not be treated as a general-purpose plant disease detector.

## PlantCare AI interface

The redesigned interface includes:

- A clean agricultural-inspired green and cream visual theme.
- Image upload for JPG, JPEG and PNG files.
- An image preview before analysis.
- A clear prediction result with educational symptom notes.
- A view of the model's output scores for all three supported classes.
- Input validation and user-friendly error messages.
- A sidebar explaining supported crops and the basic workflow.

The displayed class score is the model's softmax output. It is **not a calibrated probability** and should not be interpreted as diagnostic certainty.

## How the application works

1. The user uploads a leaf photograph.
2. OpenCV decodes the image and resizes it to 256 × 256 pixels.
3. The image is converted to a batch and scaled using the same division-by-225 convention found in the original training code.
4. The trained Keras model predicts scores for the three configured classes.
5. The application displays the highest-scoring class and its educational description.

## Technology stack

- **Python** — application language
- **Streamlit** — web interface
- **TensorFlow / Keras** — CNN model loading and inference
- **OpenCV** — image decoding and resizing
- **NumPy** — numerical processing

The repository also includes training and visualization scripts using Pandas, Matplotlib and scikit-learn.

## Repository structure

```text
Plant-Disease-Detection/
├── app.py
├── dataset/
│   ├── Corn_Common_rust/
│   ├── Potato_Early_blight/
│   ├── Tomato_Bacterial_spot/
│   ├── disease.h5
│   ├── disease.json
│   └── disease_weights.h5
├── src/
│   ├── datapath.py
│   ├── logger.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── training.py
│   └── visualize.py
├── plot/
├── Processing_Logs/
├── Training_Logs/
├── Visualization_Logs/
├── plant_disease.h5
├── requirements.txt
├── runtime.txt
└── README.md
```

The Streamlit application loads `dataset/disease.h5`. The repository also contains `plant_disease.h5` and the model JSON/weights artifacts; their intended relationship should be reviewed before changing or removing them.

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/Janani-Shakthi/Plant-Disease-Detection.git
cd Plant-Disease-Detection
```

### 2. Create and activate a virtual environment

**Windows (Command Prompt):**

```cmd
py -3.10 -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3.10 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start PlantCare AI

```bash
streamlit run app.py
```

Streamlit will print a local URL in the terminal (normally `http://localhost:8501`). Open that address in your browser.

> **Compatibility note:** The dependency pins are a proposed baseline for the redesigned application, not a verified environment. The original saved H5 model was created with an older software stack. If Keras/TensorFlow reports a model-loading or serialization compatibility error, the model's original training environment must be identified and dependencies adjusted accordingly. No model retraining is required for the UI redesign itself.

## Model and dataset notes

- The inference model used by the app is `dataset/disease.h5`.
- The training script defines a three-class CNN and saves its model, JSON architecture and weights under `dataset/`.
- The training script uses a 256 × 256 image size and divides image arrays by 225. The redesigned inference path follows that preprocessing convention.
- The dataset folders provide the class-labelled leaf images used by the project.

Model performance figures should only be published after reviewing the original evaluation results and reproducing the evaluation procedure. A training or validation score is not a guarantee of real-world accuracy.

## Responsible use

PlantCare AI is an educational machine-learning prototype. Predictions can be wrong, especially for blurry images, mixed symptoms, unfamiliar crops, lighting differences or diseases outside the three supported classes. Do not make pesticide, treatment or crop-loss decisions based only on this result. Seek confirmation from a qualified agricultural professional or local extension service.

## Future improvements

- Verify the saved model and dependency compatibility in a clean environment.
- Add automated tests for image preprocessing and model output handling.
- Evaluate the model on a separate, representative test dataset.
- Expand crop and disease coverage only with suitable labelled data and retraining.
- Add verified disease-care guidance and accessibility improvements.
- Deploy the application after local and hosted smoke testing.

---

**Built as a plant disease classification project using Python, Streamlit and a CNN.**
