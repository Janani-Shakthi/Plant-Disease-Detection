# LeafLens — Plant Disease Detection

**LeafLens** is an image-based plant leaf disease classification application built with **Python, Streamlit, OpenCV, TensorFlow/Keras and a convolutional neural network (CNN)**.

Upload a leaf image to receive a model-generated prediction for one of the three disease classes supported by the trained model, along with educational information to help interpret the result.

## Live demo

🌿 **Try LeafLens:** https://leaflens-plantcare.streamlit.app/

The application is deployed on Streamlit Community Cloud.

## Application screenshots

### Home and image upload

![LeafLens home screen and image upload](screenshots/leaflens-homepage.webp)

### Disease analysis report

![LeafLens disease analysis report](screenshots/leaflens-analysis-report.webp)

## Supported disease classes

| Plant | Model class | Disease label |
|---|---|---|
| Corn | `Corn-Common_rust` | Common rust |
| Potato | `Potato-Early_blight` | Early blight |
| Tomato | `Tomato-Bacterial_spot` | Bacterial spot |

**Scope:** The classifier supports only these three classes. It is not a general-purpose plant disease detector and may not recognise other crops or diseases.

## Application features

- LeafLens-branded interface with a responsive layout.
- Upload a leaf image for analysis.
- Preview the selected image before running the analysis.
- Display the model's predicted disease class and related educational guidance.
- Show a disease-specific Field Note.
- Start a new scan and clear the previous analysis.
- Provide a screening disclaimer to encourage responsible interpretation.

## How it works

1. The user uploads a leaf photograph.
2. The application decodes the image and resizes it to 256 × 256 pixels.
3. The image is prepared using the preprocessing convention from the original training code (division by 225.0).
4. The trained Keras CNN predicts scores for the three configured classes.
5. LeafLens displays the highest-scoring class and relevant educational information.

The model's output scores are not calibrated probabilities and should not be interpreted as diagnostic certainty.

## Technology stack

- **Python** — application language
- **Streamlit** — interactive web application
- **TensorFlow / Keras** — CNN model loading and inference
- **OpenCV** — image decoding and resizing
- **NumPy** — numerical processing

The repository also includes training and visualisation scripts using Pandas, Matplotlib and scikit-learn.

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
├── screenshots/
│   ├── leaflens-homepage.webp
│   └── leaflens-analysis-report.webp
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

The Streamlit application loads the trained model at `dataset/disease.h5`. Other model artefacts are retained in the repository; review their relationship before changing or removing them.

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/Janani-Shakthi/Plant-Disease-Detection.git
cd Plant-Disease-Detection
```

### 2. Create and activate a virtual environment

Python 3.11 is the version used for the Streamlit Community Cloud deployment.

**Windows (Command Prompt):**

```cmd
py -3.11 -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`).

## Model and dataset notes

- The inference application uses `dataset/disease.h5`.
- The training code defines a three-class CNN.
- The model input size is 256 × 256 pixels.
- The original training preprocessing divides image arrays by 225.0; the inference path follows that convention.
- Dataset folders contain class-labelled leaf images used by the project.

Model performance metrics should only be published after reviewing the original evaluation results and reproducing the evaluation procedure. Training or validation results do not guarantee real-world accuracy.

## Responsible use

LeafLens is an educational machine-learning screening prototype, not a confirmed diagnostic system. Predictions may be incorrect, particularly with blurry images, mixed symptoms, unfamiliar crops, lighting differences or diseases outside the supported classes.

Do not make pesticide, treatment or crop-loss decisions based only on a LeafLens prediction. Seek confirmation from a qualified agricultural professional or local extension service.

## Future improvements

- Add automated tests for image preprocessing and prediction handling.
- Evaluate the model on a separate, representative test dataset.
- Expand crop and disease coverage only with suitable labelled data and model retraining.
- Continue improving accessibility and the clarity of disease-care information.

---

**Built with Python, Streamlit and CNN-based image classification.**
