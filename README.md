# Animal Disease Image Classifier — Streamlit project

## What this project does
- Trains a multi-class image classifier from your own labeled animal-condition images.
- Uses transfer learning (MobileNetV2) and saves a trained `.keras` model.
- Provides a Streamlit interface to upload an image and see the top three predicted labels.
- Optionally uses Gemini API to generate general educational care information.

**Important terminology:** this is image-based classification, not a forecast of future disease. It cannot diagnose an animal. It does not prescribe medicines or doses. A veterinarian must confirm any suspected condition and select treatment.

## 1. Install
Use Python 3.10 or 3.11 in a virtual environment.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## 2. Prepare the dataset
Put labeled images in this structure. Folder names become the model's classes.

```text
dataset/
  train/
    Dental_Disease_in_Cat/
    Dental_Disease_in_Dog/
    Distemper_in_Dog/
  validation/
    Dental_Disease_in_Cat/
    Dental_Disease_in_Dog/
    Distemper_in_Dog/
```

Add all classes you intend to recognize, not just the three examples. The train and validation folders must contain exactly the same class folder names. Use a stratified split where possible; keep images of the same animal or same photo session in only one split to reduce leakage. Aim for varied, correctly labeled images from reliable sources, and check dataset licenses/consent.

## 3. Train the model manually
```bash
python train_model.py
```
The script writes:
- `models/animal_disease_model.keras`
- `models/class_names.json`
- `models/best_model.keras`

Training requires internet access the first time to download ImageNet MobileNetV2 weights. For offline training, change `weights="imagenet"` to `weights=None` (accuracy may be lower and more data may be required).

## 4. Run Streamlit
```bash
streamlit run app.py
```
Upload a JPG/PNG/WebP image. The model must be trained first. Without model files, the app deliberately refuses to show predictions; it does not create random placeholder predictions.

## 5. Gemini API (optional)
The API is only for general educational care information. The app will still classify images without an API key.

Recommended: set the key as an environment variable:
```bash
# Windows PowerShell
$env:GEMINI_API_KEY="YOUR_KEY"
# macOS/Linux
export GEMINI_API_KEY="YOUR_KEY"
```
Or enter it in the app sidebar for a local test. Do not commit API keys to GitHub or share them in screenshots. For Streamlit Community Cloud, add a secret named `GEMINI_API_KEY` in app settings and adapt app.py to read `st.secrets` if desired.

## 6. Dataset and evaluation notes
- The sample class labels in the original uploaded app are a suggested label list only; no training images or trained weights were included.
- A model is only as reliable as its labels, dataset quality, class balance, and external validation.
- Review confusion matrix, per-class precision/recall/F1, sensitivity, specificity, and calibration. Do not rely on overall accuracy alone.
- Keep a separate test set that is not used for training or tuning.
- The app's displayed softmax score is not a clinically validated probability.
- Do not use this prototype for treatment decisions or emergency triage.

## 7. Suggested next improvements
1. Add a CSV upload for animal records (species, age, location, date, symptoms, confirmed diagnosis).
2. Build a separate time-series model for actual disease incidence forecasting. Image classification alone cannot forecast future outbreaks.
3. Add veterinarian-reviewed content and region-specific disease reporting.
4. Add authentication, audit logs, privacy controls, and model versioning before deployment.
