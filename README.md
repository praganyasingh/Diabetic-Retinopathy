# DR Screening: Explainable AI for Diabetic Retinopathy (Rural Focus)

A diabetic retinopathy (DR) screening tool for low-resource settings.

- **Model:** EfficientNet-B0 (224×224), binary output: *Referable DR* or *Not Referable*
- **Training data:** EyePACS-derived dataset (`trainLabels.csv`, `valid.csv`, `test.csv`)
- **Test data:** Messidor (a different hospital and camera, so the test score reflects real-world generalization)
- **Also included:** image-quality gate, Grad-CAM explainability, symptoms/treatment/complications per result, age/gender analytics dashboard, village → PHC → hospital referral network

This is a screening aid, not a diagnosis. Every result needs confirmation by an ophthalmologist.

## 1. Setup

```bash
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # Mac/Linux
pip install -r requirements.txt
```

## 2. Put your data in place

```
data/raw/
├── eyepacs/
│   ├── trainLabels.csv
│   ├── valid.csv
│   ├── test.csv
│   ├── train/        <- images listed in trainLabels.csv
│   ├── valid/        <- images listed in valid.csv
│   └── test/         <- images listed in test.csv
└── messidor/
    ├── messidor_data.csv
    └── images/       <- Messidor images
```

If all your EyePACS images are in one folder instead, point all three `--*-images` flags below to that same folder.

## 3. Prepare the data

**Train and validation (EyePACS).** Your three CSVs are already split, so this maps each one directly to its split without re-splitting:

```powershell
python scripts/prepare_presplit_dataset.py --train-csv data/raw/eyepacs/trainLabels.csv --train-images data/raw/eyepacs/train --val-csv data/raw/eyepacs/valid.csv --val-images data/raw/eyepacs/valid --test-csv data/raw/eyepacs/test.csv --test-images data/raw/eyepacs/test
```

Paste it as a single line. (PowerShell does not accept `^` or `\` to continue a line.)

What it does:
- Resizes and enhances every image and drops unreadable or very poor-quality ones.
- Handles your filename quirks: the double dot (`..jpg`), the `_shear0` augmented images, and the `X_`/`Y_` prefixes in `test.csv`.
- Prints how many patients appear in more than one split (so you know how clean the provider's split is).
- Writes `test.csv` to `data/processed/eyepacs_holdout/`, not to the test set, because Messidor is the real test set. Add `--test-as train` to train on those images too, or `--test-as skip` to ignore them.

**Test (Messidor).** First check the column names in your file:

```bash
python scripts/prepare_messidor_test.py --csv data/raw/messidor/messidor_data.csv --images data/raw/messidor/images --list-columns
```

Then run it. If the columns are auto-detected, no extra flags are needed. Otherwise pass `--id-col` and `--grade-col`:

```bash
python scripts/prepare_messidor_test.py --csv data/raw/messidor/messidor_data.csv --images data/raw/messidor/images
```

Messidor is graded 0–3, so the script converts it to the project's binary label: grade 2 or higher (moderate or worse) = Referable. Use `--referable-min-grade 1` to treat any DR as referable.

**Test set from a folder-style Kaggle dataset (alternative).** If you only have the Kaggle dataset `binary-classification-data-aptos-and-messidor` (images in `class_0` / `class_1` folders, no usable CSV), extract it to `data/raw/aptos_messidor` and run:

```powershell
python scripts/prepare_folder_test.py --root data/raw/aptos_messidor
```

This dataset mixes APTOS and Messidor images, so describe it in your write-up as an external test set from other sources than EyePACS, not as Messidor alone. Confirm on its Kaggle page what `class_1` means.

## 4. Train and evaluate

```bash
python -m src.train
python -m src.evaluate
```

- `train` fine-tunes EfficientNet-B0, balances the two classes during sampling, and saves the checkpoint with the best validation Cohen's kappa to `models/trained/dr_model_best.pth`. On a free Colab GPU, expect roughly 20–60 minutes for 25 epochs.
- `evaluate` scores the model on the Messidor test set and reports the confusion matrix, precision/recall, kappa, and the clinically important numbers: **referable-DR sensitivity and specificity**.

## 4b. Real referral network (rural areas near Bangalore)

By default the referral network is synthetic. To use real facilities and villages, run this once (needs internet):

```powershell
pip install requests
python scripts/fetch_osm_facilities.py
```

It writes `data/referral/facilities.csv` and `data/referral/villages.csv` from OpenStreetMap. **Open both files and clean them**: delete wrong rows, add missing PHCs and eye hospitals by hand (cross-check with the Karnataka NHM/HMIS facility list). Restart the backend and the app switches to real data automatically. Distances are estimated road km, and the links follow village -> nearest PHC -> nearest hospital -> eye centre. They are not observed patient flows, so say so in your report.

## 5. Run the app

Backend, from the project root:

```bash
uvicorn backend.main:app --reload
```

Frontend, in a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Upload a fundus image with the patient's age and gender (and optionally their village). If the model isn't trained yet, the app still runs the image-quality check and tells you to train first.

## 6. Demo tips

- Analyze 8–10 images with varied ages before the demo so the Analytics tab has data.
- Include one blurry or dark photo to show the quality gate rejecting it.
- State clearly that this is a screening aid, not a diagnosis.

## Project structure

```
dr-screening-system/
├── data/raw/, data/processed/
├── models/trained/            # trained checkpoint
├── outputs/                   # heatmaps, overlays, PDF reports (created at runtime)
├── scripts/
│   ├── prepare_presplit_dataset.py   # EyePACS train/val (and optional holdout)
│   └── prepare_messidor_test.py      # Messidor test set
├── src/
│   ├── config.py, preprocessing.py, quality_check.py, patient_id.py
│   ├── model.py, dataset.py, train.py, evaluate.py
│   ├── gradcam.py, clinical_info.py, report.py, inference.py
│   ├── analytics_store.py, referral_network.py
├── backend/main.py            # FastAPI
└── frontend/                  # React (Vite)
```

## Notes for your write-up

**Why binary, not 5 grades?** Your dataset only has 0/1 labels (not referable / referable). This also matches how many deployed screening tools work, since the decision a health worker needs is "refer or don't". The limitation: the model can't say how severe a referable case is or how urgent. The clinical guidance in `src/clinical_info.py` says this explicitly and leaves staging to the ophthalmologist.

**Why Messidor for testing?** Testing on more EyePACS images only shows the model works on EyePACS. A different dataset shows whether it generalizes to other cameras and populations, which matters for a rural clinic.

**Why kappa for choosing the best checkpoint?** Plain accuracy rewards always predicting the majority class. Kappa discounts that.

**Why check patients across splits?** Each patient has two eyes (`_left`, `_right`) that look alike. If one eye is in training and the other in validation, scores look better than they should. The prep script reports any overlap in the provided split.

**Explainability.** Grad-CAM shows where the model looked. A second "bright regions" overlay is included but clearly labeled as an unvalidated heuristic. It is not a lesion detector.

**Image-quality gate.** Runs before the model, so a blurry, dark, or glared photo is rejected instead of getting a confident-looking result.

**Referral network.** `src/referral_network.py` builds a village → PHC → hospital graph with `networkx`: shortest-path routing for referable patients, betweenness centrality to find overloaded PHCs, and community detection for screening-camp catchment areas. The graph is **synthetic** (invented names and distances). Replace it with real facility data before using it for anything beyond a demo.

**No email feature.** Reports are downloaded directly. If you add emailing later, load credentials from environment variables, never from source code.
