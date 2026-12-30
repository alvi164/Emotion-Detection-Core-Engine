# Emotion Detection Core Engine

Real-time facial emotion recognition experiments with TensorFlow/Keras,
OpenCV, and DeepFace.

> **Honest scope:** This repository contains **two different inference
> paths** (see below). They are easy to confuse, and earlier versions of
> this README implied the webcam demo used the locally trained model when
> it did not. No accuracy or performance metric is claimed anywhere in this
> repository, because none has been measured and recorded yet.

## Two inference paths

| Script | Model used | Notes |
| --- | --- | --- |
| `final_detection.py` | DeepFace pretrained emotion model | Does **not** load `emotion_model.h5`. DeepFace downloads its own weights on first run. |
| `test_webcam.py` | Locally trained CNN (`emotion_model.h5`) | Despite the filename, this is the trained-model webcam inference script, not an automated test. Uses an OpenCV Haar cascade for face detection. |
| `train_model.py` | Trains the custom CNN | Reads `data/train` and `data/test`, saves `emotion_model.keras` plus a legacy `emotion_model.h5`. |

Emotion classes for the custom CNN (folder-name order; verify against the
`class_indices` logged by `train_model.py`): angry, disgust, fear, happy,
neutral, sad, surprise.

## Ethics, consent, and privacy

- Facial emotion inference is imperfect and context-dependent. Predictions
  are guesses about facial expression, not reliable readings of a person's
  feelings, and they can be biased across age, skin tone, culture, and
  disability.
- Only run this on people who have consented to being analysed, and do not
  use it for surveillance, hiring, education, policing, or other
  high-stakes decisions about people.
- **Gender inference is disabled by default.** `final_detection.py`
  previously displayed a DeepFace gender prediction; inferring gender from
  a face is error-prone and can misgender people, so it now requires
  explicitly setting `ENABLE_GENDER_INFERENCE = True` in that file, which
  is discouraged without a considered, consented use case.
- Webcam frames are processed locally by these scripts; nothing here
  uploads frames anywhere. If you add recording or upload features, get
  explicit consent first and document retention.

## Dataset

Images are expected under `data/train/<class>/` and `data/test/<class>/`
(see [`data/README.md`](data/README.md)).

**The dataset source is currently undocumented.** No dataset name, licence,
or consent/collection details are recorded in this repository, and it
should not be assumed to be any particular public benchmark. This must be
documented in `data/README.md` before the dataset or weights trained on it
are redistributed.

## Results / metrics

None recorded yet. Before quoting any accuracy, evaluate on a held-out set
that was not used for training or checkpoint selection, and record the
metric, split sizes, date, and exact model file here.

## Requirements and installation

Python 3.10–3.12 is recommended for TensorFlow compatibility.

1. Clone the repository:

   ```bash
   git clone https://github.com/alvi164/Emotion-Detection-Core-Engine.git
   cd Emotion-Detection-Core-Engine
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # macOS/Linux: source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

   For linting only (no TensorFlow needed):

   ```bash
   pip install -r requirements-dev.txt
   ruff check .
   ```

## Usage

Train the custom CNN (optional; needs the dataset in `data/`):

```bash
python train_model.py
```

Run DeepFace pretrained-model inference:

```bash
python final_detection.py
```

Run locally trained CNN inference (needs `emotion_model.h5`):

```bash
python test_webcam.py
```

Press `q` in the video window to exit either inference script.

## Project structure

```text
Emotion-Detection-Core-Engine/
├── data/
│   ├── README.md            # Dataset layout + provenance TODO
│   ├── train/<class>/       # Training images (source undocumented)
│   └── test/<class>/        # Validation/test images
├── emotion_model.h5         # Trained weights (~28 MB, tracked in Git; see below)
├── train_model.py           # Train the custom CNN
├── test_webcam.py           # Inference with the trained CNN
├── final_detection.py       # Inference with DeepFace pretrained model
├── requirements.txt
├── requirements-dev.txt
├── .gitignore
├── .gitattributes           # Git LFS rules for future model weights
└── LICENSE                  # MIT (code only; dataset licence undocumented)
```

## Model file and Git LFS

`emotion_model.h5` (~28 MB) is currently committed directly to Git, which
bloats every clone. It has deliberately **not** been deleted, because users
need it to run `test_webcam.py` and deleting it without a replacement
download would break them.

Recommended manual migration (repository owner):

1. Upload `emotion_model.h5` as a GitHub Release asset (or migrate it to
   Git LFS with `git lfs migrate import --include="*.h5"`, which rewrites
   history and requires a force-push — coordinate before doing this).
2. Update this README with the download link and checksum.
3. Only then remove the file from the repository in a follow-up commit.

`.gitignore` already ignores new `*.h5` / `*.keras` weights and
`.gitattributes` routes future weights through Git LFS; neither untracks
the existing file. The previously committed `.vs/` Visual Studio state and
the misnamed `EmotionProject.gitignore` should likewise be removed in a
follow-up (snapshot pushes cannot delete files); `.gitignore` now covers
`.vs/` so it will not come back.

## Author

Developed by [Syad Mehedi Hasan Alvi (alvi164)](https://github.com/alvi164).

Issues and pull requests are welcome, especially dataset-provenance
documentation and a properly measured evaluation.
