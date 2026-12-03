# Hand Sign AI

Real-time hand sign recognition and word composition using **MediaPipe Hands** (21 3D hand landmarks), **scikit-learn** (Random Forest), and **OpenCV**.

Designed with a modular Python architecture, typed configuration dataclasses, temporal prediction smoothing, and unit tests for sign-language alphabet workflows (e.g., SIBI, BISINDO, ASL, or custom static gestures).

---

## Demo

![Hand Sign AI Real-Time Demo](assets/demo.png)

---

## Key Features

- **Translation- & Scale-Invariant Features** — Shifts the 21 3D MediaPipe landmarks relative to the wrist (`landmark[0]`) and scales by max-absolute coordinate magnitude into a 63-dimensional vector in `[-1, 1]`.
- **Temporal Smoothing & Hold-to-Commit** — Uses a sliding-window majority vote with a confidence threshold and stability progress bar to prevent jitter and accidental duplicate letters.
- **Modular Package & CLI** — Clean separation between landmark extraction, dataset I/O, training/evaluation, prediction state machine, and OpenCV rendering.
- **Automated Evaluation Metrics** — Exports hold-out accuracy, per-class precision/recall/F1, and confusion matrices (`model/metrics.json`).
- **Unit-Tested Core Logic** — Core normalization, dataset serialization, classifier training, and prediction state-machine transitions are covered by `unittest`.

---

## Architecture

```text
Webcam Frame (BGR)
   │
   ▼
MediaPipe Hands ──► 21 × (x, y, z) Landmarks
                         │
                         ▼
               normalize_landmarks() ──► 63D Feature Vector
                         │
          ┌──────────────┴──────────────┐
          ▼                             ▼
   DatasetWriter (CSV)         RandomForestClassifier
          │                             │
          └──────► train.py ────────────┤
                                        ▼
                                 SignPredictor
                        (Confidence Filter + Sliding Window
                         + Stability Counter + Text Buffer)
                                        │
                                        ▼
                            OpenCV HUD & Text Output
```

---

## Project Structure

```text
hand-sign-ai/
├── assets/
│   └── demo.png          # Real-time inference preview screenshot
├── hand_sign_ai/
│   ├── __init__.py       # Public package exports
│   ├── __main__.py       # `python -m hand_sign_ai` entrypoint
│   ├── apps.py           # Webcam capture loops & OpenCV HUD rendering
│   ├── cli.py            # Unified argparse CLI (collect, train, run, info)
│   ├── config.py         # Typed configuration dataclasses
│   ├── dataset.py        # CSV dataset reader/writer & schema validation
│   ├── landmarks.py      # MediaPipe wrapper & 63D landmark normalization
│   ├── predictor.py      # Temporal smoothing & text-composition state machine
│   └── training.py       # Stratified training, evaluation, and model I/O
├── tests/
│   ├── test_dataset_and_training.py
│   ├── test_landmarks.py
│   └── test_predictor.py
├── collect_data.py       # Convenience wrapper for `hand_sign_ai collect`
├── train.py              # Convenience wrapper for `hand_sign_ai train`
├── run_realtime.py       # Convenience wrapper for `hand_sign_ai run`
├── pyproject.toml        # Project metadata, scripts, and tool configs
├── requirements.txt      # Runtime dependencies
└── .gitignore
```

---

## Getting Started

### Prerequisites

- **Python 3.11 or 3.12** (`mediapipe==0.10.14` does not yet support Python 3.13+)
- A working webcam for data collection and live inference

### Installation

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Or with [`uv`](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.11 .venv
uv pip install -r requirements.txt
```

---

## Usage

All workflows can be run either through the module CLI (`python -m hand_sign_ai <command>`) or the top-level convenience scripts.

### 1. Inspect Dataset Summary

```bash
python -m hand_sign_ai info
```

### 2. Collect Labeled Samples

Hold down any alphanumeric key (`a`–`z`, `0`–`9`) while holding the corresponding hand sign in front of the webcam. Aim for **150–300 samples per class** across varied angles, distances, and lighting conditions.

```bash
python collect_data.py
# or: python -m hand_sign_ai collect --camera 0 --data data/landmarks.csv
```

### 3. Train & Evaluate the Model

Runs an 80/20 stratified train/test split, trains a 300-tree `RandomForestClassifier`, prints the classification report, and saves the model (`model/hand_sign.joblib`) plus structured metrics (`model/metrics.json`).

```bash
python train.py
# or: python -m hand_sign_ai train --estimators 300 --test-size 0.2
```

### 4. Run Real-Time Inference

```bash
python run_realtime.py
# or: python -m hand_sign_ai run --min-confidence 0.6 --window 12 --confirm-frames 20
```

#### Real-Time Controls

| Key | Action |
| --- | --- |
| `SPACE` | Insert a space |
| `BACKSPACE` | Delete the last character |
| `C` | Clear the composed text |
| `ESC` | Exit the application |

---

## Baseline Results

Evaluated on the included landmark dataset (**11,214 samples**, **25 classes**, 80/20 stratified split — 8,971 train / 2,243 test):

| Metric | Score |
| --- | --- |
| **Test Accuracy** | **99.96%** |
| **Macro Avg F1** | **1.00** |
| **Weighted Avg F1** | **1.00** |

> Note: Single-user / single-session recordings can produce optimistic hold-out accuracy. Collecting samples across multiple speakers, backgrounds, and lighting setups improves real-world generalization.

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

---

## Future Improvements

- Add dynamic gesture recognition (e.g., `J`, `Z`, or full words) over frame sequences using an LSTM or 1D-CNN
- Support two-handed signs via multi-hand landmark concatenation
- Add an optional web interface (Streamlit or MediaPipe Tasks JS + WebRTC)
- Add text-to-speech playback and Indonesian/English word autocomplete
