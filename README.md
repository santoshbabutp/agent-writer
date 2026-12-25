# Agent Writer — Hand Gesture Text & Mouse Controller

A real-time computer vision and deep learning web application that lets you **write English letters (`A–Z`, `a–z`) and digits (`0–9`) in the air** with your index finger using a standard webcam, convert them into editable text using a **CNN trained on all 62 EMNIST `byclass` classes**, and safely control your Windows cursor with **Air Mouse Mode**.

Built as a clean, practical student engineering project using **Python 3.11 · Flask · OpenCV · MediaPipe · PyTorch · ONNX Runtime · PyAutoGUI · SQLite**.

---

## Key Features

### 1. Real-Time Air Writing & Hand Tracking
- **Threaded MediaPipe Hand Tracking:** Runs 21-landmark detection in a background thread so Flask streaming stays responsive.
- **Indoor Webcam Reliability:** Includes automatic **low-light brightness boost** for detector input, **rotation-invariant + PIP joint-angle finger checks** (handles tilted/foreshortened hands), and **3-frame motion-blur grace** in `GestureStabilizer` so brief dropouts don't split strokes.
- **Live HUD Feedback:** Displays tracked skeleton, mode badge, FPS, and live finger-state pills (`T I M R P`).
- **Gestures (with full mouse/button alternatives):**
  - **Index Finger Up** — Draw smoothly (EMA-smoothed with jump protection)
  - **Two Fingers (Index + Middle)** — Erase strokes
  - **Open Palm** — Pause / lift pen
  - **Closed Fist (Hold 1.6s)** — Clear canvas with visual hold bar
- **Whiteboard Tools:** 6 pen colors, adjustable brush size, eraser, undo, clear, overlay toggle, and printable white-background PNG export.

### 2. 62-Class Character Recognition (`0–9`, `A–Z`, `a–z`)
- **Dataset:** Official NIST **EMNIST (`byclass` split)** — **all `697,932` training samples** and **`116,323` unseen test samples**, orientation-corrected (`transpose(1, 2)`) to upright left-to-right.
- **Model:** Custom 3-block **AirWriteCNN** (`48 → 96 → 192` channels, 6 conv layers + BatchNorm + Dropout2d + `512`-unit head), trained on CUDA with AMP fp16 and exported to **ONNX Runtime** (`6.25 MB`) for fast CPU inference.
- **Cursive / Running-Letter Augmentation:** Trained with italic shear (`±15°`), rotation (`±16°`), scale (`0.78–1.16`), shift (`±10%`), stroke-width variation (dilation/blur), and contrast jitter, followed by full-dataset cosine fine-tuning (`--resume`).
- **Smart Preprocessing:** Alpha-channel decoding for transparent RGBA canvases (full ink contrast across all pen colors), stray-speck connected-component filtering, **distance-transform stroke-width check** (prevents blotting closed loops like `A`, `B`, `4`, `6`, `8`, `9`), `20×20` aspect-preserving resize inside `28×28`, and center-of-mass alignment.
- **Hands-Free Auto-Predict:** Pause after writing (~`1.15s`) to recognize automatically (toggleable `Auto-Predict: ON/OFF`).
- **Case Filters & Corrections:** Filter between `All (0–9, A–Z, a–z)`, `Uppercase (A–Z)`, `Lowercase (a–z)`, `Letters (A–z)`, or `Digits (0–9)` to resolve look-alike pairs (`0/O/o`, `1/I/l`, `C/c`, `S/s`). Candidate chips and manual corrections preserve exact case.

### 3. Air Mouse Mode (Safety-First Cursor Control)
- Never activates automatically; requires clicking **Enable Air Mouse**.
- Active-zone coordinate mapping reaches screen edges cleanly while staying `2 px` inside physical corners to prevent accidental PyAutoGUI failsafe triggers.
- Gestures: Index (move), Pinch (left click), Hold Pinch `0.3s` (click & drag), Two Fingers (right click), Open Palm (pause), Fist (toggle pause/resume).
- **Safety:** Prominent **Emergency Stop** button (`Esc` hotkey), physical corner failsafe, click cooldowns, and jump protection.

### 4. Clean Offline Student-Project UI
- Lightweight light-theme web UI with horizontal tabs (`Air Writing`, `Air Mouse`, `History`, `Guide`), white graph-paper drawing canvas, status bar, and native system fonts (works fully offline with no external font CDN).
- Editable output panel with copy, space, backspace, `.TXT` export, and local **SQLite** session history.

---

## Verified Model Performance

Trained and evaluated on the official unseen **EMNIST `byclass` test set (`116,323` samples, 62 classes)** using `NVIDIA GeForce RTX 3050 A Laptop GPU`:

| Metric | Result |
| :--- | :---: |
| **Exact 62-Class Test Accuracy** (`0–9`, `A–Z`, `a–z`) | **87.48%** |
| **Case-Insensitive Test Accuracy** | **91.59%** |
| **Digits (`0–9`) Test Accuracy** | **96.03%** |
| **Clean Rendered Check — Unfiltered Top-3 Hit** | **62 / 62 (100.0%)** |
| **Clean Rendered Check — Mode-Filtered Exact** | **62 / 62 (100.0%)** |
| **Slanted / Italic ("Running") Letters Check** | **30 / 30 (100.0%)** |

> *Note:* In unfiltered 62-class mode, visually identical pairs (`C/c`, `O/o/0`, `S/s`, `V/v`, `W/w`, `X/x`, `Z/z`, `1/I/l`) cannot be separated without word context. Use the **Uppercase**, **Lowercase**, or **Digits** dropdown filter for 100% disambiguation.

---

## Project Structure

```text
AirWrite-AI/
├── app.py                     # Flask server & REST API endpoints
├── config.py                  # Centralized configuration & thresholds
├── requirements.txt           # Python 3.11 dependencies
├── run_tests.py               # Standalone automated test runner (23 checks)
├── verify_recognition.py      # 62-class + slanted/running-letter verification
├── LICENSE                    # MIT License
│
├── vision/
│   ├── hand_tracking.py       # MediaPipe wrapper (tasks & solutions API) + low-light boost
│   ├── gestures.py            # Distance + joint-angle finger classifier & grace stabilizer
│   ├── air_drawing.py         # Vector canvas, smoothing, undo, white-bg PNG export
│   ├── air_mouse.py           # Safe PyAutoGUI virtual cursor controller
│   └── camera.py              # Threaded webcam capture, HUD pills & Auto-Predict timer
│
├── recognition/
│   ├── preprocess.py          # RGBA alpha decode, speck filter & EMNIST 28x28 pipeline
│   ├── model.py               # AirWriteCNN PyTorch architecture (62 classes)
│   ├── train.py               # GPU trainer, cursive augmentation, --resume & ONNX export
│   └── predict.py             # ONNX Runtime / PyTorch inference with case filters
│
├── models/
│   ├── hand_landmarker.task   # Pretrained MediaPipe Hand Landmarker model
│   └── character_model/       # Trained weights (airwrite_cnn.onnx, .pt, classes.json, metrics.json)
│
├── database/
│   └── db.py                  # Thread-safe SQLite history & correction log
├── templates/index.html       # Clean light-theme student project interface
├── static/                    # CSS, JS controller & SVG logo
└── tests/                     # Automated unit & API integration tests
```

---

## Setup & Usage (Windows, Python 3.11)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the web app (pretrained 62-class model is already included in models/)
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

### Optional: Retrain from scratch / fine-tune
```powershell
# Stage 1: Balanced training with cursive/slant augmentation (431k samples)
python -m recognition.train --epochs 18 --batch-size 512 --max-per-class 10000 --min-per-class 4500

# Stage 2: Fine-tune on all 697,932 EMNIST byclass training samples
python -m recognition.train --resume --epochs 8 --batch-size 512 --lr 4e-4 --max-per-class 0 --min-per-class 0
```

### Run Verification & Tests
```powershell
python run_tests.py            # 23/23 standalone unit & API tests (no pytest required)
python verify_recognition.py   # 62-class + slanted/running-letter benchmark
pytest -v                      # Optional, if pytest is installed
```

---

## Keyboard Shortcuts
| Key | Action |
| :--- | :--- |
| `Enter` | Predict drawn character |
| `E` | Toggle Eraser |
| `Ctrl+Z` | Undo last stroke |
| `C` | Clear canvas |
| `Esc` | Close guide / Emergency Stop Air Mouse |

---

## Dataset Citation
Cohen, G., Afshar, S., Tapson, J., & van Schaik, A. (2017). *EMNIST: Extending MNIST to handwritten letters.* IEEE International Joint Conference on Neural Networks (IJCNN).
Source: https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip

## License
Released under the [MIT License](LICENSE).
