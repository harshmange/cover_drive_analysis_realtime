
# Cover Drive Analysis (Realtime)

This repo provides a **realtime cover-drive analysis** tool using YOLO Pose. It draws **per-frame skeleton overlays**, shows **live metrics & cues**, and produces a **final multi-category evaluation** averaged **only across frames predicted as "drive"** by your SVM classifier.

## Deliverables
- `cover_drive_analysis_realtime.py` (main script)
- `output/`
  - `annotated_video.mp4` (full-length with overlays)
  - `evaluation.json` (scores + feedback)
- `requirements.txt`
- `README.md` (this file)

## What it does
- Processes the entire video and writes **one** annotated output.
- **Per-frame overlays** (pose + 3 live metrics):
  - Elbow angle (°)
  - Head-over-front-knee deviation (% of player height)
  - Spine lean (° from vertical)
- **Feedback cues** per frame:
  - ✅ Good elbow elevation
  - ❌ Head not over front knee
  - ✅/❌ Balanced spine lean
- **End-of-video evaluation (1–10)** with actionable feedback for:
  - Footwork (stability proxy via ankle variance)
  - Head Position (head over knee consistency)
  - Swing Control (elbow elevation quality)
  - Balance (spine stability)
  - Follow-through (smoothness proxy via elbow variance)
- **Robust to missing detections** (frames without a person are handled safely).

## Setup

> **GPU users (recommended)**: install a CUDA-enabled PyTorch wheel matching your driver/runtime.
>
> Example for CUDA **12.1**:
> ```bash
> pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
> ```

1. Create & activate a virtualenv (optional but recommended)
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # (Linux/macOS)
   # or
   .venv\Scripts\activate    # (Windows PowerShell)
   ```

2. Install requirements
   ```bash
   pip install -r requirements.txt
   ```

3. Place the following files in the project root:
   - `yolov8m-pose.pt` (pose model weights)
   - `data.csv` (same features used in SVM training; has a 'labels' column)
   - `model.pkl` (your trained SVM model)

## Run

```bash
python cover_drive_analysis_realtime.py --video path/to/input.mp4
```

Outputs:
- `output/annotated_video.mp4`
- `output/evaluation.json`

Optional CLI overrides:
```bash
python cover_drive_analysis_realtime.py --video input.mp4 --weights yolov8m-pose.pt --data data.csv --svm model.pkl --output output
```

## Scoring & Feedback (for a *drive* only)

The script classifies each frame using your SVM and **only averages frames predicted as `"drive"`**. Key heuristics (tunable in the script):

- **Elbow angle** ideal window: **110–130°**
- **Head-over-knee deviation**: **≤ 2%** of player height
- **Spine lean** stable window: **5–25°** (and low variance)

### Categories (1–10)
- **Swing Control**: closeness of elbow angle to the ideal window
- **Head Position**: how often the head is over the front knee (low deviation %)
- **Balance**: stability of spine lean (lower variance → higher score)
- **Footwork**: proxy via normalized front-ankle movement variance (lower is better)
- **Follow-through**: proxy via elbow-angle smoothness/variance

Each category includes **1–2 actionable feedback lines** in `evaluation.json`.

## Assumptions / Limitations
- Uses **COCO-17** keypoints. If your weights include toes/heels, you can extend metrics.
- Bat tracking is **not included**.
- Heuristics are **coaching-inspired** and may need tuning for your camera and players.
- SVM must match `data.csv` feature layout (flattened keypoints used here as features).

## Reproducibility Tips
- Pin exact versions in `requirements.txt` if needed for your environment.
- Use a fixed `yolov8m-pose.pt` revision.
- Ensure you install the **CUDA-enabled** PyTorch wheel to use a GPU; otherwise CPU is used automatically.

## Troubleshooting
- **No GPU detected**: install the correct CUDA PyTorch wheel (see GPU note above) and ensure `nvidia-smi` works.
- **No person detected**: the script still outputs video, marking frames as "No person detected".
- **SVM errors**: ensure `model.pkl` expects the same feature vector as created here (flattened `(num_kpts*2,)`).
