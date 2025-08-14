#!/usr/bin/env python3
"""
cover_drive_analysis_realtime.py
- Processes a full video
- Draws pose skeleton overlays on each frame
- Displays live metrics (Elbow angle, Head-over-knee deviation %, Spine lean)
- Shows feedback cues (✅/❌) based on thresholds
- Classifies frame as one of the known classes (expects SVM + scaler from data.csv/model.pkl)
- Averages metrics ONLY over frames predicted as "drive"
- Saves annotated video to ./output/annotated_video.mp4
- Saves final multi-category evaluation with feedback to ./output/evaluation.json
"""

import os
import cv2
import json
import math
import argparse
import warnings
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO
from sklearn.preprocessing import StandardScaler
import joblib

warnings.filterwarnings("ignore")

# -----------------------------
# Config (can be overridden via CLI for paths)
# -----------------------------
WEIGHTS_PATH = "./yolov8m-pose.pt"
DATA_CSV = "./data.csv"       # used to fit scaler identically to training
SVM_MODEL = "./model.pkl"     # trained frame-level classifier
CLASSES = ["pullshot", "legglance-flick", "sweep", "drive"]
INFER_SIZE = (640, 640)
OUTPUT_DIR = "./output"
ANNOTATED_VIDEO_NAME = "annotated_video.mp4"
EVAL_NAME = "evaluation.json"

# Ideal thresholds for a classic cover drive (coaching heuristics; tune as needed)
IDEAL_ELBOW_RANGE = (110.0, 130.0)    # degrees, elbow elevation window
MAX_HEAD_KNEE_DEV_PCT = 2.0           # % of player height
SPINE_LEAN_RANGE = (5.0, 25.0)        # degrees from vertical considered stable/upright

# -----------------------------
# Device selection & banner
# -----------------------------
if torch.cuda.is_available():
    DEVICE = 0
    HALF = True
    print("[INFO] GPU detected - Using CUDA for inference")
else:
    DEVICE = "cpu"
    HALF = False
    print("[INFO] No GPU detected - Using CPU for inference")

# -----------------------------
# Helpers
# -----------------------------
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def angle_abc(a, b, c) -> float:
    """Return angle ABC in degrees."""
    a, b, c = np.array(a, dtype=float), np.array(b, dtype=float), np.array(c, dtype=float)
    v1 = a - b
    v2 = c - b
    denom = (np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-6
    cosang = float(np.dot(v1, v2)) / denom
    return float(np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0))))

def player_height_pixels(kpts: np.ndarray) -> float:
    """Approx player vertical span from visible keypoints."""
    ys = kpts[:, 1]
    return float(np.max(ys) - np.min(ys) + 1e-6)

def get_kpts(res):
    """Return (num_kpts,2) for first person; None if not found."""
    k = res.keypoints
    if k is None or k.xy is None or len(k.xy) == 0:
        return None
    return k.xy.detach().cpu().numpy()[0]

def choose_front_side(kpts: np.ndarray) -> str:
    """Heuristic: ankle with smaller y (higher in image) is 'front' -> 'L' or 'R'."""
    L_ANK, R_ANK = 15, 16
    if kpts.shape[0] <= R_ANK:
        return "L"
    return "L" if kpts[L_ANK, 1] < kpts[R_ANK, 1] else "R"

def idxs_for(side: str):
    """Return COCO indices for selected side shortcut."""
    NOSE = 0
    L_SHO, R_SHO = 5, 6
    L_ELB, R_ELB = 7, 8
    L_WRI, R_WRI = 9, 10
    L_HIP, R_HIP = 11, 12
    L_KNE, R_KNE = 13, 14
    L_ANK, R_ANK = 15, 16
    if side == "L":
        return {"NOSE": NOSE, "SHO": L_SHO, "ELB": L_ELB, "WRI": L_WRI, "HIP": L_HIP, "KNE": L_KNE, "ANK": L_ANK}
    else:
        return {"NOSE": NOSE, "SHO": R_SHO, "ELB": R_ELB, "WRI": R_WRI, "HIP": R_HIP, "KNE": R_KNE, "ANK": R_ANK}

def compute_frame_metrics(kpts: np.ndarray, side: str):
    """Compute core live metrics for a drive."""
    ids = idxs_for(side)
    SHO, ELB, WRI = kpts[ids["SHO"]], kpts[ids["ELB"]], kpts[ids["WRI"]]
    HIP, KNE, ANK = kpts[ids["HIP"]], kpts[ids["KNE"]], kpts[ids["ANK"]]
    NOSE = kpts[ids["NOSE"]]

    # Metrics
    elbow_deg = angle_abc(SHO, ELB, WRI)
    height_px = player_height_pixels(kpts)
    head_knee_dev_pct = abs(float(NOSE[0] - KNE[0])) / height_px * 100.0

    # Spine lean: hip->shoulder vs vertical (0,-1)
    spine_vec = np.array(SHO) - np.array(HIP)
    vert = np.array([0.0, -1.0])
    denom = (np.linalg.norm(spine_vec) * np.linalg.norm(vert)) + 1e-6
    spine_cos = float(np.dot(spine_vec, vert)) / denom
    spine_lean_deg = float(np.degrees(np.arccos(np.clip(spine_cos, -1.0, 1.0))))

    return {
        "front_side": "left" if side == "L" else "right",
        "elbow_angle_deg": float(elbow_deg),
        "head_knee_dev_pct": float(head_knee_dev_pct),
        "spine_lean_deg": float(spine_lean_deg),
        "front_ankle_xy": (float(ANK[0]), float(ANK[1])),
        "height_px": float(height_px)
    }

def live_feedback(metrics: dict):
    msgs = []
    e = metrics["elbow_angle_deg"]
    dev = metrics["head_knee_dev_pct"]
    spine = metrics["spine_lean_deg"]
    # Elbow cue
    if IDEAL_ELBOW_RANGE[0] <= e <= IDEAL_ELBOW_RANGE[1]:
        msgs.append("✅ Good elbow elevation")
    else:
        msgs.append("❌ Elbow elevation off-range")
    # Head over knee cue
    if dev <= MAX_HEAD_KNEE_DEV_PCT:
        msgs.append("✅ Head over front knee")
    else:
        msgs.append("❌ Head not over front knee")
    # Spine lean cue
    if SPINE_LEAN_RANGE[0] <= spine <= SPINE_LEAN_RANGE[1]:
        msgs.append("✅ Balanced spine lean")
    else:
        msgs.append("❌ Excessive/low spine lean")
    return msgs

def predict_drive(vec_flat: np.ndarray, scaler: StandardScaler, svm, classes):
    try:
        cls_idx = svm.predict(scaler.transform([vec_flat]))[0]
        return classes[cls_idx]
    except Exception:
        return None

def score_from_range(val: float, min_ok: float, max_ok: float, hard_min=None, hard_max=None) -> float:
    """
    Map a value to 1..10 where [min_ok,max_ok] => 10,
    linearly decreasing outside toward hard bounds (default: +/-50% of ok span).
    """
    if hard_min is None or hard_max is None:
        span = max(5.0, max_ok - min_ok)
        hard_min = min_ok - 2*span
        hard_max = max_ok + 2*span

    if val < hard_min:
        return 1.0
    if val > hard_max:
        return 1.0
    if min_ok <= val <= max_ok:
        return 10.0
    # linear falloff
    if val < min_ok:
        return max(1.0, 10.0 * (val - hard_min) / (min_ok - hard_min + 1e-6))
    else:
        return max(1.0, 10.0 * (hard_max - val) / (hard_max - max_ok + 1e-6))

def summarize_categories(drive_frames: list):
    """
    drive_frames: list of metrics dicts (only frames predicted as 'drive')
    Returns scores dict and feedback dict.
    """
    if not drive_frames:
        # No drive frames detected; return neutral/low scores with guidance
        scores = {k: 5 for k in ["Footwork","Head Position","Swing Control","Balance","Follow-through"]}
        fb = {
            "Footwork": "No drive frames detected. Ensure front stride and stable plant are visible.",
            "Head Position": "No drive frames detected. Keep head aligned over front knee.",
            "Swing Control": "No drive frames detected. Maintain a high leading elbow for the drive.",
            "Balance": "No drive frames detected. Keep spine upright with minimal lateral sway.",
            "Follow-through": "No drive frames detected. Finish high with smooth deceleration."
        }
        return scores, fb

    # Averages
    avg_elbow = float(np.mean([m["elbow_angle_deg"] for m in drive_frames]))
    avg_dev = float(np.mean([m["head_knee_dev_pct"] for m in drive_frames]))
    avg_spine = float(np.mean([m["spine_lean_deg"] for m in drive_frames]))

    # Variability (stability proxies)
    spine_std = float(np.std([m["spine_lean_deg"] for m in drive_frames]))
    # Footwork stability: normalized ankle movement variance
    ank = np.array([m["front_ankle_xy"] for m in drive_frames], dtype=float)
    heights = np.array([m["height_px"] for m in drive_frames], dtype=float)
    norm = np.maximum(heights, 1.0)[:, None]
    ank_norm = (ank - ank.mean(axis=0)) / norm.mean()  # crude normalization
    foot_var = float(np.mean(np.sum(ank_norm**2, axis=1)))  # lower is better
    elbow_std = float(np.std([m["elbow_angle_deg"] for m in drive_frames]))

    # Scores (1-10)
    swing_control = score_from_range(avg_elbow, IDEAL_ELBOW_RANGE[0], IDEAL_ELBOW_RANGE[1])
    head_position = score_from_range(MAX_HEAD_KNEE_DEV_PCT - avg_dev, 0.0, MAX_HEAD_KNEE_DEV_PCT, hard_min=-MAX_HEAD_KNEE_DEV_PCT, hard_max=MAX_HEAD_KNEE_DEV_PCT)
    balance = score_from_range(spine_std, 0.0, 5.0, hard_min=0.0, hard_max=20.0)  # lower std => better balance
    footwork = score_from_range(foot_var, 0.0, 0.002, hard_min=0.0, hard_max=0.02)  # tuned small
    follow_through = score_from_range(elbow_std, 0.0, 8.0, hard_min=0.0, hard_max=30.0)  # smoother elbow => better

    scores = {
        "Footwork": round(float(footwork), 1),
        "Head Position": round(float(head_position), 1),
        "Swing Control": round(float(swing_control), 1),
        "Balance": round(float(balance), 1),
        "Follow-through": round(float(follow_through), 1)
    }

    # Feedback
    fb = {}
    fb["Swing Control"] = ("Elbow lift in optimal window for the drive."
                           if IDEAL_ELBOW_RANGE[0] <= avg_elbow <= IDEAL_ELBOW_RANGE[1]
                           else f"Raise/adjust leading elbow toward {IDEAL_ELBOW_RANGE[0]:.0f}–{IDEAL_ELBOW_RANGE[1]:.0f}°.")
    fb["Head Position"] = ("Head consistently over front knee (≤ 2%)."
                           if avg_dev <= MAX_HEAD_KNEE_DEV_PCT
                           else "Get head over front knee at impact; keep nose aligned above front knee.")
    fb["Balance"] = ("Stable spine through the stroke."
                     if spine_std <= 5.0
                     else "Reduce torso sway; keep spine upright (aim 5–25° lean, low variance).")
    fb["Footwork"] = ("Front foot plant looks stable."
                      if foot_var <= 0.002
                      else "Stabilize front foot at impact; avoid shuffling during contact.")
    fb["Follow-through"] = ("Smooth, consistent finish."
                            if elbow_std <= 8.0
                            else "Let the bat flow through the line with a relaxed, high finish.")
    return scores, fb

def overlay_text(img, lines, x=12, y=28, scale=0.7, color=(255,255,255), thick=2, dy=24):
    for ln in lines:
        cv2.putText(img, ln, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
        y += dy

def process_video(video_path: str, weights_path: str, data_csv: str, svm_path: str, output_dir: str):
    ensure_dir(output_dir)

    # Load model & classifier
    model = YOLO(weights_path)
    df = pd.read_csv(data_csv, delimiter=" ")
    df.dropna(inplace=True)
    _ = df.pop("labels")
    scaler = StandardScaler().fit(df.values)
    svm = joblib.load(svm_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or math.isnan(fps) or fps <= 1:
        fps = 25.0

    out_w, out_h = INFER_SIZE
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_path = os.path.join(output_dir, ANNOTATED_VIDEO_NAME)
    writer = cv2.VideoWriter(out_path, fourcc, fps, (out_w, out_h))

    drive_frames_metrics = []   # store metrics only when predicted class == "drive"
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        fr = cv2.resize(frame, (out_w, out_h))
        results = model(fr, verbose=False, device=DEVICE, half=HALF)
        res = results[0]

        annotated = res.plot()  # YOLO skeleton

        kpts = get_kpts(res)
        if kpts is None:
            # No detection — write placeholder overlay
            overlay_text(annotated, [
                f"Frame {frame_idx}",
                "No person detected"
            ], y=28, scale=0.8, color=(50,50,255))
            writer.write(annotated)
            frame_idx += 1
            continue

        # Determine "front" side from ankles
        side = choose_front_side(kpts)
        m = compute_frame_metrics(kpts, side)

        # Live metrics (three+): elbow, head-knee %, spine lean
        live_lines = [
            f"Frame {frame_idx} | Front: {m['front_side']}",
            f"Elbow: {m['elbow_angle_deg']:.1f}°",
            f"Head-knee dev: {m['head_knee_dev_pct']:.2f}%",
            f"Spine lean: {m['spine_lean_deg']:.1f}°",
        ]
        overlay_text(annotated, live_lines, y=28, scale=0.75, color=(255,255,255))

        # Feedback cues
        cues = live_feedback(m)
        overlay_text(annotated, cues, y=28 + 4*24 + 10, scale=0.7,
                     color=(0,255,0), dy=24)
        # Make negative cues red by drawing over them
        y_start = 28 + 4*24 + 10
        for i, cue in enumerate(cues):
            if cue.startswith("❌"):
                cv2.putText(annotated, cue, (12, y_start + i*24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2, cv2.LINE_AA)

        # Classification: only collect metrics if predicted move is "drive"
        flat = kpts.reshape(-1)
        pred_label = predict_drive(flat, scaler, svm, CLASSES)
        if pred_label == "drive":
            drive_frames_metrics.append(m)
            # Optional: stamp the predicted class
            cv2.putText(annotated, "Class: drive", (12, out_h - 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2, cv2.LINE_AA)
        elif pred_label:
            cv2.putText(annotated, f"Class: {pred_label}", (12, out_h - 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 2, cv2.LINE_AA)

        writer.write(annotated)
        frame_idx += 1

    cap.release()
    writer.release()
    print(f"[INFO] Saved annotated video to: {out_path}")

    # Final evaluation over 'drive' frames only
    scores, feedback = summarize_categories(drive_frames_metrics)
    summary = {
        "video": os.path.basename(video_path),
        "frames_total": frame_idx,
        "drive_frames_used": len(drive_frames_metrics),
        "scores_1_to_10": scores,
        "feedback": feedback,
        "notes": "Metrics averaged over frames predicted as 'drive' by SVM."
    }

    eval_path = os.path.join(output_dir, EVAL_NAME)
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[INFO] Saved evaluation to: {eval_path}")


def main():
    p = argparse.ArgumentParser(description="Cover drive analysis with live overlays and final evaluation")
    p.add_argument("-v", "--video", required=True, help="Input video path")
    p.add_argument("--weights", default=WEIGHTS_PATH, help="YOLO pose weights path")
    p.add_argument("--data", default=DATA_CSV, help="Training data csv used to fit scaler")
    p.add_argument("--svm", default=SVM_MODEL, help="SVM model.pkl path")
    p.add_argument("--output", default=OUTPUT_DIR, help="Output directory (default: ./output)")
    args = p.parse_args()

    ensure_dir(args.output)
    process_video(args.video, args.weights, args.data, args.svm, args.output)


if __name__ == "__main__":
    main()
