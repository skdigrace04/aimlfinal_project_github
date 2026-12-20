import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p2_create_dataset as p2
from p1_2_post_processing import create_height_corrected_target
from models import ActionCNN

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "checkpoints"
TEST_VIDEO_DIR = ROOT / "data" / "test_videos"
TEST_KEYPOINT_DIR = ROOT / "data" / "test_keypoints"
RESULT_DIR = ROOT / "results" / "test"


def load_model():
    with open(MODEL_DIR / "final_config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    model = ActionCNN(cfg["num_features"], len(cfg["labels"]))
    model.load_state_dict(torch.load(MODEL_DIR / "final_cnn.pth", map_location="cpu", weights_only=True))
    model.eval()
    p2.FACING_NORM = cfg["facing_norm"]
    p2.NO_ARMS = cfg["no_arms"]
    p2.BODY_ONLY = cfg["body_only"]
    return model, cfg


def get_keypoints(video_path):
    cls = video_path.parent.name
    npz = TEST_KEYPOINT_DIR / cls / f"{video_path.stem}.npz"
    if not npz.exists():
        from p1_create_raw_keypoints import extract_3d_keypoints
        extract_3d_keypoints(str(video_path), str(npz.parent), video_path.stem)
    return np.load(npz, allow_pickle=True)["data"]


def get_fps(video_path):
    sources = ROOT / "data" / "test_sources.csv"
    if sources.exists():
        df = pd.read_csv(sources, encoding="utf-8-sig")
        row = df[df["name"] == video_path.stem]
        if len(row):
            return float(row["fps"].iloc[0])
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps


def resample_with_mask(data, fps, n_frames, target_fps):
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    frames = np.sort(df["frame"].unique()).astype(int)
    seq = np.stack([g.sort_values("landmark")[["x", "y", "z"]].values for _, g in df.groupby("frame")])
    new_t = np.arange(0, n_frames / fps, 1 / target_fps)
    src = np.clip(np.round(new_t * fps).astype(int), 0, n_frames - 1)
    detected = np.isin(src, frames)
    flat = seq.reshape(len(seq), -1)
    out = np.stack([np.interp(new_t, frames / fps, flat[:, i]) for i in range(flat.shape[1])], axis=1)
    return out.reshape(len(new_t), 33, 3), detected


def predict_video(video_path, model, cfg):
    fps = get_fps(video_path)
    cap = cv2.VideoCapture(str(video_path))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    data = get_keypoints(video_path)
    motion, detected = resample_with_mask(data, fps, n_frames, cfg["target_fps"])
    motion = create_height_corrected_target(motion)

    id_to_label = {v: k for k, v in cfg["labels"].items()}
    L, S = cfg["seq_length"], cfg["stride"]
    rows = []
    for start in range(0, len(motion) - L + 1, S):
        clip = p2.create_sequences(motion[start:start + L])[0]
        row = {"start": start / cfg["target_fps"], "end": (start + L) / cfg["target_fps"],
               "detected": float(detected[start:start + L].mean())}
        if row["detected"] < 1.0:
            row.update({"pred": "no_pose", "conf": np.nan})
        else:
            with torch.no_grad():
                prob = torch.softmax(model(torch.tensor(clip[None], dtype=torch.float32)), dim=1)[0].numpy()
            row.update({"pred": id_to_label[int(prob.argmax())], "conf": float(prob.max())})
            row.update({f"p_{id_to_label[i]}": float(p) for i, p in enumerate(prob)})
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("videos", nargs="*", help="video paths (default: all in data/test_videos)")
    args = parser.parse_args()
    paths = [Path(v) for v in args.videos] or sorted(TEST_VIDEO_DIR.glob("*/*.mp4"))

    model, cfg = load_model()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    for path in paths:
        df = predict_video(path, model, cfg)
        df.to_csv(RESULT_DIR / f"{path.stem}.csv", index=False, float_format="%.3f")
        valid = df[df["pred"] != "no_pose"]
        counts = valid["pred"].value_counts().to_dict()
        print(f"\n{path.stem}: {len(df)} windows, no_pose {len(df) - len(valid)}")
        print(f"  predictions: {counts}")
        if len(valid):
            print(f"  most frequent: {valid['pred'].mode()[0]} | mean conf {valid['conf'].mean():.2f}")
    print(f"\nSaved -> {RESULT_DIR}")


if __name__ == "__main__":
    main()
