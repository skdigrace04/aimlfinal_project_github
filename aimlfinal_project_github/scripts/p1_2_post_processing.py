import os
import numpy as np
import pandas as pd
from glob import glob
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")
TARGET_FPS = 30

os.makedirs(OUT_DIR, exist_ok=True)


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    
    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq

def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")

def resample(npz_path, fps, target_fps=TARGET_FPS):
    data = np.load(npz_path, allow_pickle=True)["data"]
    frames = np.unique(data[:, 0].astype(int))
    seq = load_raw_keypoints(npz_path)
    t = frames / fps
    new_t = np.arange(0, t[-1] + 1e-9, 1 / target_fps)
    flat = seq.reshape(len(seq), -1)
    out = np.stack([np.interp(new_t, t, flat[:, i]) for i in range(flat.shape[1])], axis=1)
    return out.reshape(len(new_t), 33, 3)


def main():
    sources = pd.read_csv(os.path.join(ROOT, "data", "sources.csv"), encoding="utf-8-sig")
    fps_of = dict(zip(sources["name"], sources["fps"]))

    class_dirs = sorted(d for d in os.listdir(RAW_KEYPOINTS_DIR)
                        if os.path.isdir(os.path.join(RAW_KEYPOINTS_DIR, d)) and not d.startswith("_"))
    for cls in class_dirs:
        os.makedirs(os.path.join(OUT_DIR, cls), exist_ok=True)
        for path in sorted(glob(os.path.join(RAW_KEYPOINTS_DIR, cls, "*.npz"))):
            name = os.path.basename(path).replace(".npz", "")
            fps = fps_of[name]
            seq = resample(path, fps)
            seq = create_height_corrected_target(seq)
            np.save(os.path.join(OUT_DIR, cls, f"{name}.npy"), seq)
            print(f"{cls}/{name}: {fps:.2f}fps -> {TARGET_FPS}fps, {len(seq)} frames")

    print("\nDone processing all keypoint files.")


if __name__ == "__main__":
    main()
