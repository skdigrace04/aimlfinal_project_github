# scripts/download_and_extract.py

import os
import sys
import cv2
import numpy as np
import pandas as pd
from pytubefix import YouTube
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

sys.stdout.reconfigure(encoding="utf-8")

mp_pose = mp.solutions.pose

def download_youtube(url, name=None, out_dir=RAW_VIDEO_DIR):
    yt = YouTube(url)
    if name is None:
        name = yt.title.replace(" ", "_").replace("/", "_")
    os.makedirs(out_dir, exist_ok=True)
    filepath = f"{out_dir}/{name}.mp4"
    if not os.path.exists(filepath):
        yt.streams.filter(file_extension='mp4').first().download(
            output_path=out_dir,
            filename=f"{name}.mp4"
        )
    print(f"🎬 Downloaded → {filepath}  ({yt.author} | {yt.title})")
    return filepath, name, yt


def extract_3d_keypoints(video_path, dir_path =RAW_KEYPOINT_DIR, name ="Data", max_frames=None):
    pose_model = mp_pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                              enable_segmentation=False, min_detection_confidence=0.5,
                              min_tracking_confidence=0.5)
    os.makedirs(dir_path, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pose_rows = []

    pbar = tqdm(total=total_frames, desc="Extracting BlazePose 3D",
                ascii=True,          # unicode 막대 → ASCII 막대로 변경
                dynamic_ncols=False,  # 윈도우 콘솔 버그 방지,
                disable=True
                )
    frame_idx = 0

    while True:
        if max_frames is not None and frame_idx >= max_frames:
            break  # 영상 뒷부분(광고 등) 제외
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })

        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()

    df = pd.DataFrame(pose_rows)

    # extract local positions from pelvis


    out_path = f"{dir_path}/{name}.npz"
    np.savez(out_path, data=df.to_numpy())
    print(f"📌 Saved 3D keypoints → {out_path}")

def main():
    # url_list=["https://youtube.com/shorts/fNvA0dU5fZM?si=FFBbj_IprAQ4S_fs",
    # "https://youtube.com/shorts/rCECyHdKGnA?si=CQ_qbTmh2p0k3oJ3",
    # "https://youtube.com/shorts/GX6Tl9KtQgE?si=hNApdx7ZNOY_U0su",
    # 'https://youtube.com/shorts/Xuzazm0VAik?si=2ugZmNk6XtKHCkxe',
    # "https://youtube.com/shorts/Z5IKezdRTKU?si=n7hRZHvkP2Z809hy",
    # "https://youtube.com/shorts/-XgnHvuScP8?si=yxnOz7JfpsjHnv7q"]
    # url_list = ["https://youtube.com/shorts/vl8sBA0oIYU?si=4qZn3gt-5u2hs2YY",
    #             "https://youtube.com/shorts/xXNFSn_GU7Y?si=xh9T-XFXJxbsSA5I",
    #             "https://youtube.com/shorts/cakv_6_PTBA?si=gqxtP8QKsfpJGsoY",
    #             "https://youtube.com/shorts/N62KmR7zN0A?si=vstkCnOmTsC60D1x",
    #             "https://youtube.com/shorts/3tvVRaFbKKE?si=afZR4ymGQJWGhvRQ"
    #             ]
    #url_list=["https://youtube.com/shorts/ogufY7Ak7dU?si=QnjmZOwAR0nAhRn-"]
    # url_list=["https://youtube.com/shorts/-5LhNSMBrEs?si=2QPPzJ2rRr5jDduz",
    #           "https://youtube.com/shorts/bT2iY8IjEU0?si=oeAC9nITvjEihN4N",
    #           "https://youtube.com/shorts/pILmKQe5V94?si=NxizuiMq1_wAk0oW"]
    # url_list=["https://youtube.com/shorts/636IhyuvN-4?si=mbA9cwv1UcDXlG-_",
    #           "https://youtube.com/shorts/4Ntle88WdKU?si=CaS2ZVKJzPsHAEHr",
    #           "https://youtube.com/shorts/p8eMhRdeX4g?si=Rn84gSdaR0aLualY",]
    # url_list=["https://youtube.com/shorts/ATYX9LAbpdY?si=ZYhnxaaltSJROsCA"]

    # (class, url, max_frames)
    url_list = [
        ("skater_jump", "https://youtube.com/shorts/qM5jviFhw9U", None),
        ("skater_jump", "https://youtube.com/shorts/m7SG7WVxANo", None),
        ("skater_jump", "https://youtube.com/shorts/Y0O2d_fMkcA", None),
        ("skater_jump", "https://youtube.com/shorts/el_HLUDDYJs", None),
        ("skater_jump", "https://youtube.com/shorts/dXgo7F0F2_A", None),
        ("lunge", "https://youtube.com/shorts/38xlLGfguz4", None),
        ("lunge", "https://youtube.com/shorts/2ea3_b9rFdM", None),
        ("lunge", "https://youtube.com/shorts/znEIXTGPCV0", None),
        ("lunge", "https://youtube.com/shorts/suuQ_ax6OSc", None),
        ("lunge", "https://youtube.com/shorts/_5bpjgJbMPM", None),
        ("cross_knee_up", "https://youtube.com/shorts/IR9sD3l3pAc", None),
        ("cross_knee_up", "https://youtube.com/shorts/COE__2y4-Kc", None),
        ("cross_knee_up", "https://youtube.com/shorts/ruL9_KAETNg", None),
        ("cross_knee_up", "https://youtube.com/shorts/aQFLVDY0DMU", None),
        ("cross_knee_up", "https://youtube.com/shorts/e4n-eV6nN48", None),
        ("high_knees", "https://youtube.com/shorts/6tKPUiVwol8", None),
        ("high_knees", "https://youtube.com/shorts/MuTfLpvjqeQ", None),
        ("high_knees", "https://youtube.com/shorts/Y-Mxv_LlmXI", None),
        ("high_knees", "https://youtube.com/shorts/aRLzXH1gh_s", None),
        ("high_knees", "https://youtube.com/shorts/ppWtiC4nIfc", None),
    ]

    counts = {}
    sources = []
    for cls, url, max_frames in url_list:
        counts[cls] = counts.get(cls, 0) + 1
        name = f"{cls}_{counts[cls]}"
        video_path, name, yt = download_youtube(url, name, os.path.join(RAW_VIDEO_DIR, cls))
        out_dir = os.path.join(RAW_KEYPOINT_DIR, cls)
        if os.path.exists(os.path.join(out_dir, f"{name}.npz")):
            print(f"  이미 추출됨, 건너뜀: {name}")
        else:
            extract_3d_keypoints(video_path, out_dir, name, max_frames)
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        sources.append({"name": name, "class": cls, "url": url, "channel": yt.author,
                        "title": yt.title, "fps": round(fps, 3), "max_frames": max_frames})

    pd.DataFrame(sources).to_csv(os.path.join(ROOT, "data", "sources.csv"),
                                 index=False, encoding="utf-8-sig")
    print(f"📄 Sources -> {os.path.join(ROOT, 'data', 'sources.csv')}")

if __name__ == "__main__":
    main()
