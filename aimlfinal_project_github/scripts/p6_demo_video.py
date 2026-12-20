from pathlib import Path

import cv2
import imageio
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
TEST_VIDEO_DIR = ROOT / "data" / "test_videos"
RESULT_DIR = ROOT / "results" / "test"
OUT_PATH = ROOT / "results" / "demo" / "demo.mp4"
FONT = "C:/Windows/Fonts/malgunbd.ttf"

W, H, PANEL_X, FPS = 1280, 720, 760, 30
CLASSES = ["cross_knee_up", "high_knees", "lunge", "skater_jump"]
COLORS = {"cross_knee_up": (230, 120, 50), "high_knees": (70, 140, 230),
          "lunge": (60, 170, 90), "skater_jump": (170, 90, 200)}

# (video, start sec, end sec)
CLIPS = [
    ("lunge_t3", 0, 13.5),
    ("lunge_t1", 0, 16),
    ("skater_jump_t1", 0, 10),
    ("skater_jump_t2", 0, 16),
    ("high_knees_t1", 3, 17.3),
    ("high_knees_t2", 0, 8.7),
    ("cross_knee_up_t2", 0, 22),
    ("cross_knee_up_t1", 0, 13),
]


def font(size):
    return ImageFont.truetype(FONT, size)


def truth_at(t, segs, cls):
    for _, s in segs.iterrows():
        if s["start"] <= t < s["end"]:
            return (cls if s["segment"] == "action" else None), s["note"]
    return None, ""


def pred_at(t, windows):
    centers = (windows["start"] + windows["end"]) / 2
    return windows.iloc[int(np.argmin(np.abs(centers - t)))]


def draw_panel(img, name, cls, t, win, truth, note):
    d = ImageDraw.Draw(img)
    x = PANEL_X + 30
    d.text((x, 25), f"{name}  ({t:4.1f}s)", font=font(22), fill=(200, 200, 200))
    d.text((x, 55), note if note else " ", font=font(20), fill=(160, 160, 160))

    d.text((x, 110), "예측", font=font(22), fill=(200, 200, 200))
    if win["pred"] == "no_pose":
        d.text((x, 140), "사람 검출 안 됨", font=font(44), fill=(150, 150, 150))
    else:
        d.text((x, 140), win["pred"], font=font(48), fill=COLORS[win["pred"]])

    d.text((x, 230), "확신도", font=font(22), fill=(200, 200, 200))
    for i, c in enumerate(CLASSES):
        y = 265 + i * 52
        p = 0.0 if win["pred"] == "no_pose" else float(win[f"p_{c}"])
        d.text((x, y), c, font=font(20), fill=(220, 220, 220))
        d.rectangle([x + 170, y + 4, x + 430, y + 28], fill=(60, 60, 60))
        d.rectangle([x + 170, y + 4, x + 170 + int(260 * p), y + 28], fill=COLORS[c])
        d.text((x + 440, y), f"{p:.2f}", font=font(20), fill=(220, 220, 220))

    d.text((x, 490), "정답", font=font(22), fill=(200, 200, 200))
    if truth is None:
        d.text((x, 520), "없음 (4개 동작이 아님)", font=font(30), fill=(180, 180, 180))
    else:
        d.text((x, 520), truth, font=font(36), fill=COLORS[truth])
        if win["pred"] != "no_pose":
            ok = win["pred"] == truth
            d.text((x, 590), "맞음" if ok else "틀림", font=font(44),
                   fill=(80, 200, 100) if ok else (235, 70, 70))


def render_clip(writer, name, t0, t1, segments):
    cls = name.rsplit("_t", 1)[0]
    windows = pd.read_csv(RESULT_DIR / f"{name}.csv")
    segs = segments[segments["name"] == name]
    cap = cv2.VideoCapture(str(TEST_VIDEO_DIR / cls / f"{name}.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    idx, frame = -1, None
    for t in np.arange(t0, t1, 1 / FPS):
        target = int(round(t * fps))
        while idx < target:
            ok, f = cap.read()
            if not ok:
                break
            idx, frame = idx + 1, f
        h, w = frame.shape[:2]
        scale = min(PANEL_X / w, H / h)
        small = cv2.resize(frame, (int(w * scale), int(h * scale)))
        canvas = np.zeros((H, W, 3), dtype=np.uint8)
        canvas[:, :] = (25, 25, 25)
        oy, ox = (H - small.shape[0]) // 2, (PANEL_X - small.shape[1]) // 2
        canvas[oy:oy + small.shape[0], ox:ox + small.shape[1]] = small[:, :, ::-1]
        img = Image.fromarray(canvas)
        truth, note = truth_at(t, segs, cls)
        draw_panel(img, name, cls, t, pred_at(t, windows), truth, note)
        writer.append_data(np.asarray(img))
    cap.release()


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    segments = pd.read_csv(ROOT / "data" / "test_segments.csv", encoding="utf-8", keep_default_na=False)
    writer = imageio.get_writer(OUT_PATH, fps=FPS, codec="libx264", quality=7, macro_block_size=None)
    for name, t0, t1 in CLIPS:
        print(f"Rendering {name} {t0}-{t1}s")
        render_clip(writer, name, t0, t1, segments)
    writer.close()
    print(f"Saved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
