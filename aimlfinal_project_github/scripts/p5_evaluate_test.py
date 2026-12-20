import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = ROOT / "results" / "test"


def window_segment(row, segs):
    for _, s in segs.iterrows():
        if row["start"] >= s["start"] - 1e-6 and row["end"] <= s["end"] + 1e-6:
            return s["segment"], s["note"]
    return "boundary", ""


def main():
    with open(ROOT / "checkpoints" / "final_config.json", encoding="utf-8") as f:
        labels = json.load(f)["labels"]
    class_names = sorted(labels, key=labels.get)
    segments = pd.read_csv(ROOT / "data" / "test_segments.csv", encoding="utf-8")
    sources = pd.read_csv(ROOT / "data" / "test_sources.csv", encoding="utf-8-sig")

    all_rows = []
    for _, src in sources.iterrows():
        df = pd.read_csv(RESULT_DIR / f"{src['name']}.csv")
        segs = segments[segments["name"] == src["name"]]
        seg = df.apply(lambda r: window_segment(r, segs), axis=1, result_type="expand")
        df["segment"], df["seg_note"] = seg[0], seg[1]
        df["name"], df["true"] = src["name"], src["class"]
        all_rows.append(df)
    df = pd.concat(all_rows, ignore_index=True)
    df.to_csv(RESULT_DIR / "all_windows.csv", index=False, float_format="%.3f")

    act = df[(df["segment"] == "action") & (df["pred"] != "no_pose")]
    n = len(class_names)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(act["true"], act["pred"]):
        cm[class_names.index(t), class_names.index(p)] += 1

    per_video = []
    for name, g in df.groupby("name", sort=False):
        a = g[(g["segment"] == "action") & (g["pred"] != "no_pose")]
        o = g[(g["segment"] == "other") & (g["pred"] != "no_pose")]
        per_video.append({
            "name": name, "windows": len(g),
            "no_pose": int((g["pred"] == "no_pose").sum()),
            "action": len(a), "action_acc": (a["pred"] == a["true"]).mean() if len(a) else np.nan,
            "action_conf": a["conf"].mean() if len(a) else np.nan,
            "action_wrong_as": a.loc[a["pred"] != a["true"], "pred"].value_counts().to_dict(),
            "other": len(o), "other_conf": o["conf"].mean() if len(o) else np.nan,
            "other_pred": o["pred"].value_counts().to_dict(),
        })
    pv = pd.DataFrame(per_video)
    pv.to_csv(RESULT_DIR / "per_video.csv", index=False, float_format="%.3f")

    correct = act["pred"] == act["true"]
    print(pv.to_string(index=False))
    print(f"\nAction windows: {len(act)} | acc {correct.mean():.3f}")
    print("Per-class acc:", {c: round(cm[i, i] / cm[i].sum(), 3) for i, c in enumerate(class_names) if cm[i].sum()})
    print(f"Conf (correct) {act.loc[correct, 'conf'].mean():.3f} | conf (wrong) {act.loc[~correct, 'conf'].mean():.3f}")
    oth = df[(df["segment"] == "other") & (df["pred"] != "no_pose")]
    print(f"Other windows: {len(oth)} | mean conf {oth['conf'].mean():.3f}")
    print("Confusion matrix (rows=true):\n", pd.DataFrame(cm, index=class_names, columns=class_names))

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(n), class_names, rotation=30)
    ax.set_yticks(range(n), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Test (action windows, acc {correct.mean():.3f})")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
