import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p2_create_dataset
from p2_create_dataset import create_sequences
from p3_train_mlp import ActionMLP, BATCH_SIZE, EPOCHS, LEARNING_RATE
from models import ActionCNN

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "processed"
N_FOLDS = 5


def load_videos():
    class_dirs = sorted(p for p in INPUT_DIR.iterdir() if p.is_dir() and not p.name.startswith("_"))
    class_names = [d.name for d in class_dirs]
    videos = {c: sorted(d.glob("*.npy")) for c, d in zip(class_names, class_dirs)}
    return class_names, videos


MODEL = "mlp"


def build_model(seq_len, num_features, num_classes):
    if MODEL == "cnn":
        return ActionCNN(num_features, num_classes)
    return ActionMLP(input_size=seq_len * num_features, num_classes=num_classes)


def make_split(class_names, videos, fold):
    X_tr, y_tr, X_va, y_va, va_names = [], [], [], [], []
    for label, c in enumerate(class_names):
        for i, path in enumerate(videos[c]):
            seqs = create_sequences(np.load(path))
            if i == fold:
                X_va += seqs
                y_va += [label] * len(seqs)
                va_names.append(path.stem)
            else:
                X_tr += seqs
                y_tr += [label] * len(seqs)
    f = lambda a: torch.tensor(np.asarray(a, dtype=np.float32))
    l = lambda a: torch.tensor(np.asarray(a, dtype=np.int64))
    return f(X_tr), l(y_tr), f(X_va), l(y_va), va_names


def train_fold(X_tr, y_tr, X_va, y_va, num_classes, seed=42):
    torch.manual_seed(seed)
    model = build_model(X_tr.shape[1], X_tr.shape[2], num_classes)
    if seed == 42 and not getattr(train_fold, "printed", False):
        print(model, "\nParams:", sum(p.numel() for p in model.parameters()))
        train_fold.printed = True
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    val_accs = []
    for epoch in range(EPOCHS):
        model.train()
        for X, y in loader:
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            pred = model(X_va).argmax(1)
        val_accs.append((pred == y_va).float().mean().item())
    with torch.no_grad():
        train_acc = (model(X_tr).argmax(1) == y_tr).float().mean().item()
    return pred.numpy(), val_accs, train_acc


def compare_runs():
    runs = sorted(d for d in (ROOT / "results").iterdir() if (d / "cv_metrics.json").exists())
    table = {}
    for d in runs:
        with open(d / "cv_metrics.json", encoding="utf-8") as f:
            m = json.load(f)
        col = {name: v["acc"] for name, v in m["per_video"].items()}
        col.update({f"[class] {c}": a for c, a in m["per_class_pooled"].items()})
        col["[mean] final"] = m["final_mean"]
        col["[std] fold"] = m["final_std"]
        col["[std] seed"] = m.get("seed_std", float("nan"))
        col["[n] seeds"] = len(m["args"].get("seed_list", [42]))
        table[d.name] = col
    df = pd.DataFrame(table).sort_index()
    df.to_csv(ROOT / "results" / "compare.csv", float_format="%.3f")
    print(df.round(3).to_string())


def main():
    global RUN_NAME, RESULT_DIR, MODEL
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--facing", action="store_true")
    parser.add_argument("--body", action="store_true")
    parser.add_argument("--no-arms", action="store_true")
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--model", default="mlp", choices=["mlp", "cnn"])
    args = parser.parse_args()
    args.seed_list = [42 + k for k in range(args.seeds)]
    RUN_NAME = args.name
    MODEL = args.model
    RESULT_DIR = ROOT / "results" / RUN_NAME
    p2_create_dataset.FACING_NORM = args.facing
    p2_create_dataset.BODY_ONLY = args.body
    p2_create_dataset.NO_ARMS = args.no_arms
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    class_names, videos = load_videos()
    n = len(class_names)
    cm = np.zeros((n, n), dtype=int)
    folds = []
    video_accs = {}
    video_counts = {}
    splits = [make_split(class_names, videos, fold) for fold in range(N_FOLDS)]

    for seed in args.seed_list:
        for fold, (X_tr, y_tr, X_va, y_va, va_names) in enumerate(splits):
            pred, val_accs, train_acc = train_fold(X_tr, y_tr, X_va, y_va, n, seed)
            for t, p in zip(y_va.numpy(), pred):
                cm[t, p] += 1
            for i, name in enumerate(va_names):
                counts = np.bincount(pred[y_va.numpy() == i], minlength=n)
                video_accs.setdefault(name, []).append(float(counts[i] / counts.sum()))
                video_counts[name] = video_counts.get(name, 0) + counts
            per_class = {c: float((pred[y_va.numpy() == i] == i).mean()) for i, c in enumerate(class_names)}
            folds.append({"seed": seed, "fold": fold + 1, "val_videos": va_names, "final_val_acc": val_accs[-1],
                          "best_val_acc": max(val_accs), "train_acc": train_acc, "per_class_acc": per_class,
                          "val_acc_curve": val_accs})
            print(f"Seed {seed} Fold {fold + 1} | train {train_acc:.3f} | val(final) {val_accs[-1]:.3f} "
                  f"| val(best) {max(val_accs):.3f} | " + " ".join(f"{c}:{a:.2f}" for c, a in per_class.items()))

    final = np.array([[f["final_val_acc"] for f in folds if f["seed"] == sd] for sd in args.seed_list])
    best = np.array([[f["best_val_acc"] for f in folds if f["seed"] == sd] for sd in args.seed_list])
    seed_means = final.mean(axis=1)
    fold_means = final.mean(axis=0)
    print(f"\nVal acc (final epoch): {final.mean():.3f} | fold std {fold_means.std():.3f} | seed std {seed_means.std():.3f}")
    print(f"Val acc (best epoch):  {best.mean():.3f}")
    print("Seed means:", np.round(seed_means, 3).tolist())
    pooled = {c: float(cm[i, i] / cm[i].sum()) for i, c in enumerate(class_names)}
    print("Per-class acc (pooled):", {c: round(a, 3) for c, a in pooled.items()})
    per_video = {name: {"acc": float(np.mean(a)), "acc_std": float(np.std(a)), "acc_per_seed": a,
                        "pred_counts": dict(zip(class_names, video_counts[name].tolist()))}
                 for name, a in video_accs.items()}

    with open(RESULT_DIR / "cv_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "final_mean": final.mean(), "final_std": fold_means.std(),
                   "seed_std": seed_means.std(), "seed_means": seed_means.tolist(), "best_mean": best.mean(),
                   "per_class_pooled": pooled, "per_video": per_video, "confusion_matrix": cm.tolist(),
                   "folds": folds}, f, indent=2)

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
    ax.set_title(f"{RUN_NAME} (acc {final.mean():.3f})")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    print("\nPer-video (mean ± std over seeds):")
    for name, v in per_video.items():
        wrong = {c: k for c, k in v["pred_counts"].items() if k and not name.startswith(c)}
        print(f"  {name:16s} {v['acc']:.2f} ± {v['acc_std']:.2f}  wrong: {wrong}")
    print(f"Results saved -> {RESULT_DIR}")
    compare_runs()


if __name__ == "__main__":
    main()
