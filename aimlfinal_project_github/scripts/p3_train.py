import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

import p2_create_dataset as p2
from models import ActionCNN

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001
SEED = 42


def main():
    torch.manual_seed(SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    X = torch.tensor(np.load(DATA_DIR / "X_all.npy"))
    y = torch.tensor(np.load(DATA_DIR / "y_all.npy"))
    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    print("X:", tuple(X.shape), "y:", tuple(y.shape), "labels:", labels)

    model = ActionCNN(X.shape[2], len(labels))
    print(model, "\nParams:", sum(p.numel() for p in model.parameters()))
    loader = DataLoader(TensorDataset(X, y), batch_size=BATCH_SIZE, shuffle=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(EPOCHS):
        model.train()
        total, correct = 0.0, 0
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
        print(f"Epoch {epoch + 1:02d}/{EPOCHS} | Loss {total / len(y):.4f} | Acc {correct / len(y):.3f}")

    torch.save(model.state_dict(), MODEL_DIR / "final_cnn.pth")
    config = {"labels": labels, "seq_length": p2.SEQ_LENGTH, "stride": p2.STRIDE,
              "facing_norm": p2.FACING_NORM, "no_arms": p2.NO_ARMS, "body_only": p2.BODY_ONLY,
              "num_features": int(X.shape[2]), "target_fps": 30}
    with open(MODEL_DIR / "final_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    print(f"Saved -> {MODEL_DIR / 'final_cnn.pth'}")


if __name__ == "__main__":
    main()
