"""Train the path scoring MLP from prepared feature datasets.

Inputs
------
--train-file : NPZ file containing ``X`` (float32 [N, D]) and ``y`` (float32 [N]).
--val-file   : optional NPZ file with the same schema.

Dataset construction and train/validation splitting are handled separately by
``scorer/make_split.py`` and ``scorer/build_features.py`` (or by any external
tool that writes the same NPZ schema).  This script performs training only.

Example:
    PYTHONHASHSEED=0 python scorer/train.py \
        --train-file features_train.npz --val-file features_val.npz \
        --model-out models/path_scorer.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import MODEL_ROOT, resolve  # noqa: E402


class MLP(nn.Module):
    def __init__(self, din, hid=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din, hid), nn.ReLU(), nn.Linear(hid, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def load_dataset(path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    z = np.load(resolve(path), allow_pickle=True)
    if "X" not in z or "y" not in z:
        raise SystemExit(f"feature file must contain X and y arrays: {path}")
    X = np.asarray(z["X"], dtype=np.float32)
    y = np.asarray(z["y"], dtype=np.float32)
    if len(X) != len(y):
        raise SystemExit(f"X and y length mismatch in {path}: {len(X)} vs {len(y)}")
    ids = [str(x) for x in z["ids"]] if "ids" in z else []
    return X, y, ids


def evaluate(model, Xt, yt, lossf):
    if len(Xt) == 0:
        return None
    model.eval()
    with torch.no_grad():
        logits = model(Xt)
        loss = float(lossf(logits, yt).item())
        acc = float(((torch.sigmoid(logits) > 0.5).float() == yt).float().mean().item())
    return loss, acc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-file", required=True, help="Training feature NPZ")
    ap.add_argument("--val-file", default="", help="Optional validation feature NPZ")
    ap.add_argument("--model-out", default=str(MODEL_ROOT / "model_medical.pt"))
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    X, y, train_ids = load_dataset(args.train_file)
    if len(X) == 0:
        raise SystemExit("training feature file is empty")
    Xv = yv = None
    val_ids: list[str] = []
    if args.val_file:
        Xv_raw, yv_raw, val_ids = load_dataset(args.val_file)
        if Xv_raw.ndim != 2 or Xv_raw.shape[1] != X.shape[1]:
            raise SystemExit("validation feature dimension does not match training data")
        Xv = torch.tensor(Xv_raw, dtype=torch.float32, device=args.device)
        yv = torch.tensor(yv_raw, dtype=torch.float32, device=args.device)

    Xt = torch.tensor(X, dtype=torch.float32, device=args.device)
    yt = torch.tensor(y, dtype=torch.float32, device=args.device)
    model = MLP(X.shape[1]).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    lossf = nn.BCEWithLogitsLoss()
    print(f"train rows={len(X)} positives={int(y.sum())} val rows={0 if Xv is None else len(Xv)}",
          flush=True)

    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xt), device=args.device)
        for i in range(0, len(Xt), args.batch_size):
            b = perm[i:i + args.batch_size]
            opt.zero_grad()
            lossf(model(Xt[b]), yt[b]).backward()
            opt.step()
        if (ep + 1) % 20 == 0 or ep == args.epochs - 1:
            tr = evaluate(model, Xt, yt, lossf)
            msg = f"  epoch {ep + 1} train_loss={tr[0]:.4f} train_acc={tr[1]:.3f}"
            if Xv is not None:
                va = evaluate(model, Xv, yv, lossf)
                msg += f" val_loss={va[0]:.4f} val_acc={va[1]:.3f}"
            print(msg, flush=True)

    mo = resolve(args.model_out)
    mo.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "dim": X.shape[1],
        "state": model.state_dict(),
        "n": len(X),
        "train_ids": train_ids,
    }
    if val_ids:
        ckpt["val_ids"] = val_ids
    torch.save(ckpt, mo)
    print(f"saved {mo}", flush=True)


if __name__ == "__main__":
    main()
