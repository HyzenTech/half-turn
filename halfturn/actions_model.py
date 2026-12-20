"""Check 6 models (classifier step C3): train, choose settings on validation, keep the weights.

Runs in the pose environment (torch; numpy only besides), started by halfturn.train_actions:

    poseenv/bin/python -m halfturn.actions_model select  --features F.npz --out DIR --grid GRID.json
    poseenv/bin/python -m halfturn.actions_model predict --features F.npz --out DIR --split test   # step C4

Pre-registered in configs/base.yaml check6: a small 1D CNN (main) and a GRU, from scratch, class-weighted
cross-entropy, seeds 0 1 2, the grid width x dropout x lr chosen by validation macro-F1 (mean of the seeds),
at most 200 epochs with early stopping on validation macro-F1 (patience 20). Baselines: majority class and
logistic regression on per-window summary features (mean and spread of each input channel).
`select` reads only the train and validation rows. `predict` loads the saved weights (no training) and writes
the predictions for one split; with --split validation it must give back select's scores (a check before C4).
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

CLASSES = ["pass", "shot", "challenge", "run"]
BATCH = 32
LOGREG_WD = 1e-3


def macro_f1(y, p, k=len(CLASSES)):
    f = []
    for c in range(k):
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f)), [float(x) for x in f]


def confusion(y, p, k=len(CLASSES)):
    m = np.zeros((k, k), int)
    for a, b in zip(y, p):
        m[a, b] += 1
    return m.tolist()


def standardise(X, tr):
    mu = X[tr].reshape(-1, X.shape[-1]).mean(0)
    sd = X[tr].reshape(-1, X.shape[-1]).std(0) + 1e-6
    return ((X - mu) / sd).astype(np.float32), mu, sd


def class_weights(y):
    n = np.bincount(y, minlength=len(CLASSES)).astype(float)
    return (n.sum() / (len(CLASSES) * np.maximum(n, 1))).astype(np.float32)


def make_model(kind, c_in, width, dropout):
    import torch.nn as nn

    class CNN(nn.Module):
        def __init__(s):
            super().__init__()
            s.net = nn.Sequential(nn.Conv1d(c_in, width, 5, padding=2), nn.BatchNorm1d(width), nn.ReLU(),
                                  nn.Dropout(dropout),
                                  nn.Conv1d(width, width, 5, padding=2), nn.BatchNorm1d(width), nn.ReLU(),
                                  nn.AdaptiveAvgPool1d(1))
            s.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, len(CLASSES)))

        def forward(s, x):                       # x (B, T, C)
            return s.head(s.net(x.transpose(1, 2)).squeeze(-1))

    class GRU(nn.Module):
        def __init__(s):
            super().__init__()
            s.gru = nn.GRU(c_in, width, batch_first=True)
            s.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, len(CLASSES)))

        def forward(s, x):
            _, h = s.gru(x)
            return s.head(h[-1])

    return CNN() if kind == "cnn1d" else GRU()


def predict(model, X):
    import torch
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(X)).argmax(1).numpy()


def train_one(kind, X, y, tr, va, width, dropout, lr, seed, max_epochs=200, patience=20):
    """Train on tr, early-stop on validation macro-F1; returns (best val F1, best epoch, state dict)."""
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = make_model(kind, X.shape[-1], width, dropout)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.from_numpy(class_weights(y[tr])))
    Xt, yt = torch.from_numpy(X[tr]), torch.from_numpy(y[tr].astype(np.int64))
    best, best_ep, best_state, wait = -1.0, 0, None, 0
    for ep in range(1, max_epochs + 1):
        model.train()
        order = rng.permutation(len(tr))
        for i in range(0, len(order), BATCH):
            b = order[i:i + BATCH]
            if len(b) < 2:                         # BatchNorm needs two
                continue
            opt.zero_grad()
            loss_fn(model(Xt[b]), yt[b]).backward()
            opt.step()
        f, _ = macro_f1(y[va], predict(model, X[va]))
        if f > best:
            best, best_ep, wait = f, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return best, best_ep, model


def summary(X):
    return np.concatenate([X.mean(1), X.std(1)], axis=1).astype(np.float32)


def train_logreg(S, y, tr, seed=0, wd=LOGREG_WD):
    import torch
    torch.manual_seed(seed)
    lin = torch.nn.Linear(S.shape[1], len(CLASSES))
    opt = torch.optim.LBFGS(lin.parameters(), max_iter=500, line_search_fn="strong_wolfe")
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.from_numpy(class_weights(y[tr])))
    St, yt = torch.from_numpy(S[tr]), torch.from_numpy(y[tr].astype(np.int64))

    def closure():
        opt.zero_grad()
        loss = loss_fn(lin(St), yt) + wd * (lin.weight ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return lin


def select(features: Path, out: Path, grid: dict, seeds: list[int], models: list[str]):
    import torch
    torch.set_num_threads(4)
    d = np.load(features, allow_pickle=True)
    split, y = d["split"], d["y"]
    tr, va = np.where(split == "train")[0], np.where(split == "validation")[0]
    sets = [k[2:] for k in d.files if k.startswith("X_")]
    out.mkdir(parents=True, exist_ok=True)
    res = {"n": {"train": int(len(tr)), "validation": int(len(va))},
           "train_counts": np.bincount(y[tr], minlength=4).tolist(),
           "validation_counts": np.bincount(y[va], minlength=4).tolist(), "runs": [], "chosen": {}, "baselines": {}}
    maj = int(np.bincount(y[tr]).argmax())
    res["baselines"]["majority"] = {"class": CLASSES[maj], "val_macro_f1": macro_f1(y[va], np.full(len(va), maj))[0]}
    for fs in sets:
        X, mu, sd = standardise(d[f"X_{fs}"], tr)
        np.savez(out / f"norm_{fs}.npz", mu=mu, sd=sd)
        S = summary(X)
        S, smu, ssd = standardise(S[:, None, :], tr)
        S = S[:, 0, :]
        lin = train_logreg(S, y, tr)
        p = predict(lin, S[va])
        f, per = macro_f1(y[va], p)
        res["baselines"][f"logreg_{fs}"] = {"val_macro_f1": f, "val_per_class": per}
        torch.save({"state": lin.state_dict(), "mu": smu, "sd": ssd}, out / f"logreg_{fs}.pt")
        for kind in models:
            best = None
            for width, dropout, lr in itertools.product(grid["width"], grid["dropout"], grid["lr"]):
                fs_seed = []
                for seed in seeds:
                    f, ep, m = train_one(kind, X, y, tr, va, width, dropout, lr, seed)
                    fs_seed.append(f)
                    res["runs"].append({"features": fs, "model": kind, "width": width, "dropout": dropout, "lr": lr,
                                        "seed": seed, "val_macro_f1": f, "best_epoch": ep})
                mean = float(np.mean(fs_seed))
                print(f"{fs:8s} {kind:5s} w{width} d{dropout} lr{lr}: val macro-F1 {mean:.3f} {np.round(fs_seed, 3)}",
                      flush=True)
                if best is None or mean > best[0]:
                    best = (mean, width, dropout, lr)
            mean, width, dropout, lr = best
            per_seed, preds = [], []
            for seed in seeds:                     # retrain the chosen setting to keep its weights
                f, ep, m = train_one(kind, X, y, tr, va, width, dropout, lr, seed)
                torch.save(m.state_dict(), out / f"{kind}_{fs}_seed{seed}.pt")
                p = predict(m, X[va])
                preds.append(p)
                per_seed.append({"seed": seed, "val_macro_f1": f, "best_epoch": ep,
                                 "val_per_class": macro_f1(y[va], p)[1], "confusion": confusion(y[va], p)})
            res["chosen"][f"{kind}_{fs}"] = {"features": fs, "model": kind, "width": width, "dropout": dropout,
                                             "lr": lr, "val_macro_f1_mean": float(np.mean([s["val_macro_f1"] for s in per_seed])),
                                             "seeds": per_seed}
    (out / "select.json").write_text(json.dumps(res, indent=1))
    print(f"wrote {out / 'select.json'}")


def predict_split(features: Path, out: Path, split: str):
    """Saved weights -> predictions for one split's windows (no training, no choosing)."""
    import torch
    torch.set_num_threads(4)
    d = np.load(features, allow_pickle=True)
    sel = json.loads((out / "select.json").read_text())
    rows = np.where(d["split"] == split)[0]
    tr = np.where(d["split"] == "train")[0]
    y = d["y"]
    res = {"split": split, "id": d["id"][rows].tolist(), "clip": d["clip"][rows].tolist(),
           "y": y[rows].tolist(), "preds": {}}
    maj = int(np.bincount(y[tr]).argmax())
    res["preds"]["majority"] = [[maj] * len(rows)]
    for fs in sorted({c["features"] for c in sel["chosen"].values()}):
        nz = np.load(out / f"norm_{fs}.npz")
        X = ((d[f"X_{fs}"] - nz["mu"]) / nz["sd"]).astype(np.float32)
        lg = torch.load(out / f"logreg_{fs}.pt")
        S = ((summary(X) - lg["mu"]) / lg["sd"]).astype(np.float32)
        lin = torch.nn.Linear(S.shape[1], len(CLASSES))
        lin.load_state_dict(lg["state"])
        res["preds"][f"logreg_{fs}"] = [predict(lin, S[rows]).tolist()]
    for name, c in sel["chosen"].items():
        nz = np.load(out / f"norm_{c['features']}.npz")
        X = ((d[f"X_{c['features']}"] - nz["mu"]) / nz["sd"]).astype(np.float32)
        res["preds"][name] = []
        for s in c["seeds"]:
            m = make_model(c["model"], X.shape[-1], c["width"], c["dropout"])
            m.load_state_dict(torch.load(out / f"{name}_seed{s['seed']}.pt"))
            res["preds"][name].append(predict(m, X[rows]).tolist())
    path = out / f"preds_{split}.json"
    path.write_text(json.dumps(res))
    print(f"wrote {path}: {len(rows)} windows, {len(res['preds'])} models")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "predict"])
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--grid", type=Path)
    ap.add_argument("--split", default="validation")
    a = ap.parse_args(argv)
    if a.cmd == "select":
        g = json.loads(a.grid.read_text())
        select(a.features, a.out, g["grid"], g["seeds"], g["models"])
    else:
        predict_split(a.features, a.out, a.split)


if __name__ == "__main__":
    main()
