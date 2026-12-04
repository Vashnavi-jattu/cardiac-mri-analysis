"""Train a segmentation network on ACDC slices with a patient-level, pathology-stratified split."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from cardiac_mri.data import SliceDataset, list_patients, split_patients
from cardiac_mri.metrics import DiceCELoss, batch_dice
from cardiac_mri.models import build_model
from cardiac_mri.utils import get_device, set_seed

DEFAULTS: dict[str, Any] = {
    "model": "unet",
    "model_args": {},
    "epochs": 60,
    "batch_size": 16,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "val_fraction": 0.2,
    "patience": 15,
    "seed": 42,
    "num_workers": 0,
}


def train(
    data_roots: list[str],
    out_dir: str | Path,
    holdout: list[str] | None = None,
    max_batches: int | None = None,
    device: str = "auto",
    **overrides: Any,
) -> dict[str, Any]:
    """Train and save ``best.pt`` (highest mean validation Dice) plus ``history.json`` in ``out_dir``.

    ``holdout`` lists patient ids that must never be seen in training or validation (the test set).
    """
    cfg = {**DEFAULTS, **{k: v for k, v in overrides.items() if v is not None}}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"])
    dev = get_device(device)

    patients = [p for p in list_patients(*data_roots) if p.pid not in set(holdout or [])]
    train_p, val_p = split_patients(patients, cfg["val_fraction"], cfg["seed"])
    print(f"Patients: {len(train_p)} train / {len(val_p)} val (held out: {len(holdout or [])})")
    t0 = time.time()
    train_ds, val_ds = SliceDataset(train_p, augment=True), SliceDataset(val_p)
    print(f"Slices: {len(train_ds)} train / {len(val_ds)} val (preprocessed in {time.time() - t0:.1f}s)")
    train_dl = DataLoader(train_ds, cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"], drop_last=True)
    val_dl = DataLoader(val_ds, cfg["batch_size"] * 2, shuffle=False, num_workers=cfg["num_workers"])

    model = build_model(cfg["model"], **cfg["model_args"]).to(dev)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model {cfg['model']}: {n_params / 1e6:.2f}M parameters on {dev}")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = cfg["epochs"] * (min(len(train_dl), max_batches) if max_batches else len(train_dl))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=max(steps, 1), pct_start=0.1)
    loss_fn = DiceCELoss()

    history, best, bad = [], -1.0, 0
    start = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        losses = []
        for i, (x, y) in enumerate(train_dl):
            if max_batches and i >= max_batches:
                break
            x, y = x.to(dev), y.to(dev)
            loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            losses.append(loss.item())

        model.eval()
        val_losses, dices = [], []
        with torch.no_grad():
            for i, (x, y) in enumerate(val_dl):
                if max_batches and i >= max_batches:
                    break
                x, y = x.to(dev), y.to(dev)
                logits = model(x)
                val_losses.append(loss_fn(logits, y).item())
                dices.append(batch_dice(logits, y).cpu())
        d = torch.stack(dices).mean(0).tolist()
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "val_loss": float(np.mean(val_losses)),
            "val_dice_RV": d[0],
            "val_dice_MYO": d[1],
            "val_dice_LV": d[2],
            "val_dice_mean": float(np.mean(d)),
            "lr": sched.get_last_lr()[0],
        }
        history.append(row)
        improved = row["val_dice_mean"] > best
        if improved:
            best, bad = row["val_dice_mean"], 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "model": cfg["model"],
                    "model_args": cfg["model_args"],
                    "epoch": epoch,
                    "val_dice_mean": best,
                    "config": cfg,
                },
                out_dir / "best.pt",
            )
        else:
            bad += 1
        print(
            f"[{epoch:3d}/{cfg['epochs']}] loss {row['train_loss']:.4f}/{row['val_loss']:.4f}  "
            f"Dice RV {d[0]:.3f} MYO {d[1]:.3f} LV {d[2]:.3f}{'  *' if improved else ''}"
        )
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        if cfg["patience"] and bad >= cfg["patience"]:
            print(f"Early stopping after {epoch} epochs")
            break

    summary = {
        "best_val_dice_mean": best,
        "epochs_run": epoch,
        "train_minutes": round((time.time() - start) / 60, 2),
        "parameters": n_params,
        "train_patients": [p.pid for p in train_p],
        "val_patients": [p.pid for p in val_p],
        "config": cfg,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
