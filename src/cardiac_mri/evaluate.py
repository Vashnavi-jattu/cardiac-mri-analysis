"""Evaluate a trained model on held-out patients.

1. Segmentation quality: 3-D Dice and HD95 (mm) for RV, MYO and LV at ED and ES.
2. Clinical agreement: predicted vs ground-truth-derived EDV, ESV, EF and myocardial mass
   (MAE, Pearson r, Bland-Altman bias and 95 % limits of agreement).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cardiac_mri.data import Patient, load_nifti  # noqa: E402
from cardiac_mri.function import agreement, cardiac_indices  # noqa: E402
from cardiac_mri.inference import analyse_patient  # noqa: E402
from cardiac_mri.metrics import volume_scores  # noqa: E402

CLINICAL = {
    "LV_EF": "LV ejection fraction (%)",
    "LV_EDV": "LV end-diastolic volume (ml)",
    "LV_ESV": "LV end-systolic volume (ml)",
    "RV_EF": "RV ejection fraction (%)",
    "RV_EDV": "RV end-diastolic volume (ml)",
    "MYO_mass": "Myocardial mass (g)",
}


def ground_truth_indices(p: Patient) -> dict[str, float]:
    ed, ed_sp = load_nifti(p.mask_path("ED"))
    es, es_sp = load_nifti(p.mask_path("ES"))
    return cardiac_indices(ed.astype(int), es.astype(int), ed_sp, es_sp, p.bsa)


def evaluate(model, patients: list[Patient], out_dir: str | Path, tta: bool = True) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in patients:
        res = analyse_patient(model, p.image_path("ED"), p.image_path("ES"), p.bsa, tta)
        row = {"patient": p.pid, "group": p.group}
        for phase in ("ED", "ES"):
            gt, _ = load_nifti(p.mask_path(phase))
            seg = res[phase]
            for k, v in volume_scores(seg.labels, gt.astype(int), seg.spacing).items():
                row[f"{phase}_{k}"] = v
        gt_idx = ground_truth_indices(p)
        for k in CLINICAL:
            row[f"pred_{k}"] = res["indices"][k]
            row[f"gt_{k}"] = gt_idx[k]
        rows.append(row)
        print(
            f"{p.pid} ({p.group}): Dice LV {row['ED_dice_LV']:.3f}/{row['ES_dice_LV']:.3f}  "
            f"EF pred {row['pred_LV_EF']:.1f}% vs gt {row['gt_LV_EF']:.1f}%"
        )
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "per_patient.csv", index=False)

    seg_summary = {}
    for s in ("RV", "MYO", "LV"):
        for m in ("dice", "hd95"):
            vals = df[[f"ED_{m}_{s}", f"ES_{m}_{s}"]].to_numpy().ravel()
            seg_summary[f"{m}_{s}"] = {"mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals))}
    clinical = {k: agreement(df[f"pred_{k}"], df[f"gt_{k}"]) for k in CLINICAL}
    summary = {"patients": len(df), "segmentation": seg_summary, "clinical": clinical}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    plot_agreement(df, out_dir / "clinical_agreement.png")
    return summary


def plot_agreement(df: pd.DataFrame, path: Path) -> None:
    """Top row: predicted vs reference scatter; bottom row: Bland-Altman plots."""
    keys = ["LV_EF", "LV_EDV", "RV_EF", "MYO_mass"]
    fig, axes = plt.subplots(2, len(keys), figsize=(4.2 * len(keys), 8))
    groups = sorted(df["group"].dropna().unique())
    colors = dict(zip(groups, plt.cm.tab10.colors, strict=False))
    for j, k in enumerate(keys):
        pred, gt = df[f"pred_{k}"].to_numpy(), df[f"gt_{k}"].to_numpy()
        c = [colors.get(g, "gray") for g in df["group"]]
        ax = axes[0, j]
        lo, hi = np.nanmin([pred, gt]), np.nanmax([pred, gt])
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.scatter(gt, pred, c=c, s=28, edgecolor="white", linewidth=0.5)
        a = agreement(pred, gt)
        ax.set_title(f"{CLINICAL[k]}\nr = {a['pearson_r']:.3f}, MAE = {a['mae']:.2f}", fontsize=10)
        ax.set_xlabel("ground truth")
        ax.set_ylabel("predicted")
        ax.grid(alpha=0.3)
        ax = axes[1, j]
        mean, diff = (pred + gt) / 2, pred - gt
        ax.scatter(mean, diff, c=c, s=28, edgecolor="white", linewidth=0.5)
        for y, style in ((a["bias"], "-"), (a["loa_low"], "--"), (a["loa_high"], "--")):
            ax.axhline(y, color="crimson", ls=style, lw=1)
        ax.set_title(f"Bland-Altman: bias {a['bias']:+.2f} [{a['loa_low']:.1f}, {a['loa_high']:.1f}]", fontsize=10)
        ax.set_xlabel("mean of predicted and ground truth")
        ax.set_ylabel("predicted - ground truth")
        ax.grid(alpha=0.3)
    handles = [plt.Line2D([], [], marker="o", ls="", color=colors[g], label=g) for g in groups]
    fig.legend(handles=handles, loc="upper center", ncol=len(groups), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=130)
    plt.close(fig)
