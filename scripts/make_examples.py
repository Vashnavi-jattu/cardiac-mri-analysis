"""Render example results for the web demo: one held-out test patient per diagnosis.

    python scripts/make_examples.py --run runs/res_unet_dev --data data/acdc_testing \
        --patients patient103 patient107 patient114 patient121 patient131

For each patient this writes ``web/examples/<pid>.webp``: a mid-ventricular end-diastolic slice shown as
[MRI | network | expert], cropped around the heart, and adds an entry to ``web/examples/examples.json``
with predicted vs expert-derived measurements and the suggested diagnosis. Only rendered figures and
derived numbers are written, never the scan volumes. Patients are passed explicitly (not ranked by
score) so the examples are not cherry-picked.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image

from cardiac_mri.data import list_patients, load_nifti
from cardiac_mri.diagnosis import features_from_masks
from cardiac_mri.evaluate import ground_truth_indices
from cardiac_mri.inference import analyse_patient, load_model
from cardiac_mri.metrics import volume_scores

ROOT = Path(__file__).resolve().parents[1]
COLORS = np.array([[0, 0, 0], [230, 75, 53], [77, 187, 213], [0, 160, 135]], dtype=np.float32) / 255
PANEL = 300  # output pixels per panel
MIN_FOV_MM = 100  # smallest field of view around the heart
MARGIN = 1.35  # field of view relative to the heart's extent


def gray(img: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(img, (1, 99))
    return np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)


def overlay(g: np.ndarray, labels: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    rgb = np.repeat(g[..., None], 3, -1)
    return np.where((labels > 0)[..., None], (1 - alpha) * rgb + alpha * COLORS[labels], rgb)


def crop_box(mask: np.ndarray, spacing, shape) -> tuple[slice, slice]:
    ys, xs = np.nonzero(mask)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    extent_mm = max((ys.max() - ys.min()) * spacing[0], (xs.max() - xs.min()) * spacing[1])
    half_mm = max(extent_mm * MARGIN / 2, MIN_FOV_MM / 2)  # square box with a margin around the heart
    hy, hx = half_mm / spacing[0], half_mm / spacing[1]
    y0, x0 = int(max(cy - hy, 0)), int(max(cx - hx, 0))
    return slice(y0, int(min(cy + hy, shape[0]))), slice(x0, int(min(cx + hx, shape[1])))


def to_panel(rgb: np.ndarray, spacing) -> Image.Image:
    im = Image.fromarray((rgb * 255).astype(np.uint8))
    h_mm, w_mm = rgb.shape[0] * spacing[0], rgb.shape[1] * spacing[1]  # keep physical aspect ratio
    scale = PANEL / max(h_mm, w_mm)
    im = im.resize((round(w_mm * scale), round(h_mm * scale)), Image.LANCZOS)
    canvas = Image.new("RGB", (PANEL, PANEL))
    canvas.paste(im, ((PANEL - im.width) // 2, (PANEL - im.height) // 2))
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--patients", nargs="+", required=True)
    ap.add_argument("--out", default=str(ROOT / "web" / "examples"))
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(Path(a.run) / "best.pt")
    clf = joblib.load(Path(a.run) / "diagnosis.joblib")["model"]
    patients = {p.pid: p for p in list_patients(a.data)}
    entries = []
    for pid in a.patients:
        p = patients[pid]
        res = analyse_patient(model, p.image_path("ED"), p.image_path("ES"), p.bsa)
        ed_gt, _ = load_nifti(p.mask_path("ED"))
        es_gt, _ = load_nifti(p.mask_path("ES"))
        ed_gt, es_gt = ed_gt.astype(int), es_gt.astype(int)
        spacing = res["ED"].spacing

        # mid-ventricular slice: the one with the most expert-labelled myocardium at ED
        z = int(np.argmax((ed_gt == 2).sum((0, 1))))
        img, pred, gt = res["ED_image"][:, :, z], res["ED"].labels[:, :, z], ed_gt[:, :, z]
        sy, sx = crop_box((gt > 0) | (pred > 0), spacing, img.shape)
        g = gray(img)[sy, sx]
        panels = [
            to_panel(np.repeat(g[..., None], 3, -1), spacing),
            to_panel(overlay(g, pred[sy, sx]), spacing),
            to_panel(overlay(g, gt[sy, sx]), spacing),
        ]
        strip = Image.new("RGB", (PANEL * 3 + 8, PANEL), (0, 0, 0))
        for i, panel in enumerate(panels):
            strip.paste(panel, (i * (PANEL + 4), 0))
        strip.save(out / f"{pid}.webp", quality=88)

        dice = {}
        for phase, gtv in (("ED", ed_gt), ("ES", es_gt)):
            for k, v in volume_scores(res[phase].labels, gtv, spacing).items():
                if k.startswith("dice"):
                    dice.setdefault(k.split("_")[1], []).append(v)
        f = features_from_masks(res["ED"].labels, res["ES"].labels, res["ED"].spacing, res["ES"].spacing, p.bsa)
        proba = dict(zip(clf.classes_, clf.predict_proba(np.array([list(f.values())]))[0], strict=True))
        top = max(proba, key=proba.get)
        gt_idx, pred_idx = ground_truth_indices(p), res["indices"]
        entries.append(
            {
                "id": pid,
                "image": f"examples/{pid}.webp",
                "group": p.group,
                "predicted_group": top,
                "confidence": round(float(proba[top]), 3),
                "dice": {k: round(float(np.mean(v)), 3) for k, v in dice.items()},
                "measurements": {
                    k: {"predicted": round(pred_idx[k], 1), "expert": round(gt_idx[k], 1)}
                    for k in ("LV_EF", "LV_EDV", "LV_ESV", "RV_EF", "MYO_mass")
                },
            }
        )
        print(
            f"{pid} {p.group}: predicted {top} ({proba[top]:.0%}), "
            f"LV EF {pred_idx['LV_EF']:.1f} vs {gt_idx['LV_EF']:.1f}"
        )
    (out / "examples.json").write_text(json.dumps(entries, indent=2))
    print(f"Wrote {len(entries)} examples to {out}")


if __name__ == "__main__":
    main()
