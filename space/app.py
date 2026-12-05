"""Hugging Face Space entry point. ``scripts/deploy_space.py`` stages this file next to the
``cardiac_mri`` package and a ``model/`` folder holding the checkpoint, classifier and report."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from cardiac_mri.demo import build_app  # noqa: E402

MODEL = ROOT / "model"


def about() -> str:
    path = MODEL / "report.json"
    if not path.exists():
        return ""
    r = json.loads(path.read_text())
    seg, clin = r["test"]["segmentation"], r["test"]["clinical"]
    n = r["test"]["patients"]
    return (
        f"### Results on {n} held-out patients\n"
        f"| | LV | Myocardium | RV |\n|---|---|---|---|\n"
        f"| Dice | {seg['dice_LV']['mean']:.3f} | {seg['dice_MYO']['mean']:.3f} | {seg['dice_RV']['mean']:.3f} |\n"
        f"| HD95 (mm) | {seg['hd95_LV']['mean']:.1f} | {seg['hd95_MYO']['mean']:.1f} "
        f"| {seg['hd95_RV']['mean']:.1f} |\n\n"
        f"LV ejection fraction: mean absolute error **{clin['LV_EF']['mae']:.1f} points**, "
        f"r = {clin['LV_EF']['pearson_r']:.3f}. "
        f"Myocardial mass: MAE {clin['MYO_mass']['mae']:.1f} g, r = {clin['MYO_mass']['pearson_r']:.3f}. "
        f"Diagnosis from predicted masks: {r['diagnosis_test']['accuracy']:.0%} correct.\n\n"
        "Input: ED and ES short-axis volumes in NIfTI format, e.g. from the "
        "[ACDC dataset](https://humanheart-project.creatis.insa-lyon.fr/database/). "
        "Code: [GitHub](https://github.com/Vashnavi-jattu/cardiac-mri-analysis)."
    )


classifier = MODEL / "diagnosis.joblib"
demo = build_app(str(MODEL / "best.pt"), str(classifier) if classifier.exists() else None, about=about())

if __name__ == "__main__":
    demo.launch()
