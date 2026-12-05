"""Export a trained run for the in-browser demo in ``web/``.

    python scripts/build_web.py --run runs/res_unet_dev [--compare runs/unet_dev runs/resnet_unet_dev]

Writes ``web/model/``:
  model.onnx    segmentation network (input ``image`` [N, 1, 192, 192], output ``logits`` [N, 4, 192, 192])
  forest.json   the diagnosis random forest as plain arrays, evaluated by ``web/js/forest.js``
  results.json  held-out test results shown on the page

The ONNX output is checked against PyTorch, and the forest export against scikit-learn.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from cardiac_mri.data import CROP
from cardiac_mri.inference import load_model

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"unet": "U-Net", "res_unet": "Residual U-Net", "resnet_unet": "ResNet-34 U-Net"}


def export_onnx(run: Path, out: Path) -> None:
    import onnxruntime as ort

    model = load_model(run / "best.pt", "cpu")
    dummy = torch.randn(1, 1, CROP, CROP)
    torch.onnx.export(
        model,
        dummy,
        str(out),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    x = torch.randn(3, 1, CROP, CROP)
    with torch.no_grad():
        ref = model(x).numpy()
    got = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).run(None, {"image": x.numpy()})[0]
    err = float(np.abs(ref - got).max())
    print(f"ONNX model: {out.stat().st_size / 1e6:.1f} MB, max |torch - onnx| = {err:.2e}")
    assert err < 1e-3, "ONNX export does not match PyTorch"


def export_forest(run: Path, out: Path) -> None:
    bundle = joblib.load(run / "diagnosis.joblib")
    clf, features = bundle["model"], bundle["features"]
    trees = []
    for est in clf.estimators_:
        t = est.tree_
        leaves = t.children_left == -1
        value = t.value[:, 0, :]
        value = value / value.sum(1, keepdims=True)
        trees.append(
            {
                "left": t.children_left.tolist(),
                "right": t.children_right.tolist(),
                "feature": t.feature.tolist(),
                "threshold": t.threshold.tolist(),
                "value": [v.round(6).tolist() if leaf else None for v, leaf in zip(value, leaves, strict=True)],
            }
        )
    out.write_text(json.dumps({"classes": clf.classes_.tolist(), "features": features, "trees": trees}))

    # check: same probabilities as scikit-learn on random feature vectors
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (200, len(features))) * np.array([150, 100, 80, 150, 100, 80, 120, 3, 2, 1.5])
    ref = clf.predict_proba(X)
    got = np.array([_forest_proba(trees, x) for x in X.astype(np.float32)])
    err = float(np.abs(ref - got).max())
    print(f"Forest: {len(trees)} trees, {out.stat().st_size / 1e3:.0f} kB, max |sklearn - export| = {err:.1e}")
    assert err < 1e-4, "forest export does not match scikit-learn"


def _forest_proba(trees: list[dict], x: np.ndarray) -> np.ndarray:
    total = 0
    for t in trees:
        node = 0
        while t["left"][node] != -1:
            node = t["left"][node] if x[t["feature"][node]] <= t["threshold"][node] else t["right"][node]
        total = total + np.array(t["value"][node])
    return total / len(trees)


def results(run: Path, compare: list[Path]) -> dict:
    def summary(r: Path) -> dict:
        rep = json.loads((r / "report.json").read_text())
        seg, clin = rep["test"]["segmentation"], rep["test"]["clinical"]
        model = rep["config"]["model"]
        return {
            "model": NAMES.get(model, model),
            "parameters": rep["train"]["parameters"],
            "patients": rep["test"]["patients"],
            "dice": {s: seg[f"dice_{s}"]["mean"] for s in ("LV", "MYO", "RV")},
            "hd95": {s: seg[f"hd95_{s}"]["mean"] for s in ("LV", "MYO", "RV")},
            "clinical": {k: {"mae": v["mae"], "r": v["pearson_r"]} for k, v in clin.items()},
            "diagnosis_accuracy": rep["diagnosis_test"]["accuracy"],
        }

    return {"deployed": summary(run), "compared": [summary(r) for r in compare if (r / "report.json").exists()]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="training output folder (best.pt, diagnosis.joblib, report.json)")
    ap.add_argument("--compare", nargs="*", default=[], help="other runs to list in the results table")
    ap.add_argument("--out", default=str(ROOT / "web" / "model"))
    a = ap.parse_args()

    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    export_onnx(run, out / "model.onnx")
    export_forest(run, out / "forest.json")
    (out / "results.json").write_text(json.dumps(results(run, [Path(c) for c in a.compare]), indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
