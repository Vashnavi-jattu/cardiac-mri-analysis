"""Command-line interface.

cardiac experiment --data data/acdc/training --test-data data/acdc/testing --out runs/unet
cardiac experiment --data data/acdc_testing --holdout-per-group 2 --out runs/dev   # one folder only
cardiac predict --checkpoint runs/unet/best.pt --patient data/acdc/testing/patient101
cardiac export --checkpoint runs/unet/best.pt --out runs/unet/model.onnx
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _holdout(patients, per_group: int, seed: int) -> list:
    rng = np.random.default_rng(seed)
    chosen = []
    for group in sorted({p.group for p in patients}, key=str):
        members = [p for p in patients if p.group == group]
        chosen += [members[i] for i in rng.permutation(len(members))[:per_group]]
    return sorted(chosen, key=lambda p: p.pid)


def cmd_experiment(args) -> None:
    from cardiac_mri.data import list_patients
    from cardiac_mri.diagnosis import cross_validate, features_from_masks, train_classifier
    from cardiac_mri.evaluate import evaluate
    from cardiac_mri.inference import analyse_patient, load_model
    from cardiac_mri.train import train

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pool = list_patients(*args.data)
    if args.test_data:
        test = list_patients(*args.test_data)
    else:
        test = _holdout(pool, args.holdout_per_group, args.seed)
    test_ids = {p.pid for p in test}
    train_pool = [p for p in pool if p.pid not in test_ids]
    print(f"{len(train_pool)} development patients, {len(test)} test patients: {sorted(test_ids)}")

    # 1. segmentation network
    summary = train(
        args.data,
        out,
        holdout=sorted(test_ids),
        max_batches=args.max_batches,
        device=args.device,
        model=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        model_args=json.loads(args.model_args) if args.model_args else None,
    )
    model = load_model(out / "best.pt", args.device)

    # 2. segmentation + clinical evaluation on the untouched test patients
    report = {"train": {k: v for k, v in summary.items() if k != "config"}, "config": summary["config"]}
    report["test"] = evaluate(model, test, out / "test", tta=not args.no_tta)

    # 3. diagnosis: fit on ground-truth features of development patients, apply to predicted features
    report["diagnosis_cv"] = cross_validate(train_pool, seed=args.seed)
    train_classifier(train_pool, out / "diagnosis.joblib", args.seed)
    import joblib

    clf = joblib.load(out / "diagnosis.joblib")["model"]
    correct = []
    for p in test:
        res = analyse_patient(model, p.image_path("ED"), p.image_path("ES"), p.bsa, tta=not args.no_tta)
        f = features_from_masks(res["ED"].labels, res["ES"].labels, res["ED"].spacing, res["ES"].spacing, p.bsa)
        pred = clf.predict(np.array([[f[k] for k in sorted(f, key=list(f).index)]]))[0]
        correct.append(pred == p.group)
    report["diagnosis_test"] = {"accuracy": float(np.mean(correct)), "n": len(correct)}
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    print_report(report)


def print_report(report: dict) -> None:
    seg, clin = report["test"]["segmentation"], report["test"]["clinical"]
    print("\n=== Test set ({} patients) ===".format(report["test"]["patients"]))
    for s in ("LV", "RV", "MYO"):
        print(
            f"  {s:3s}  Dice {seg[f'dice_{s}']['mean']:.3f} +- {seg[f'dice_{s}']['std']:.3f}   "
            f"HD95 {seg[f'hd95_{s}']['mean']:.1f} mm"
        )
    for k, a in clin.items():
        print(f"  {k:9s} MAE {a['mae']:.2f}  r {a['pearson_r']:.3f}  bias {a['bias']:+.2f}")
    print(f"  Diagnosis (5-fold CV, GT features): {report['diagnosis_cv']['accuracy']:.1%}")
    print(f"  Diagnosis (test, predicted masks):  {report['diagnosis_test']['accuracy']:.1%}")


def cmd_predict(args) -> None:
    from cardiac_mri.data import load_patient
    from cardiac_mri.function import interpret_lvef
    from cardiac_mri.inference import analyse_patient, load_model

    model = load_model(args.checkpoint, args.device)
    p = load_patient(args.patient)
    res = analyse_patient(model, p.image_path("ED"), p.image_path("ES"), p.bsa)
    idx = res["indices"]
    print(
        f"{p.pid}: LV EF {idx['LV_EF']:.1f}% ({interpret_lvef(idx['LV_EF'])}), "
        f"LV EDV {idx['LV_EDV']:.0f} ml, RV EF {idx['RV_EF']:.1f}%, myocardial mass {idx['MYO_mass']:.0f} g"
    )
    print(json.dumps({k: round(v, 2) for k, v in idx.items()}, indent=2))


def cmd_export(args) -> None:
    import torch

    from cardiac_mri.data import CROP
    from cardiac_mri.inference import load_model

    model = load_model(args.checkpoint, "cpu")
    dummy = torch.randn(1, 1, CROP, CROP)
    torch.onnx.export(
        model,
        dummy,
        args.out,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    print(f"Exported ONNX model to {args.out}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="cardiac", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("experiment", help="train, evaluate and fit the diagnosis model")
    e.add_argument("--data", nargs="+", required=True, help="folder(s) of patientXXX directories for development")
    e.add_argument("--test-data", nargs="+", help="separate test folder(s); otherwise hold out patients from --data")
    e.add_argument("--holdout-per-group", type=int, default=2)
    e.add_argument("--out", required=True)
    e.add_argument("--model", default="unet", choices=["unet", "res_unet", "resnet_unet"])
    e.add_argument("--model-args", help="JSON, e.g. '{\"base\": 48}'")
    e.add_argument("--epochs", type=int, default=60)
    e.add_argument("--batch-size", type=int, default=16)
    e.add_argument("--lr", type=float, default=1e-3)
    e.add_argument("--seed", type=int, default=42)
    e.add_argument("--device", default="auto")
    e.add_argument("--max-batches", type=int, help="limit batches per epoch (smoke tests)")
    e.add_argument("--no-tta", action="store_true")
    e.set_defaults(func=cmd_experiment)

    p = sub.add_parser("predict", help="analyse one patient folder")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--patient", required=True)
    p.add_argument("--device", default="auto")
    p.set_defaults(func=cmd_predict)

    x = sub.add_parser("export", help="export the network to ONNX")
    x.add_argument("--checkpoint", required=True)
    x.add_argument("--out", required=True)
    x.set_defaults(func=cmd_export)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
