"""Automated diagnosis from cardiac function features (ACDC challenge, task 2).

Five classes: NOR (normal), DCM (dilated cardiomyopathy), HCM (hypertrophic cardiomyopathy),
MINF (previous myocardial infarction), RV (abnormal right ventricle).

The classifier is trained on features measured from *ground-truth* masks of training patients and
applied to features measured from the *network's* masks on test patients, so its accuracy
reflects the whole pipeline (segmentation errors included).
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from cardiac_mri.data import Patient
from cardiac_mri.function import cardiac_indices

FEATURES = ["LV_EDV_i", "LV_ESV_i", "LV_EF", "RV_EDV_i", "RV_ESV_i", "RV_EF", "MYO_mass_i",
            "RV_LV_EDV_ratio", "MYO_LV_ratio", "MYO_ES_ED_ratio"]


def features_from_masks(ed_mask, es_mask, ed_spacing, es_spacing, bsa: float | None) -> dict[str, float]:
    idx = cardiac_indices(ed_mask, es_mask, ed_spacing, es_spacing, bsa or 1.0)
    idx["RV_LV_EDV_ratio"] = idx["RV_EDV"] / max(idx["LV_EDV"], 1e-6)
    idx["MYO_LV_ratio"] = idx["MYO_mass"] / max(idx["LV_EDV"], 1e-6)  # wall mass relative to cavity size
    idx["MYO_ES_ED_ratio"] = idx["MYO_ES_volume"] / max(idx["MYO_mass"] / 1.05, 1e-6)  # wall thickening proxy
    return {k: idx[k] for k in FEATURES}


def ground_truth_features(p: Patient) -> dict[str, float]:
    from cardiac_mri.data import load_nifti

    ed, ed_sp = load_nifti(p.mask_path("ED"))
    es, es_sp = load_nifti(p.mask_path("ES"))
    return features_from_masks(ed.astype(int), es.astype(int), ed_sp, es_sp, p.bsa)


def make_classifier(seed: int = 42) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced", random_state=seed)


def cross_validate(patients: list[Patient], folds: int = 5, seed: int = 42) -> dict:
    """Stratified k-fold accuracy using ground-truth features (an upper bound for the pipeline)."""
    X = pd.DataFrame([ground_truth_features(p) for p in patients])[FEATURES].to_numpy()
    y = np.array([p.group for p in patients])
    folds = min(folds, int(pd.Series(y).value_counts().min()))
    pred = cross_val_predict(make_classifier(seed), X, y, cv=StratifiedKFold(folds, shuffle=True, random_state=seed))
    labels = sorted(set(y))
    cm = pd.crosstab(pd.Series(y, name="true"), pd.Series(pred, name="pred")).reindex(index=labels, columns=labels,
                                                                                     fill_value=0)
    return {"accuracy": float((pred == y).mean()), "folds": folds, "n": len(y), "confusion": cm.to_dict()}


def train_classifier(patients: list[Patient], out_path: str | Path, seed: int = 42):
    X = pd.DataFrame([ground_truth_features(p) for p in patients])[FEATURES]
    y = [p.group for p in patients]
    clf = make_classifier(seed).fit(X.to_numpy(), y)
    joblib.dump({"model": clf, "features": FEATURES}, out_path)
    importances = dict(sorted(zip(FEATURES, clf.feature_importances_.tolist(), strict=True), key=lambda kv: -kv[1]))
    Path(out_path).with_suffix(".json").write_text(json.dumps({"feature_importance": importances}, indent=2))
    return clf


def predict_diagnosis(classifier_path: str | Path, features: dict[str, float]) -> dict[str, float]:
    bundle = joblib.load(classifier_path)
    clf = bundle["model"]
    x = np.array([[features[k] for k in bundle["features"]]])
    return dict(zip(clf.classes_, clf.predict_proba(x)[0].tolist(), strict=True))
