"""Clinical cardiac function indices from end-diastolic (ED) and end-systolic (ES) segmentations.

* EDV / ESV - cavity volume at ED / ES (ml) = voxel count x voxel volume
* SV        - stroke volume = EDV - ESV
* EF        - ejection fraction (%) = SV / EDV x 100; normal LV EF is roughly 55-70 %
* Myocardial mass (g) = myocardium volume x 1.05 g/ml (myocardial tissue density), measured at ED

Indices are also reported indexed by body-surface area (``_i`` suffix, per m^2) when height and
weight are known, which is how clinical reference ranges are usually expressed.
"""

from __future__ import annotations

import numpy as np

MYOCARDIAL_DENSITY = 1.05  # g/ml
RV, MYO, LV = 1, 2, 3


def volume_ml(mask: np.ndarray, label: int, spacing: tuple[float, ...]) -> float:
    return float((mask == label).sum() * np.prod(spacing[:3]) / 1000.0)


def cardiac_indices(ed_mask: np.ndarray, es_mask: np.ndarray, ed_spacing, es_spacing,
                    bsa: float | None = None) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, label in (("LV", LV), ("RV", RV)):
        edv = volume_ml(ed_mask, label, ed_spacing)
        esv = volume_ml(es_mask, label, es_spacing)
        out[f"{name}_EDV"] = edv
        out[f"{name}_ESV"] = esv
        out[f"{name}_SV"] = edv - esv
        out[f"{name}_EF"] = 100.0 * (edv - esv) / edv if edv > 0 else float("nan")
    out["MYO_mass"] = volume_ml(ed_mask, MYO, ed_spacing) * MYOCARDIAL_DENSITY
    out["MYO_ES_volume"] = volume_ml(es_mask, MYO, es_spacing)
    if bsa:
        for key in ("LV_EDV", "LV_ESV", "RV_EDV", "RV_ESV", "MYO_mass"):
            out[f"{key}_i"] = out[key] / bsa
    return out


def interpret_lvef(ef: float) -> str:
    """Coarse category used in heart-failure guidelines (HFrEF / HFmrEF / normal)."""
    if np.isnan(ef):
        return "unknown"
    if ef < 40:
        return "reduced (<40%)"
    if ef < 50:
        return "mildly reduced (40-49%)"
    if ef <= 75:
        return "normal (50-75%)"
    return "hyperdynamic (>75%)"


def agreement(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    """Agreement between predicted and reference measurements: MAE, Pearson r, Bland-Altman bias/limits."""
    pred, ref = np.asarray(pred, float), np.asarray(ref, float)
    ok = ~(np.isnan(pred) | np.isnan(ref))
    pred, ref = pred[ok], ref[ok]
    diff = pred - ref
    r = float(np.corrcoef(pred, ref)[0, 1]) if len(pred) > 2 and pred.std() > 0 and ref.std() > 0 else float("nan")
    return {
        "mae": float(np.abs(diff).mean()),
        "pearson_r": r,
        "bias": float(diff.mean()),
        "loa_low": float(diff.mean() - 1.96 * diff.std(ddof=1)) if len(diff) > 1 else float("nan"),
        "loa_high": float(diff.mean() + 1.96 * diff.std(ddof=1)) if len(diff) > 1 else float("nan"),
        "n": int(len(diff)),
    }
