"""ACDC cardiac cine-MRI: patient metadata, NIfTI loading, preprocessing and 2-D slice datasets.

ACDC layout (one folder per patient)::

    <root>/patient001/Info.cfg                  ED, ES, Group, Height, Weight, NbFrame
    <root>/patient001/patient001_frame01.nii    short-axis stack [H, W, Z] at end-diastole
    <root>/patient001/patient001_frame01_gt.nii labels: 0 bg, 1 RV cavity, 2 LV myocardium, 3 LV cavity

Every slice is resampled in-plane to a common pixel spacing (``TARGET_SPACING`` mm) and
centre-cropped / padded to ``CROP`` pixels, so the network sees anatomy at a consistent scale
regardless of the scanner's resolution. Predictions are mapped back to native resolution for
volume measurements.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

CLASSES = ("background", "RV", "MYO", "LV")
GROUPS = ("NOR", "DCM", "HCM", "MINF", "RV")  # normal, dilated / hypertrophic cardiomyopathy, infarction, abnormal RV
TARGET_SPACING = 1.25  # mm per pixel after resampling
CROP = 192  # pixels -> 240 mm field of view, enough for every ACDC heart


@dataclass
class Patient:
    pid: str
    folder: Path
    ed: int
    es: int
    group: str | None
    height: float | None
    weight: float | None
    frames: int | None = None
    meta: dict = field(default_factory=dict)

    def image_path(self, phase: str) -> Path:
        frame = self.ed if phase == "ED" else self.es
        return self._find(f"{self.pid}_frame{frame:02d}")

    def mask_path(self, phase: str) -> Path | None:
        frame = self.ed if phase == "ED" else self.es
        try:
            return self._find(f"{self.pid}_frame{frame:02d}_gt")
        except FileNotFoundError:
            return None

    def _find(self, stem: str) -> Path:
        for ext in (".nii.gz", ".nii"):
            p = self.folder / f"{stem}{ext}"
            if p.exists():
                return p
        raise FileNotFoundError(self.folder / f"{stem}.nii[.gz]")

    @property
    def bsa(self) -> float | None:
        """Body surface area (m^2, Mosteller formula), used to index volumes by body size."""
        if self.height and self.weight:
            return float(np.sqrt(self.height * self.weight / 3600.0))
        return None


def read_info(path: Path) -> dict[str, str]:
    info = {}
    for line in Path(path).read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            info[k.strip()] = v.strip()
    return info


def load_patient(folder: str | Path) -> Patient:
    folder = Path(folder)
    info = read_info(folder / "Info.cfg")

    def num(key):
        try:
            return float(info[key])
        except (KeyError, ValueError):
            return None

    return Patient(
        pid=folder.name,
        folder=folder,
        ed=int(info["ED"]),
        es=int(info["ES"]),
        group=info.get("Group"),
        height=num("Height"),
        weight=num("Weight"),
        frames=int(num("NbFrame")) if num("NbFrame") else None,
        meta=info,
    )


def list_patients(*roots: str | Path) -> list[Patient]:
    """All patient folders (containing Info.cfg) under the given roots, sorted by id."""
    patients = []
    for root in roots:
        for d in sorted(Path(root).expanduser().iterdir()):
            if d.is_dir() and re.match(r"patient\d+", d.name) and (d / "Info.cfg").exists():
                patients.append(load_patient(d))
    return sorted(patients, key=lambda p: p.pid)


def load_nifti(path: str | Path) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Return the volume [H, W, Z] and its voxel spacing (mm)."""
    import nibabel as nib

    img = nib.load(str(path))
    spacing = tuple(float(s) for s in img.header.get_zooms()[:3])
    return np.asarray(img.dataobj), spacing  # type: ignore[return-value]


def normalize_volume(vol: np.ndarray) -> np.ndarray:
    """Clip to the 1st-99th intensity percentiles, then z-score (robust to bright artefacts)."""
    vol = vol.astype(np.float32)
    lo, hi = np.percentile(vol, (1, 99))
    vol = np.clip(vol, lo, hi)
    return (vol - vol.mean()) / (vol.std() + 1e-6)


def _center_crop_or_pad(x: torch.Tensor, size: int) -> torch.Tensor:
    """x: [..., H, W] -> [..., size, size], centred."""
    h, w = x.shape[-2:]
    ph, pw = max(size - h, 0), max(size - w, 0)
    if ph or pw:
        x = F.pad(x, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2))
    h, w = x.shape[-2:]
    top, left = (h - size) // 2, (w - size) // 2
    return x[..., top : top + size, left : left + size]


def to_network_space(
    vol: np.ndarray,
    spacing: tuple[float, ...],
    mask: np.ndarray | None = None,
    crop: int = CROP,
    target: float = TARGET_SPACING,
):
    """Native [H, W, Z] -> network input [Z, 1, crop, crop] (and labels [Z, crop, crop])."""
    img = torch.from_numpy(normalize_volume(vol)).float().permute(2, 0, 1)[:, None]  # [Z, 1, H, W]
    h, w = vol.shape[:2]
    new_hw = (max(1, round(h * spacing[0] / target)), max(1, round(w * spacing[1] / target)))
    img = _center_crop_or_pad(F.interpolate(img, size=new_hw, mode="bilinear", align_corners=False), crop)
    if mask is None:
        return img, None
    lab = torch.from_numpy(mask.astype(np.int64)).permute(2, 0, 1)[:, None].float()
    lab = F.interpolate(lab, size=new_hw, mode="nearest-exact")
    return img, _center_crop_or_pad(lab, crop)[:, 0].long()


def from_network_space(
    probs: torch.Tensor, native_hw: tuple[int, int], spacing: tuple[float, ...], target: float = TARGET_SPACING
) -> torch.Tensor:
    """Network probabilities [Z, C, crop, crop] -> native-resolution probabilities [Z, C, H, W]."""
    h, w = native_hw
    new_hw = (max(1, round(h * spacing[0] / target)), max(1, round(w * spacing[1] / target)))
    crop = probs.shape[-1]
    # Undo the crop/pad: place the crop back in the centre of a resampled-size canvas.
    canvas = torch.zeros(
        probs.shape[0],
        probs.shape[1],
        max(new_hw[0], crop),
        max(new_hw[1], crop),
        dtype=probs.dtype,
        device=probs.device,
    )
    canvas[:, 0] = 1.0  # outside the crop is background
    ch, cw = canvas.shape[-2:]
    top, left = (ch - crop) // 2, (cw - crop) // 2
    canvas[..., top : top + crop, left : left + crop] = probs
    # The canvas matches the padded, resampled image; remove the padding added before cropping.
    ph, pw = max(crop - new_hw[0], 0), max(crop - new_hw[1], 0)
    canvas = canvas[..., ph // 2 : ph // 2 + new_hw[0], pw // 2 : pw // 2 + new_hw[1]]
    return F.interpolate(canvas, size=(h, w), mode="bilinear", align_corners=False)


# --------------------------------------------------------------------------- training dataset


class SliceDataset(Dataset):
    """All annotated ED and ES slices of a set of patients, preprocessed once and held in memory."""

    def __init__(self, patients: list[Patient], augment: bool = False, crop: int = CROP) -> None:
        images, labels = [], []
        for p in patients:
            for phase in ("ED", "ES"):
                mpath = p.mask_path(phase)
                if mpath is None:
                    continue
                vol, spacing = load_nifti(p.image_path(phase))
                mask, _ = load_nifti(mpath)
                img, lab = to_network_space(vol, spacing, mask, crop)
                images.append(img)
                labels.append(lab)
        if not images:
            raise ValueError("No annotated slices found (are the *_gt.nii files present?)")
        self.images = torch.cat(images)  # [N, 1, crop, crop]
        self.labels = torch.cat(labels)  # [N, crop, crop]
        self.augment = augment

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int):
        img, lab = self.images[i], self.labels[i]
        if self.augment:
            img, lab = random_augment(img, lab)
        return img, lab


def random_augment(img: torch.Tensor, lab: torch.Tensor):
    """Random rotation (+-20 deg), scaling (0.85-1.15), flips and gamma; image and mask move together."""
    angle = float(np.deg2rad(np.random.uniform(-20, 20)))
    scale = float(np.random.uniform(0.85, 1.15))
    cos, sin = np.cos(angle) / scale, np.sin(angle) / scale
    tx, ty = np.random.uniform(-0.08, 0.08, 2)
    theta = torch.tensor([[cos, -sin, tx], [sin, cos, ty]], dtype=torch.float32)[None]
    grid = F.affine_grid(theta, (1, 1, *img.shape[-2:]), align_corners=False)
    img = F.grid_sample(img[None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
    lab = F.grid_sample(lab[None, None].float(), grid, mode="nearest", align_corners=False)[0, 0].long()
    if np.random.rand() < 0.5:
        img, lab = img.flip(-1), lab.flip(-1)
    if np.random.rand() < 0.5:
        img, lab = img.flip(-2), lab.flip(-2)
    if np.random.rand() < 0.5:  # gamma on min-max rescaled intensities, then back
        lo, hi = img.min(), img.max()
        img = ((img - lo) / (hi - lo + 1e-6)) ** float(np.random.uniform(0.7, 1.5)) * (hi - lo) + lo
    return img, lab


def split_patients(patients: list[Patient], val_fraction: float, seed: int = 42) -> tuple[list, list]:
    """Patient-level split, stratified by diagnostic group so every pathology appears in both sets."""
    rng = np.random.default_rng(seed)
    train, val = [], []
    by_group: dict[str | None, list[Patient]] = {}
    for p in patients:
        by_group.setdefault(p.group, []).append(p)
    for group in sorted(by_group, key=str):
        members = list(by_group[group])
        rng.shuffle(members)
        n_val = max(1, round(len(members) * val_fraction)) if len(members) > 1 else 0
        val += members[:n_val]
        train += members[n_val:]
    return sorted(train, key=lambda p: p.pid), sorted(val, key=lambda p: p.pid)
