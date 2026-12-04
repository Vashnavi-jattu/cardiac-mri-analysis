"""Segment whole ED/ES volumes and turn the masks into clinical measurements."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from cardiac_mri.data import from_network_space, load_nifti, to_network_space
from cardiac_mri.function import cardiac_indices
from cardiac_mri.models import build_model
from cardiac_mri.utils import get_device


def load_model(checkpoint: str | Path, device: str | torch.device = "auto") -> torch.nn.Module:
    dev = get_device(device) if isinstance(device, str) else device
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    args = dict(ckpt.get("model_args", {}))
    if ckpt["model"] == "resnet_unet":
        args["pretrained"] = False  # weights come from the checkpoint
    model = build_model(ckpt["model"], **args)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(dev).eval()


@dataclass
class Segmentation:
    labels: np.ndarray  # [H, W, Z] int
    probs: np.ndarray  # [4, H, W, Z] float32
    spacing: tuple[float, float, float]

    @property
    def uncertainty(self) -> np.ndarray:
        """Normalised predictive entropy per voxel in [0, 1]: high where the model is unsure."""
        p = np.clip(self.probs, 1e-8, 1)
        return (-(p * np.log(p)).sum(0) / np.log(p.shape[0])).astype(np.float32)


@torch.no_grad()
def segment_volume(
    model: torch.nn.Module, volume: np.ndarray, spacing, tta: bool = True, batch_size: int = 16
) -> Segmentation:
    """Slice-wise segmentation at native resolution, with optional flip test-time augmentation."""
    device = next(model.parameters()).device
    x, _ = to_network_space(volume, spacing)
    probs = []
    for i in range(0, len(x), batch_size):
        xb = x[i : i + batch_size].to(device)
        p = model(xb).softmax(1)
        if tta:  # average over horizontal / vertical flips
            p = p + model(xb.flip(-1)).softmax(1).flip(-1) + model(xb.flip(-2)).softmax(1).flip(-2)
            p = p / 3
        probs.append(p.cpu())
    native = from_network_space(torch.cat(probs), volume.shape[:2], spacing)  # [Z, C, H, W]
    native = native.permute(1, 2, 3, 0).numpy()  # [C, H, W, Z]
    return Segmentation(
        labels=native.argmax(0).astype(np.uint8), probs=native.astype(np.float32), spacing=tuple(spacing)
    )


def analyse_patient(model, ed_path, es_path, bsa: float | None = None, tta: bool = True) -> dict:
    """Full pipeline for one patient: ED + ES images -> masks -> volumes, EF and myocardial mass."""
    ed_vol, ed_sp = load_nifti(ed_path)
    es_vol, es_sp = load_nifti(es_path)
    ed = segment_volume(model, ed_vol, ed_sp, tta)
    es = segment_volume(model, es_vol, es_sp, tta)
    return {
        "ED": ed,
        "ES": es,
        "ED_image": ed_vol,
        "ES_image": es_vol,
        "indices": cardiac_indices(ed.labels, es.labels, ed_sp, es_sp, bsa),
    }
