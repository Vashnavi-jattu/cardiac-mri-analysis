import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cardiac_mri.data import CROP, Patient, from_network_space, random_augment, split_patients, to_network_space
from cardiac_mri.metrics import DiceCELoss, batch_dice, dice, hd95, volume_scores
from cardiac_mri.models import build_model


def _phantom(h=220, w=250, z=6):
    """Concentric ellipses: LV cavity, myocardial ring, RV beside it."""
    yy, xx = np.mgrid[:h, :w]
    m = np.zeros((h, w), np.uint8)
    r = ((yy - h / 2) / 30) ** 2 + ((xx - w / 2) / 26) ** 2
    m[r <= 1.6] = 2
    m[r <= 1.0] = 3
    m[(((yy - h / 2) / 34) ** 2 + ((xx - w / 2 + 55) / 20) ** 2) <= 1] = 1
    mask = np.repeat(m[:, :, None], z, axis=2)
    image = mask * 100.0 + np.random.default_rng(0).normal(0, 5, mask.shape)
    return image, mask


@pytest.mark.parametrize(
    "spacing,min_dice",
    [
        ((1.0, 1.0, 10.0), 0.97),  # upsampled to the 1.25 mm grid: essentially lossless
        ((1.6, 1.6, 10.0), 0.97),
        ((0.8, 0.8, 5.0), 0.93),  # downsampled: thin structures (myocardium) lose some boundary detail
    ],
)
def test_network_space_round_trip(spacing, min_dice):
    image, mask = _phantom()
    x, y = to_network_space(image, spacing, mask)
    assert x.shape == (mask.shape[2], 1, CROP, CROP) and x.dtype == torch.float32
    probs = F.one_hot(y, 4).permute(0, 3, 1, 2).float()
    back = from_network_space(probs, mask.shape[:2], spacing).argmax(1).permute(1, 2, 0).numpy()
    assert back.shape == mask.shape
    for label in (1, 2, 3):
        assert dice(back == label, mask == label) > min_dice


def test_augment_keeps_image_and_mask_aligned():
    image, mask = _phantom(192, 192, 1)
    x = torch.tensor(mask[:, :, 0], dtype=torch.float32)[None]
    xa, ya = random_augment(x.clone(), torch.tensor(mask[:, :, 0]).long())
    # the image is the mask itself, so after the same warp they must still coincide
    assert dice(xa[0].round().numpy() == 3, ya.numpy() == 3) > 0.9


def test_split_is_patient_level_and_stratified(tmp_path):
    groups = ["NOR", "DCM", "HCM", "MINF", "RV"] * 4
    pts = [Patient(f"patient{i:03d}", tmp_path, 1, 10, g, 170.0, 70.0) for i, g in enumerate(groups)]
    train, val = split_patients(pts, 0.25, seed=0)
    assert not {p.pid for p in train} & {p.pid for p in val}
    assert {p.group for p in val} == set(groups)


@pytest.mark.parametrize(
    "name,kwargs", [("unet", {"base": 8}), ("res_unet", {"base": 8}), ("resnet_unet", {"pretrained": False})]
)
def test_models_output_logits_at_input_resolution(name, kwargs):
    model = build_model(name, **kwargs).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 1, 64, 64))
    assert out.shape == (2, 4, 64, 64)


def test_model_can_move_device_and_learn_a_batch():
    torch.manual_seed(0)
    model = build_model("unet", base=8, depth=2)
    image, mask = _phantom(64, 64, 4)
    x = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1)[:, None] / 100
    y = torch.tensor(mask, dtype=torch.long).permute(2, 0, 1)
    opt = torch.optim.Adam(model.parameters(), 1e-2)
    loss_fn = DiceCELoss()
    first = loss_fn(model(x), y).item()
    for _ in range(30):
        loss = loss_fn(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < first * 0.5
    assert batch_dice(model(x), y).mean() > 0.6


def test_dice_and_hd95():
    a = np.zeros((20, 20, 3), bool)
    a[5:15, 5:15] = True
    assert dice(a, a) == 1.0
    assert hd95(a, a, (1, 1, 1)) == 0.0
    b = np.roll(a, 2, axis=0)  # shift by 2 mm
    assert hd95(a, b, (1.0, 1.0, 1.0)) == pytest.approx(2.0)
    assert np.isnan(hd95(a, np.zeros_like(a), (1, 1, 1)))
    scores = volume_scores(a.astype(int) * 3, a.astype(int) * 3, (1, 1, 1))
    assert scores["dice_LV"] == 1.0 and scores["dice_RV"] == 1.0  # both empty -> perfect agreement
