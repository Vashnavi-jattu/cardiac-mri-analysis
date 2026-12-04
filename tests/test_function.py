import numpy as np
import pytest

from cardiac_mri.function import agreement, cardiac_indices, interpret_lvef, volume_ml


def _mask(lv: int, rv: int, myo: int) -> np.ndarray:
    m = np.zeros(1000, dtype=np.uint8)
    m[:lv] = 3
    m[lv : lv + rv] = 1
    m[lv + rv : lv + rv + myo] = 2
    return m.reshape(10, 10, 10)


def test_volume_uses_voxel_spacing():
    m = _mask(lv=100, rv=0, myo=0)
    # 100 voxels of 2 x 2 x 10 mm = 4000 mm^3 = 4 ml
    assert volume_ml(m, 3, (2.0, 2.0, 10.0)) == pytest.approx(4.0)


def test_ejection_fraction_and_mass():
    sp = (1.0, 1.0, 10.0)  # 10 mm^3 per voxel -> 100 voxels = 1 ml
    ed, es = _mask(lv=500, rv=400, myo=100), _mask(lv=200, rv=200, myo=120)
    idx = cardiac_indices(ed, es, sp, sp, bsa=2.0)
    assert idx["LV_EDV"] == pytest.approx(5.0)
    assert idx["LV_ESV"] == pytest.approx(2.0)
    assert idx["LV_EF"] == pytest.approx(60.0)
    assert idx["RV_EF"] == pytest.approx(50.0)
    assert idx["MYO_mass"] == pytest.approx(1.0 * 1.05)
    assert idx["LV_EDV_i"] == pytest.approx(2.5)


def test_empty_ventricle_gives_nan_ef():
    sp = (1.0, 1.0, 1.0)
    idx = cardiac_indices(np.zeros((4, 4, 4)), np.zeros((4, 4, 4)), sp, sp)
    assert np.isnan(idx["LV_EF"])


@pytest.mark.parametrize("ef,label", [(30, "reduced"), (45, "mildly"), (60, "normal"), (80, "hyper")])
def test_interpret_lvef(ef, label):
    assert interpret_lvef(ef).startswith(label)


def test_agreement_bland_altman():
    ref = np.array([50.0, 60.0, 70.0, 40.0])
    a = agreement(ref + 2.0, ref)
    assert a["bias"] == pytest.approx(2.0)
    assert a["mae"] == pytest.approx(2.0)
    assert a["pearson_r"] == pytest.approx(1.0)
    assert a["loa_low"] == pytest.approx(2.0) and a["loa_high"] == pytest.approx(2.0)
