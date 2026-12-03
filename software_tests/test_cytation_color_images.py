"""tools/cytation_color_images.py on synthetic Gen5-style TIFFs (no hardware)."""
import os
import time

import numpy as np
import pytest
from PIL import Image

from tools import cytation_color_images as cci


def _meta(shutter, gain, led):
    return (f"<OME><BTIImageMetaData><ShutterSpeedMS>{shutter}</ShutterSpeedMS>"
            f"<CameraGain>{gain}</CameraGain><LEDIntensity>{led}</LEDIntensity></BTIImageMetaData></OME>")


def _vignette(n=200):
    y, x = np.mgrid[0:n, 0:n] / (n - 1) - 0.5
    return 1.0 - 1.2 * (x ** 2 + y ** 2)  # bright center, darker corners


def _write_well(folder, well, transmittance, shutter=(18, 34, 36), gain=(0, 0, 0), led=5, base=30000):
    folder.mkdir(parents=True, exist_ok=True)
    for k, (ch, t, s, g) in enumerate(zip(cci.CHANNELS, transmittance, shutter, gain), start=1):
        # counts scale with exposure (shutter x gain), the illumination pattern and the sample
        counts = base * _vignette() * t * (s / 30) * 10 ** (g / 20)
        img = Image.fromarray(np.clip(counts, 0, 65000).astype(np.uint16), mode="I;16")
        img.save(folder / f"{well}_01_{k}_1_{ch}_001.tif", tiffinfo={270: _meta(s, g, led if np.isscalar(led) else led[k - 1])})


def test_camera_absorbance_corrects_vignetting_and_exposure(tmp_path):
    read = tmp_path / "Images" / "exp" / "plate"
    _write_well(read, "E1", (1, 1, 1))
    _write_well(read, "F1", (1, 1, 1), gain=(0.3, 0.3, 0.3))     # gain differs: corrected
    _write_well(read, "A1", (1.0, 0.5, 0.25), gain=(0.1, 0.2, 0))
    out = cci.analyze_read(read, ["A1"], ["E1", "F1"])
    np.testing.assert_allclose(out["A1"]["camera_abs"], [0.0, np.log10(2), np.log10(4)], atol=0.01)
    np.testing.assert_allclose(out["E1"]["camera_abs"], [0, 0, 0], atol=0.01)
    t = out["A1"]["transmittance"][..., 1]
    assert t.std() / t.mean() < 0.05  # bright center removed by the flat field


def test_led_change_fails_loudly(tmp_path):
    read = tmp_path / "plate"
    _write_well(read, "E1", (1, 1, 1), led=5)
    _write_well(read, "A1", (1, 1, 1), led=7)
    with pytest.raises(ValueError, match="LED intensity differs"):
        cci.analyze_read(read, ["A1"], ["E1"])


def test_missing_metadata_fails_loudly(tmp_path):
    path = tmp_path / "A1_01_1_1_Red_001.tif"
    Image.fromarray(np.zeros((8, 8), np.uint16), mode="I;16").save(path)
    with pytest.raises(ValueError, match="ShutterSpeedMS"):
        cci.exposure(path)


def test_find_read_folder_newest_complete_since(tmp_path):
    root = tmp_path / "Images"
    old = root / "260101_Experiment1" / "260101_Plate 2"
    _write_well(old, "A1", (1, 1, 1))
    os.utime(old, (time.time() - 3600, time.time() - 3600))
    since = time.time()
    new = root / "261202_Experiment1" / "261202_Plate 2"
    _write_well(new, "A1", (1, 1, 1))
    _write_well(new, "E1", (1, 1, 1))
    assert cci.find_read_folder(root, ["A1", "E1"], since) == new
    with pytest.raises(FileNotFoundError, match="B7"):
        cci.find_read_folder(root, ["A1", "B7"], since)
    with pytest.raises(FileNotFoundError, match="not found"):
        cci.find_read_folder(tmp_path / "nope", ["A1"], since)


def test_figure_and_png_written(tmp_path):
    t = np.ones((20, 20, 3)) * [1.0, 0.6, 0.4]
    assert cci.save_png(t, tmp_path / "a.png", size=50).stat().st_size > 100
    rows = [{"label": "T1", "panels": [(t, "A1 target"), (t, "B7 pick\ncam 0.010")]},
            {"label": "T2", "panels": [(t, "B1 target")]}]
    assert cci.figure(rows, tmp_path / "f.png", "test").stat().st_size > 1000
