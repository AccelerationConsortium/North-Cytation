"""Cytation color bright-field images -> corrected color images, camera absorbance, figure.

Gen5 saves one 16-bit grayscale TIFF per color channel per well (the camera is monochrome;
color comes from red, green and blue LEDs in turn):
    <image folder>/<yymmdd_HHMMSS>_<experiment>/<yymmdd_HHMMSS>_Plate N/<well>_01_<k>_1_<Red|Green|Blue>_001.tif
Each TIFF's OME metadata records its exposure: ShutterSpeedMS, CameraGain (dB) and LEDIntensity.

Correction: each channel is divided by its exposure (shutter x gain), then by the mean of the
blank wells' images from the same read, smoothed (flat field). That removes the bright-center
illumination pattern and the camera's color balance, leaving transmittance (1 = like water).
Camera absorbance per channel = -log10(median transmittance over the image); the median
ignores small debris and fibers.
"""
import re
from pathlib import Path

import numpy as np

CHANNELS = ("Red", "Green", "Blue")
WORK_PX = 498          # images are reduced to this size (1992 / 4) before any arithmetic
FLAT_SIGMA_PX = 25     # smoothing of the blank (flat field), in reduced pixels
DISPLAY_WHITE = 235    # transmittance 1 (water) is drawn at this 8-bit value


def channel_file(folder, well, channel):
    hits = sorted(Path(folder).glob(f"{well}_01_*_{channel}_001.tif"))
    return hits[-1] if hits else None


def find_read_folder(image_root, wells, since):
    """Newest plate folder under image_root, changed at or after `since` (epoch s), that holds a
    Red, Green and Blue image for every well. FileNotFoundError if there is none."""
    root = Path(image_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Cytation image folder not found: {root}")
    found = [p for p in root.glob("*/*Plate*") if p.is_dir() and p.stat().st_mtime >= since - 1
             and all(channel_file(p, w, c) for w in wells for c in CHANNELS)]
    if not found:
        raise FileNotFoundError(f"No new image folder under {root} with Red/Green/Blue images for {list(wells)}")
    return max(found, key=lambda p: p.stat().st_mtime)


def exposure(path):
    """{shutter_ms, gain_db, led} from a Gen5 TIFF's metadata; ValueError if any is missing."""
    from PIL import Image
    with Image.open(path) as im:
        text = str(im.tag_v2.get(270, ""))
    values = {}
    for key, tag in (("shutter_ms", "ShutterSpeedMS"), ("gain_db", "CameraGain"), ("led", "LEDIntensity")):
        match = re.search(rf"<{tag}>([^<]+)<", text)
        if not match:
            raise ValueError(f"{Path(path).name}: no {tag} in the image metadata")
        values[key] = float(match.group(1))
    return values


def load_well(folder, well):
    """(reduced image H x W x 3 in counts per ms of exposure, [exposure per channel])."""
    from PIL import Image
    planes, exposures = [], []
    for c in CHANNELS:
        path = channel_file(folder, well, c)
        if path is None:
            raise FileNotFoundError(f"No {c} image for {well} in {folder}")
        e = exposure(path)
        with Image.open(path) as im:
            plane = np.asarray(im.resize((WORK_PX, WORK_PX), Image.BOX), float)
        planes.append(plane / (e["shutter_ms"] * 10 ** (e["gain_db"] / 20)))
        exposures.append(e)
    return np.stack(planes, -1), exposures


def _smooth(image):
    from scipy.ndimage import gaussian_filter
    return np.stack([gaussian_filter(image[..., i], FLAT_SIGMA_PX, mode="nearest") for i in range(3)], -1)


def analyze_read(folder, wells, blank_wells):
    """Correct every well's images against the blanks of the same read.

    folder: the read's plate folder, or {well: folder} when wells were imaged in separate reads.
    Returns {well: {"transmittance": H x W x 3, "camera_abs": [R, G, B], "exposure": [...]}}.
    ValueError if the LED intensity differs between images (not correctable).
    """
    where = folder if isinstance(folder, dict) else {}
    loaded = {w: load_well(where.get(w, folder), w) for w in dict.fromkeys(list(wells) + list(blank_wells))}
    leds = {e["led"] for _, exps in loaded.values() for e in exps}
    if len(leds) != 1:
        raise ValueError(f"LED intensity differs between images in {folder}: {sorted(leds)}")
    flat = _smooth(np.mean([loaded[b][0] for b in blank_wells], axis=0))
    out = {}
    for well, (image, exps) in loaded.items():
        t = image / flat
        median = np.median(t.reshape(-1, 3), axis=0)
        out[well] = {"transmittance": t, "camera_abs": (-np.log10(np.clip(median, 1e-6, None))).tolist(),
                     "exposure": exps}
    return out


def to_rgb8(transmittance):
    return np.clip(transmittance * DISPLAY_WHITE, 0, 255).astype(np.uint8)


def save_png(transmittance, path, size=600):
    from PIL import Image
    Image.fromarray(to_rgb8(transmittance)).resize((size, size), Image.LANCZOS).save(path)
    return path


def figure(rows, path, title):
    """Grid of corrected images: one row per target, panels left to right.

    rows: [{"label": "T1", "panels": [(transmittance, "caption line 1\\nline 2"), ...]}, ...]
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n_cols = max(len(r["panels"]) for r in rows)
    fig, axes = plt.subplots(len(rows), n_cols, figsize=(3.1 * n_cols, 3.9 * len(rows)), dpi=130,
                             squeeze=False)
    for r, row in enumerate(rows):
        for col in range(n_cols):
            ax = axes[r][col]
            ax.set_xticks([])
            ax.set_yticks([])
            if col >= len(row["panels"]):
                ax.axis("off")
                continue
            image, caption = row["panels"][col]
            ax.imshow(to_rgb8(image))
            ax.set_title(caption, fontsize=8.5, color="#191919", loc="left")
            for side in ax.spines.values():
                side.set_color("#9c9c9c")
        axes[r][0].set_ylabel(row["label"], fontsize=12, color="#191919")
    fig.suptitle(title, fontsize=11, color="#191919", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / (3.9 * len(rows))), h_pad=1.5)
    fig.savefig(path)
    plt.close(fig)
    return path
