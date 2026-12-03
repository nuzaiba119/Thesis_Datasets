"""Image loading/cleaning, perceptual hashing and the 240x240 transform."""
from __future__ import annotations

import os
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image, ImageFilter, ImageOps

TRANSFORM_VERSION = 1  # bump if the transform code changes, forces regeneration


def to_rgb(im: Image.Image) -> Image.Image:
    """RGBA/LA/PA/transparent palette -> composite on white; everything else -> RGB."""
    has_alpha = im.mode in ("RGBA", "LA", "PA", "RGBa", "La") or (
        im.mode in ("P", "L", "RGB") and "transparency" in im.info
    )
    if has_alpha:
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")
    if im.mode in ("I;16", "I;16B", "I;16L", "I;16N", "I", "F"):
        a = np.asarray(im, dtype=np.float64)
        mx = a.max() if a.size else 0
        if mx > 255:
            a = a * (255.0 / (65535.0 if mx <= 65535 else mx))
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "L").convert("RGB")
    if im.mode == "1":
        im = im.convert("L")
    return im.convert("RGB")  # P, CMYK, L, YCbCr, LAB, HSV, RGB


def load_clean(path: Path) -> tuple[Image.Image, dict]:
    """Open, take first frame of animations, fix EXIF orientation, convert to RGB."""
    with Image.open(path) as im:
        info = {
            "src_format": im.format,
            "src_mode": im.mode,
            "n_frames": int(getattr(im, "n_frames", 1) or 1),
        }
        try:
            info["exif_orientation"] = int(im.getexif().get(0x0112, 1) or 1)
        except Exception:  # noqa: BLE001
            info["exif_orientation"] = 1
        if info["n_frames"] > 1:
            im.seek(0)
        im.load()
        im = ImageOps.exif_transpose(im)
        rgb = to_rgb(im)
    rgb.load()
    return rgb, info


def phash_hex(rgb: Image.Image) -> str:
    return str(imagehash.phash(rgb))


def border_color(rgb: Image.Image, px: int, fallback: tuple) -> tuple[int, int, int]:
    a = np.asarray(rgb)
    h, w = a.shape[:2]
    if h <= 2 * px or w <= 2 * px:
        return tuple(fallback)
    b = np.concatenate([
        a[:px].reshape(-1, 3), a[-px:].reshape(-1, 3),
        a[px:-px, :px].reshape(-1, 3), a[px:-px, -px:].reshape(-1, 3),
    ])
    med = np.median(b, axis=0)
    if not np.all(np.isfinite(med)):
        return tuple(fallback)
    return tuple(int(round(v)) for v in med)


def _sharpen(im: Image.Image, sh: dict | None) -> Image.Image:
    if not sh:
        return im
    return im.filter(ImageFilter.UnsharpMask(radius=sh["radius"], percent=sh["percent"], threshold=sh["threshold"]))


def transform(rgb: Image.Image, size: int, mode: str, pad_rgb: tuple, sharpen: dict | None):
    """Returns (size x size RGB image, meta). meta has scale, pad_left, pad_top, upscaled.

    pad     : scale = size/max(w,h), LANCZOS, centred on a solid pad colour.
    crop    : scale = size/min(w,h), LANCZOS, centre crop (pad_left/top are negative crop offsets).
    stretch : resize to size x size ignoring aspect (reverse with Original_Width/Height).
    """
    w, h = rgb.size
    if mode == "pad":
        s = size / max(w, h)
        nw, nh = (size, max(1, round(h * s))) if w >= h else (max(1, round(w * s)), size)
        res = _sharpen(rgb.resize((nw, nh), Image.LANCZOS), sharpen)
        out = Image.new("RGB", (size, size), tuple(pad_rgb))
        left, top = (size - nw) // 2, (size - nh) // 2
        out.paste(res, (left, top))
        return out, {"scale": round(s, 6), "pad_left": left, "pad_top": top, "upscaled": s > 1}
    if mode == "crop":
        s = size / min(w, h)
        nw, nh = max(size, round(w * s)), max(size, round(h * s))
        res = rgb.resize((nw, nh), Image.LANCZOS)
        left, top = (nw - size) // 2, (nh - size) // 2
        out = _sharpen(res.crop((left, top, left + size, top + size)), sharpen)
        return out, {"scale": round(s, 6), "pad_left": -left, "pad_top": -top, "upscaled": s > 1}
    if mode == "stretch":
        out = _sharpen(rgb.resize((size, size), Image.LANCZOS), sharpen)
        return out, {"scale": None, "pad_left": 0, "pad_top": 0, "upscaled": w < size or h < size}
    raise ValueError(mode)


def save_image(img: Image.Image, path: Path, fmt: str, jpeg_quality: int) -> None:
    """Atomic save (temp file + replace) so an interrupted run never leaves a half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if fmt == "png":
        img.save(tmp, format="PNG", optimize=True)
    else:
        img.save(tmp, format="JPEG", quality=jpeg_quality, subsampling=0, optimize=True)
    os.replace(tmp, path)
