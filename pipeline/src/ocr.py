"""EasyOCR wrapper.

EasyOCR's paragraph=True drops per-box confidences, so we call readtext with
paragraph=False (text + confidence per box) and then apply EasyOCR's own
get_paragraph() with the same thresholds paragraph=True uses. The resulting text
and reading order are identical to paragraph=True, and we also keep the mean
confidence.
"""
from __future__ import annotations

import time

import numpy as np


class OCREngine:
    def __init__(self, gpu_setting="auto", x_ths=1.0, y_ths=0.5):
        self.gpu_setting = gpu_setting
        self.x_ths = x_ths
        self.y_ths = y_ths
        self._readers = {}
        self._device = None
        self.calls = 0
        self.seconds = 0.0
        self.cpu_fallbacks = 0  # images re-run on CPU after a GPU out-of-memory error

    @property
    def device(self) -> str:
        if self._device is None:
            import torch

            use = torch.cuda.is_available() if self.gpu_setting == "auto" else bool(self.gpu_setting)
            self._device = "cuda" if use else "cpu"
        return self._device

    def _reader(self, langs, device=None):
        device = device or self.device
        key = (tuple(langs), device)
        if key not in self._readers:
            import easyocr

            self._readers[key] = easyocr.Reader(list(langs), gpu=device == "cuda", verbose=False)
        return self._readers[key]

    def read(self, rgb_image, langs) -> dict:
        from easyocr.utils import get_paragraph

        arr = np.asarray(rgb_image)
        t0 = time.perf_counter()
        try:
            raw = self._reader(langs).readtext(arr, paragraph=False, detail=1)
        except RuntimeError as e:  # torch.cuda.OutOfMemoryError is a RuntimeError
            if self.device != "cuda" or "out of memory" not in str(e).lower():
                raise
            import torch

            torch.cuda.empty_cache()
            self.cpu_fallbacks += 1
            raw = self._reader(langs, "cpu").readtext(arr, paragraph=False, detail=1)
        self.seconds += time.perf_counter() - t0
        self.calls += 1
        confs = [float(r[2]) for r in raw]
        paras = get_paragraph(raw, x_ths=self.x_ths, y_ths=self.y_ths, mode="ltr") if raw else []
        text = "\n".join(p[1].strip() for p in paras if str(p[1]).strip())
        return {
            "text": text,
            "conf": round(float(np.mean(confs)), 4) if confs else None,
            "n_boxes": len(raw),
        }
