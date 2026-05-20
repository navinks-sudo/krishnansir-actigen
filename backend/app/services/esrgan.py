"""Real-ESRGAN image super-resolution for document enhancement.

Loads RealESRGAN_x2plus weights once per process and upscales 2× → downsamples back to
original size with a bicubic kernel. Net result: sharper text edges and less halftone /
JPEG noise than classical CLAHE+unsharp, while preserving paper tone and layout.

Falls back gracefully when weights / torch are missing so the rest of the pipeline keeps
working (the legacy QS-guided path remains as a safety net inside ``enhancement.py``).
"""
from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_WEIGHTS_DIR = Path(__file__).resolve().parents[1] / "weights"
_DEFAULT_WEIGHTS = _WEIGHTS_DIR / "RealESRGAN_x2plus.pth"

_upscaler = None
_upscaler_lock = threading.Lock()
_init_error: Optional[str] = None


def is_available() -> bool:
    """True when ESRGAN is loaded (or loadable) and ready to run inference."""
    if _upscaler is not None:
        return True
    return _DEFAULT_WEIGHTS.is_file()


def _resolve_weights() -> Optional[Path]:
    env = (os.environ.get("ESRGAN_WEIGHTS") or "").strip()
    if env:
        p = Path(env)
        if p.is_file():
            return p
    if _DEFAULT_WEIGHTS.is_file():
        return _DEFAULT_WEIGHTS
    return None


def _build_upscaler():
    """Lazy-build the RealESRGANer. CPU only; tiled to keep memory bounded."""
    global _upscaler, _init_error
    if _upscaler is not None:
        return _upscaler
    with _upscaler_lock:
        if _upscaler is not None:
            return _upscaler
        weights = _resolve_weights()
        if weights is None:
            _init_error = (
                f"Real-ESRGAN weights not found at {_DEFAULT_WEIGHTS}. "
                "Set ESRGAN_WEIGHTS or place RealESRGAN_x2plus.pth there."
            )
            logger.warning(_init_error)
            return None
        try:
            import torch  # noqa: F401  — surfaces a useful error if torch missing.
            from basicsr.archs.rrdbnet_arch import RRDBNet
            from realesrgan import RealESRGANer
        except Exception as e:  # pragma: no cover
            _init_error = f"Real-ESRGAN deps unavailable: {e!r}"
            logger.warning(_init_error)
            return None

        try:
            model = RRDBNet(
                num_in_ch=3, num_out_ch=3, num_feat=64,
                num_block=23, num_grow_ch=32, scale=2,
            )
            _upscaler = RealESRGANer(
                scale=2,
                model_path=str(weights),
                model=model,
                tile=256,         # tile so CPU runs in bounded memory
                tile_pad=10,
                pre_pad=0,
                half=False,       # FP32 on CPU
                gpu_id=None,
            )
            logger.info("Real-ESRGAN loaded from %s (scale=2, tile=256)", weights)
        except Exception as e:  # pragma: no cover
            _init_error = f"Real-ESRGAN load failed: {e!r}"
            logger.warning(_init_error)
            _upscaler = None
    return _upscaler


def upscale_bgr(img_bgr: np.ndarray, *, keep_size: bool = True) -> Optional[np.ndarray]:
    """Run Real-ESRGAN x2 on a BGR image. Returns the enhanced BGR image.

    ``keep_size=True`` (default) downsamples back to the original resolution after the
    2× super-resolution pass — visually sharper text without changing the output
    geometry the rest of the pipeline expects.

    Returns ``None`` when Real-ESRGAN is not available so callers can fall back.
    """
    if img_bgr is None or img_bgr.size == 0:
        return None
    up = _build_upscaler()
    if up is None:
        return None
    try:
        out_bgr, _ = up.enhance(img_bgr, outscale=2.0)
    except Exception as e:
        logger.exception("Real-ESRGAN inference failed: %r", e)
        return None
    if out_bgr is None:
        return None
    if keep_size:
        h, w = img_bgr.shape[:2]
        out_bgr = cv2.resize(out_bgr, (w, h), interpolation=cv2.INTER_AREA)
    return out_bgr


def info() -> dict:
    """Health probe for the ops endpoint / Workbench."""
    weights = _resolve_weights()
    return {
        "engine": "real-esrgan-x2plus",
        "available": is_available(),
        "weights_path": str(weights) if weights else None,
        "loaded": _upscaler is not None,
        "init_error": _init_error,
    }
