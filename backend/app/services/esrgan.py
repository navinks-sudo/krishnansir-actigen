"""Real-ESRGAN image super-resolution for document enhancement.

Loads RealESRGAN_x2plus weights once per process and upscales 2× → downsamples back to
original size with a bicubic kernel. Net result: sharper text edges and less halftone /
JPEG noise than classical CLAHE+unsharp, while preserving paper tone and layout.

Falls back gracefully when weights / torch are missing so the rest of the pipeline keeps
working (the legacy QS-guided path remains as a safety net inside ``enhancement.py``).
"""
from __future__ import annotations

import gc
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

# Cap ESRGAN input to a bounded long-side so memory pressure per page is predictable.
# A typical 1654x2339 scan upscaled 2× → ~15 megapixels of tile work — after 6+ pages
# the PyTorch CPU allocator accumulates enough fragments that the OS starts swapping
# and inference grinds to a halt. Pre-downsampling caps per-page allocator size and
# keeps long-running multi-page jobs progressing at a steady pace.
_ESRGAN_INPUT_MAX_PX = int(os.environ.get("ESRGAN_INPUT_MAX_LONG_SIDE_PX", "1200").strip() or 1200)
_ESRGAN_TILE = int(os.environ.get("ESRGAN_TILE", "256").strip() or 256)

_upscaler = None
_upscaler_lock = threading.Lock()
_inference_lock = threading.Lock()  # serialise inference: realesrgan model isn't thread-safe
_init_error: Optional[str] = None
_run_count = 0  # bookkeeping for periodic gc.collect() between page runs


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
                tile=_ESRGAN_TILE,  # smaller tile = lower peak memory per inference
                tile_pad=10,
                pre_pad=0,
                half=False,         # FP32 on CPU
                gpu_id=None,
            )
            logger.info("Real-ESRGAN loaded from %s (scale=2, tile=%d)", weights, _ESRGAN_TILE)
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

    Memory hygiene for long-running multi-page jobs:
      * Pre-downsample to ``ESRGAN_INPUT_MAX_LONG_SIDE_PX`` (default 1200) so each
        page consumes a predictable amount of CPU allocator pages.
      * Run inside ``torch.no_grad()`` to avoid building an autograd graph we never use.
      * Force ``gc.collect()`` after every Nth page so the Python GC reaps the temp
        tensors the model leaves behind — without this the 6th–7th page on CPU
        starts swapping and the run looks stuck.
      * Serialise via a process-wide lock; the realesrgan model is not thread-safe.
    """
    global _run_count
    if img_bgr is None or img_bgr.size == 0:
        return None
    up = _build_upscaler()
    if up is None:
        return None

    # Remember the original geometry so we can restore it after the round-trip.
    h0, w0 = img_bgr.shape[:2]
    work = img_bgr
    long_side = max(h0, w0)
    if long_side > _ESRGAN_INPUT_MAX_PX:
        scale = _ESRGAN_INPUT_MAX_PX / float(long_side)
        new_w = max(1, int(round(w0 * scale)))
        new_h = max(1, int(round(h0 * scale)))
        work = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        logger.debug("ESRGAN pre-resize: %dx%d -> %dx%d", w0, h0, new_w, new_h)

    try:
        import torch  # local import — module-level import already attempted in _build_upscaler.
    except Exception:
        torch = None  # type: ignore

    with _inference_lock:
        try:
            if torch is not None and hasattr(torch, "no_grad"):
                with torch.no_grad():
                    out_bgr, _ = up.enhance(work, outscale=2.0)
            else:
                out_bgr, _ = up.enhance(work, outscale=2.0)
        except Exception as e:
            logger.exception("Real-ESRGAN inference failed: %r", e)
            return None
        finally:
            _run_count += 1
            # GC every page on CPU — keeps peak RSS bounded across long batches.
            if _run_count % 1 == 0:
                gc.collect()
                if torch is not None and getattr(torch, "cuda", None) and torch.cuda.is_available():
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass

    if out_bgr is None:
        return None
    if keep_size:
        out_bgr = cv2.resize(out_bgr, (w0, h0), interpolation=cv2.INTER_AREA)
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
