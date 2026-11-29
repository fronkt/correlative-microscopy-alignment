"""Wrappers for RoMa v2 (DINOv3) and MINIMA (CVPR 2025) matchers via `vismatch`.

All wrappers implement `cma.matchers.Matcher` and return raw pre-RANSAC
`Correspondences(a_xy, b_xy, confidence)` rescaled to the caller's original pixel
coordinates so every matcher shares the exact same MAGSAC++ estimator (`cma.estimators.fit_transform`).

Install on GPU box:
    pip install vismatch
"""
from __future__ import annotations

import numpy as np

from cma.matchers.base import Correspondences, Matcher
from cma.matchers.foundational import MatcherNotInstalled

try:
    import torch
    from PIL import Image
    import vismatch
    _VISMATCH_AVAILABLE = True
except ImportError:
    _VISMATCH_AVAILABLE = False


def _prep_for_vismatch(img: np.ndarray, max_long_side: int) -> tuple["Image.Image", np.ndarray]:
    """Convert float [0, 1] or uint8 numpy array to RGB PIL image capped at max_long_side."""
    arr = np.asarray(img)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] > 3:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0.0, 1.0) * 255.0
        arr = arr.astype(np.uint8)

    h, w = arr.shape[:2]
    long_side = max(h, w)
    if long_side > max_long_side:
        scale = max_long_side / long_side
        new_h = max(1, int(round(h * scale)))
        new_w = max(1, int(round(w * scale)))
        pil = Image.fromarray(arr).resize((new_w, new_h), Image.BILINEAR)
    else:
        pil = Image.fromarray(arr)
        new_h, new_w = h, w
    scale_xy = np.array([new_w / w, new_h / h], dtype=np.float64)
    return pil, scale_xy


def _empty() -> Correspondences:
    return Correspondences(
        a_xy=np.zeros((0, 2), dtype=np.float64),
        b_xy=np.zeros((0, 2), dtype=np.float64),
        confidence=np.zeros((0,), dtype=np.float64),
    )


class _VisMatchBase(Matcher):
    """Shared adapter from a `vismatch.BaseMatcher` to `cma.matchers.Matcher`."""

    def __init__(
        self,
        vismatch_name: str,
        cma_name: str,
        device: str = "cuda",
        max_long_side: int = 832,
        max_num_keypoints: int = 5000,
        **vismatch_kwargs,
    ) -> None:
        if not _VISMATCH_AVAILABLE:
            raise MatcherNotInstalled(
                f"{self.__class__.__name__} needs `vismatch`. Install with `pip install vismatch`."
            )
        self.name = cma_name
        self.vismatch_name = vismatch_name
        self.max_long_side = int(max_long_side)
        dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        self.device = str(dev)
        self._matcher = vismatch.get_matcher(
            vismatch_name,
            device=self.device,
            max_num_keypoints=int(max_num_keypoints),
            **vismatch_kwargs,
        )
        # Skip vismatch's internal OpenCV RANSAC so all matchers use cma's exact MAGSAC++ protocol.
        self._matcher.skip_ransac = True

    def match(self, image_a: np.ndarray, image_b: np.ndarray) -> Correspondences:
        pil_a, scale_a = _prep_for_vismatch(image_a, self.max_long_side)
        pil_b, scale_b = _prep_for_vismatch(image_b, self.max_long_side)
        with torch.inference_mode():
            res = self._matcher(pil_a, pil_b)

        kp_a = res.get("matched_kpts0")
        kp_b = res.get("matched_kpts1")
        if kp_a is None or kp_b is None or len(kp_a) == 0:
            return _empty()

        kp_a = np.asarray(kp_a, dtype=np.float64) / scale_a
        kp_b = np.asarray(kp_b, dtype=np.float64) / scale_b
        conf = res.get("matched_confidences")
        if conf is None:
            conf_arr = np.full(len(kp_a), np.nan, dtype=np.float64)
        else:
            conf_arr = np.asarray(conf, dtype=np.float64).ravel()
            if len(conf_arr) != len(kp_a):
                conf_arr = np.full(len(kp_a), np.nan, dtype=np.float64)
        return Correspondences(a_xy=kp_a, b_xy=kp_b, confidence=conf_arr)


class RoMaV2Matcher(_VisMatchBase):
    """RoMa v2 (Edstedt et al. 2025, DINOv3 dense matcher) via vismatch."""

    name = "romav2"

    def __init__(self, device: str = "cuda", max_long_side: int = 832, max_num_keypoints: int = 5000) -> None:
        super().__init__(
            vismatch_name="romav2",
            cma_name="romav2",
            device=device,
            max_long_side=max_long_side,
            max_num_keypoints=max_num_keypoints,
        )


class MinimaMatcher(_VisMatchBase):
    """MINIMA (Ren et al., CVPR 2025, modality-invariant matcher) via vismatch.

    Supported variants:
      - 'roma'                -> vismatch 'minima-roma' (large fine-tuned dense RoMa)
      - 'loftr'               -> vismatch 'minima-loftr' (semi-dense detector-free transformer)
      - 'superpoint_lightglue'-> vismatch 'minima-superpoint-lightglue' (sparse keypoint + GNN)
    """

    _MAP = {
        "roma": ("minima-roma", "minima_roma", 5000),
        "loftr": ("minima-loftr", "minima_loftr", 2048),
        "superpoint_lightglue": ("minima-superpoint-lightglue", "minima_sp_lg", 2048),
    }

    def __init__(self, variant: str = "loftr", device: str = "cuda", max_long_side: int = 832) -> None:
        if variant not in self._MAP:
            raise ValueError(f"variant must be one of {tuple(self._MAP)}, got {variant!r}")
        vm_name, cma_name, max_kpts = self._MAP[variant]
        self.variant = variant
        super().__init__(
            vismatch_name=vm_name,
            cma_name=cma_name,
            device=device,
            max_long_side=max_long_side,
            max_num_keypoints=max_kpts,
        )
