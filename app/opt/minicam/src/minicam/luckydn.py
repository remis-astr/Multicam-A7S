"""Débruitage NPU de l'empilement du Lucky Stack (planètes, Lune, Soleil).

Modèle appris dans npu/allsky/luckydn.py du dépôt A7S (Noise2Noise : deux
demi-empilements des mêmes images gardées, vidéos planétaires et lunaires en
RVB du Pi, Bayer brut et mono) : U-Net aveugle (le bruit est lu dans
l'image), RVB -> correction RVB. Entrée : fond retiré (5e centile par
canal), ramenée à 0–16 (99,9e centile de la luminance), int16 en virgule
fixe ; tuiles recouvrantes sur une image de taille quelconque.

Placé avant l'accentuation (ondelettes) dans la page : moins de grain, on
peut accentuer plus fort. L'empilement lui-même n'est pas touché (le FITS
reste brut).

    dn = LuckyDenoiser("/opt/minicam/npu/luckydn.nb")
    delta, info = dn.rgb_correction(rgb_float32)       # (H, W, 3)
"""
from __future__ import annotations

import threading
import time

import numpy as np

from minicam.stackdn import run_tiled

SCALE = 16.0
CLIP = (-4.0, 28.0)
MARGIN = 48


def norm_params(a: np.ndarray) -> tuple[np.ndarray, float]:
    """Comme à l'apprentissage : fond = 5e centile par canal, échelle = 99,9e
    centile de la luminance au-dessus du fond (sur un échantillon)."""
    sample = a.reshape(-1, 3)[::7]
    bg = np.percentile(sample, 5, 0).astype(np.float32)
    s = float(np.percentile((sample - bg).mean(-1), 99.9))
    return bg, max(s, 1e-6)


class LuckyDenoiser:
    """model : chemin d'un NBG (NPU) ou objet ayant in_shape, in_dtype,
    in_params et run() comme minicam.allsky.npu.NbgModel."""

    def __init__(self, model) -> None:
        if isinstance(model, str):
            from minicam.allsky.npu import NbgModel
            model = NbgModel(model)
        self.model = model
        self.lock = threading.Lock()
        self.fl = model.in_params.quant.fixed_point_pos if model.in_dtype == np.int16 else None

    def rgb_correction(self, rgb: np.ndarray) -> tuple[np.ndarray, dict]:
        """Empilement (H, W, 3) float32, toute échelle -> correction à lui ajouter."""
        t0 = time.perf_counter()
        bg, s = norm_params(rgb)
        x = np.clip(SCALE * (rgb - bg) / s, *CLIP).transpose(2, 0, 1)
        q = np.round(x * 2 ** self.fl).astype(np.int16) if self.fl is not None else x.astype(np.float32)
        t1 = time.perf_counter()
        with self.lock:
            y = run_tiled(self.model, np.ascontiguousarray(q), MARGIN)
        t2 = time.perf_counter()
        # y : correction en unités normalisées (sortie déquantifiée par le runtime)
        delta = (y.transpose(1, 2, 0) * (s / SCALE)).astype(np.float32)
        return delta, {"echelle": s, "fond": bg.tolist(),
                       "ms": {"cpu": round(1000 * (t1 - t0 + time.perf_counter() - t2)), "npu": round(1000 * (t2 - t1))}}
