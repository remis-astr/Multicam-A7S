"""Retrait des étoiles de l'empilement affiché du Live Stack, sur le NPU.

Modèle appris dans npu/allsky/starnet.py du dépôt A7S : U-Net sur des paires
synthétiques (nos empilements profonds sans étoiles + étoiles d'une banque de
PSF optiques : aigrettes, coma, chromatisme, halos, saturation ; galaxies
synthétiques à garder). Même domaine que le débruiteur (minicam/stackdn.py) :
4 plans R G1 G2 B, fond local retiré, en σ du bruit de l'empilement,
compressés c(x) = 4·asinh(x/4), écrêtés ; le NPU calcule la correction y
(int16 virgule fixe), sortie = c écrêté + y, ramenée en linéaire sur le CPU.

    sl = StarRemover("/opt/minicam/npu/starnet.nb")
    sans_etoiles = sl.remove(plans, sigma)
"""
from __future__ import annotations

import threading
import time

import numpy as np

from minicam.stackdn import CLIP, background, comp, decomp, noise_sigma, run_tiled


class StarRemover:
    """model : chemin d'un NBG (NPU) ou objet ayant in_shape, in_dtype,
    in_params et run() comme minicam.allsky.npu.NbgModel."""

    def __init__(self, model) -> None:
        if isinstance(model, str):
            from minicam.allsky.npu import NbgModel
            model = NbgModel(model)
        self.model = model
        self.lock = threading.Lock()
        p = model.in_params
        self.fl = p.quant.fixed_point_pos if model.in_dtype == np.int16 else None

    def _encode(self, x: np.ndarray) -> np.ndarray:
        if self.fl is not None:
            return np.round(x * 2 ** self.fl).astype(np.int16)
        return (np.round(x / 0.125) + 64).astype(np.uint8)

    def remove(self, planes: np.ndarray, sigma: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
        """Plans (4, h, w) au-dessus du noir -> plans sans étoiles, informations."""
        t0 = time.perf_counter()
        s = noise_sigma(planes) if sigma is None else np.asarray(sigma, np.float32)
        s = np.maximum(s, 1e-12)[:, None, None]
        bg = background(planes)
        x = np.clip(comp((planes - bg) / s), *CLIP).astype(np.float32)
        t1 = time.perf_counter()
        with self.lock:
            y = run_tiled(self.model, self._encode(x))
        t2 = time.perf_counter()
        out = decomp(x + y) * s + bg
        t3 = time.perf_counter()
        return out, {"ms": {"cpu_avant": round(1000 * (t1 - t0)), "npu": round(1000 * (t2 - t1)),
                            "cpu_apres": round(1000 * (t3 - t2))}}
