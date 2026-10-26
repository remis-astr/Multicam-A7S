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

Netteté apprise (npu/allsky/luckysharp.py, modèle luckysharp.nb, même format
d'entrée et de sortie) : appliquée à l'image débruitée, comme à
l'apprentissage ; correction séparée, dosée dans la page.

    dn = LuckyDenoiser("/opt/minicam/npu/luckydn.nb", "/opt/minicam/npu/luckysharp.nb")
    delta, layers, info = dn.process(rgb_float32, ("sharp",))   # layers["sharp"]

Deux modèles de netteté peuvent coexister, chacun dosé dans la page :
"sharp" (luckysharp.nb, fidèle : perte L1) et "gen" (luckysharp_gen.nb,
génératif : détails inventés dans le style des références).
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

    def __init__(self, model, sharp_model=None, gen_model=None) -> None:
        from minicam.allsky.npu import NbgModel
        load = lambda m: NbgModel(m) if isinstance(m, str) else m   # noqa: E731
        self.model = load(model)
        self.layers = {k: load(m) for k, m in (("sharp", sharp_model), ("gen", gen_model)) if m is not None}
        self.lock = threading.Lock()

    @staticmethod
    def _run(model, rgb: np.ndarray) -> tuple[np.ndarray, int]:
        """Un modèle (entrée/sortie normalisées) sur une image -> correction, ms NPU."""
        bg, s = norm_params(rgb)
        x = np.clip(SCALE * (rgb - bg) / s, *CLIP).transpose(2, 0, 1)
        fl = model.in_params.quant.fixed_point_pos if model.in_dtype == np.int16 else None
        q = np.round(x * 2 ** fl).astype(np.int16) if fl is not None else x.astype(np.float32)
        t = time.perf_counter()
        y = run_tiled(model, np.ascontiguousarray(q), MARGIN)
        ms = round(1000 * (time.perf_counter() - t))
        # y : correction en unités normalisées (sortie déquantifiée par le runtime)
        return (y.transpose(1, 2, 0) * (s / SCALE)).astype(np.float32), ms

    def process(self, rgb: np.ndarray, layers=()) -> tuple[np.ndarray, dict, dict]:
        """Empilement (H, W, 3) float32, toute échelle -> correction du débruitage,
        corrections des couches de netteté demandées et disponibles (de l'image
        débruitée), informations."""
        t0 = time.perf_counter()
        out = {}
        with self.lock:
            delta, ms = self._run(self.model, rgb)
            info = {"ms": {"npu": ms}}
            for k in layers:
                if k in self.layers:
                    out[k], info["ms"][f"npu_{k}"] = self._run(self.layers[k], rgb + delta)
        info["ms"]["total"] = round(1000 * (time.perf_counter() - t0))
        return delta, out, info

    def rgb_correction(self, rgb: np.ndarray) -> tuple[np.ndarray, dict]:
        delta, _, info = self.process(rgb)
        return delta, info
