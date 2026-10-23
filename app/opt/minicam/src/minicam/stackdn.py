"""Débruitage NPU de l'empilement affiché du Live Stack (capteurs Bayer).

Modèle appris dans npu/allsky/stackdn.py du dépôt A7S (Noise2Noise sur des
séances au télescope, IMX327 et IMX477, un modèle pour tous les capteurs et
pour 1 à 16 poses et plus) : empilement en 4 plans R, G1, G2, B, fond local
retiré, en σ du bruit de l'empilement par plan, compressé c(x) = 4·asinh(x/4)
-> correction de c (NPU, int16 en virgule fixe : l'uint8 biaise le fond, voir
NOTES.md du 23/10). Sur le CPU : c⁻¹, puis flux et couleur des sources
remis à ceux des données (restore_flux). L'empilement lui-même n'est pas
touché : seul l'affichage reçoit la correction (le FITS reste brut).

Le navigateur envoie la mosaïque empilée (dso_stacker.js, snapshot({ mosaic:
true })) et reçoit la correction à lui ajouter ; il la passe en RVB par la
même interpolation MHC que le rendu (mosaicCorrection).

    dn = StackDenoiser("/opt/minicam/npu/stackdn.nb")
    delta = dn.mosaic_correction(mosaique_float32, "RGGB")
"""
from __future__ import annotations

import logging
import math
import threading
import time

import cv2
import numpy as np

log = logging.getLogger("minicam.stackdn")

S = 4.0                       # compression asinh (σ)
CLIP = (-8.0, 23.875)         # plage de l'entrée uint8 d'origine, (u − 64) × 0,125
STEP = 0.125
KEEP_FLUX = 1.0               # flou de restore_flux (plans)
# indices de p = [p00, p01, p10, p11] (position dans la cellule 2×2) pour R, G1, G2, B
ORDER = {"RGGB": [0, 1, 2, 3], "BGGR": [3, 1, 2, 0], "GRBG": [1, 0, 3, 2], "GBRG": [2, 0, 3, 1]}
_POS = [(0, 0), (0, 1), (1, 0), (1, 1)]


def to_planes(mos: np.ndarray, bayer: str) -> np.ndarray:
    """Mosaïque (H, W) -> plans (4, H/2, W/2) R, G1, G2, B."""
    p = [mos[y::2, x::2] for y, x in _POS]
    return np.stack([p[k] for k in ORDER[bayer]]).astype(np.float32)


def to_mosaic(planes: np.ndarray, bayer: str) -> np.ndarray:
    _, h, w = planes.shape
    mos = np.empty((2 * h, 2 * w), np.float32)
    for k, o in enumerate(ORDER[bayer]):
        y, x = _POS[o]
        mos[y::2, x::2] = planes[k]
    return mos


def comp(x):
    return S * np.arcsinh(x / S)


def decomp(c):
    return S * np.sinh(c / S)


def background(p: np.ndarray, cell: int = 64) -> np.ndarray:
    """Fond lisse par plan : médiane par blocs, interpolée (comme la médiane
    d'un recadrage de 128 à l'apprentissage)."""
    out = np.empty_like(p)
    for k, q in enumerate(p):
        h, w = q.shape
        gh, gw = max(h // cell, 1), max(w // cell, 1)
        blk = q[:gh * cell, :gw * cell].reshape(gh, cell, gw, cell).transpose(0, 2, 1, 3).reshape(gh, gw, -1)
        med = np.median(blk, 2).astype(np.float32)
        med = cv2.medianBlur(med, 3) if min(gh, gw) >= 3 else med
        out[k] = cv2.resize(med, (w, h), interpolation=cv2.INTER_LINEAR)
    return out


def noise_sigma(p: np.ndarray) -> np.ndarray:
    """Bruit par plan d'une image (4, h, w) : MAD de l'écart de chaque pixel à
    la moyenne de ses 4 voisins (÷ √1,25), insensible aux étoiles et au fond.
    Sur une pose seule = bruit temporel à 2–10 % près (le bruit fixe du
    capteur est faible devant). Sur un empilement, le bruit fixe ne se
    moyenne pas (suivi sans dérive) : ×1,3–1,5 à 20 poses, alors que le
    modèle attend le bruit temporel (σ d'une pose / √N, comme à
    l'apprentissage) ; le navigateur envoie donc σ d'une pose et N."""
    out = np.empty(len(p), np.float32)
    for k, q in enumerate(p):
        lap = (q[1:-1, 1:-1] - (q[:-2, 1:-1] + q[2:, 1:-1] + q[1:-1, :-2] + q[1:-1, 2:]) / 4).ravel()
        out[k] = 1.4826 * np.median(np.abs(lap - np.median(lap))) / math.sqrt(1.25)
    return out


def restore_flux(stack: np.ndarray, out: np.ndarray, bg: np.ndarray, s: np.ndarray, r: float) -> np.ndarray:
    """Remet, autour des sources seulement, la composante basse fréquence
    (flou gaussien de r plans) de l'empilement d'origine : flux et couleur
    des étoiles = ceux des données, le fond garde tout le débruitage. Même
    masque pour les 4 plans (luminance)."""
    blur = lambda q: cv2.GaussianBlur(q, (0, 0), r)
    snr = blur(((stack - bg) / s).mean(0)) * (2 * math.sqrt(math.pi) * r)
    m = np.clip((snr - 2.0) / 2.0, 0, 1)
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    return out + m * np.stack([blur(a - b) for a, b in zip(stack, out)])


def in_domain(stack: np.ndarray, out: np.ndarray, bg: np.ndarray, s: np.ndarray, r: float = 1.5) -> np.ndarray:
    """Correction gardée seulement là où l'entrée ressemble à l'apprentissage.
    En astro, sous le fond il n'y a que du bruit (luminance lissée ≥ −3 σ) ;
    loin dessous (fond local mal estimé : zone sombre contre une zone très
    claire, scène terrestre, bande sombre d'une nébuleuse sur un empilement
    profond), l'entrée est écrêtée à −8 et la correction, appliquée à la
    vraie valeur où sinh est bien plus raide, monte à des centaines de σ et
    diffère d'un plan à l'autre (trame colorée au pixel). Transition de
    −4 à −6 σ."""
    lum = cv2.GaussianBlur(((stack - bg) / s).mean(0), (0, 0), r)
    w = np.clip((lum + 6.0) / 2.0, 0, 1)
    w = cv2.erode(w, np.ones((5, 5), np.uint8))       # marge : le réseau voit loin
    return stack + w * (out - stack)


def run_tiled(model, x: np.ndarray, margin: int = 64) -> np.ndarray:
    """Modèle à entrée fixe (1, C, th, tw) sur des plans (C, H, W) quelconques,
    tuiles recouvrantes de `margin`, bords par reflet."""
    _, H, W = x.shape
    th, tw = (int(v) for v in model.in_shape[-2:])
    if H <= th and W <= tw:
        y = model.run(np.pad(x, [(0, 0), (0, th - H), (0, tw - W)], mode="reflect")[None])
        return np.asarray(y, np.float32).reshape(-1, th, tw)[:, :H, :W]
    sy, sx = th - 2 * margin, tw - 2 * margin
    xp = np.pad(x, [(0, 0), (margin, margin + th), (margin, margin + tw)], mode="reflect")
    out = np.empty((x.shape[0], H, W), np.float32)
    for yc in range(0, H, sy):
        for xc in range(0, W, sx):
            y = np.asarray(model.run(np.ascontiguousarray(xp[None, :, yc:yc + th, xc:xc + tw])),
                           np.float32).reshape(-1, th, tw)
            h, w = min(sy, H - yc), min(sx, W - xc)
            out[:, yc:yc + h, xc:xc + w] = y[:, margin:margin + h, margin:margin + w]
    return out


class StackDenoiser:
    """model : chemin d'un NBG (NPU) ou objet déjà chargé ayant in_shape,
    in_dtype, in_params et run() comme minicam.allsky.npu.NbgModel."""

    def __init__(self, model) -> None:
        if isinstance(model, str):
            from minicam.allsky.npu import NbgModel
            model = NbgModel(model)
        self.model = model
        self.lock = threading.Lock()
        p = model.in_params
        # entrée int16 en virgule fixe : valeur × 2^fl ; uint8 : (u − 64) × 0,125
        self.fl = p.quant.fixed_point_pos if model.in_dtype == np.int16 else None

    def _encode(self, c: np.ndarray) -> np.ndarray:
        c = np.clip(c, *CLIP)                 # écrêté comme à l'apprentissage (non arrondi)
        if self.fl is not None:
            return np.round(c * 2 ** self.fl).astype(np.int16)
        return (np.round(c / STEP) + 64).astype(np.uint8)

    def denoise(self, planes: np.ndarray, sigma: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
        """Plans (4, h, w) R G1 G2 B, unités quelconques au-dessus du noir ->
        plans débruités, informations (σ, temps)."""
        t0 = time.perf_counter()
        bg = background(planes)
        s = noise_sigma(planes) if sigma is None else np.asarray(sigma, np.float32)
        s = np.maximum(s, 1e-12)[:, None, None]
        c = comp((planes - bg) / s)
        t1 = time.perf_counter()
        with self.lock:
            y = run_tiled(self.model, self._encode(c))
        t2 = time.perf_counter()
        out = restore_flux(planes, in_domain(planes, decomp(c + y) * s + bg, bg, s), bg, s, KEEP_FLUX)
        t3 = time.perf_counter()
        return out, {"sigma": s.ravel().tolist(), "ms": {"cpu_avant": round(1000 * (t1 - t0)),
                                                         "npu": round(1000 * (t2 - t1)),
                                                         "cpu_apres": round(1000 * (t3 - t2))}}

    def mosaic_correction(self, mos: np.ndarray, bayer: str, sigma=None) -> tuple[np.ndarray, dict]:
        """Mosaïque empilée (H, W) float32 -> correction (H, W) à lui ajouter."""
        H, W = mos.shape
        m = mos[:H // 2 * 2, :W // 2 * 2]
        p = to_planes(m, bayer)
        out, info = self.denoise(p, sigma)
        delta = np.zeros_like(mos, dtype=np.float32)
        delta[:m.shape[0], :m.shape[1]] = to_mosaic(out - p, bayer)
        return delta, info
