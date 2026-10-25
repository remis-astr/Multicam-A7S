"""Nettoyage des résidus d'étoiles de l'image sans étoiles (minicam/starless.py).

Le réseau laisse parfois, à la place des étoiles, un petit creux bordé d'un
liseré coloré, ou une partie du halo des étoiles brillantes ; l'empilement
garde aussi quelques pixels chauds isolés. On sait où étaient les étoiles :
la couche d'étoiles (empilement − image sans étoiles).

1. Étoiles : maxima de la couche d'étoiles lissée, S/B > 10, qui font au moins
   la moitié du signal local au-dessus du ciel (pas un cœur de galaxie) ; disque de rayon
   2 + 3·log2(S/B / 10 + 1) px (plans), petit (≤ 7 px) ou grand (halo).
2. Fond de remplacement : moyenne des alentours sans les disques
   (convolution normalisée, σ 3 px pour les petits, 8 px pour les grands) :
   la nébuleuse plus large que l'étoile est gardée.
3. Seulement là où il y a un vrai résidu : écart à ce fond lissé (σ 1,5 px,
   seuil 1 σ pour les petits ; σ 4 px, seuil 0,4 σ pour les halos des grands).
4. Remplacement progressif (bords adoucis), bruit de l'empilement ajouté.
5. Avant tout : pixels chauds ou froids isolés (> 6 σ de la médiane 3×3)
   remplacés par la médiane 3×3.

Pur numpy + OpenCV (carte et PC).
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np


def _blur(a: np.ndarray, s: float) -> np.ndarray:
    """Flou gaussien σ s ; au-delà de 6 px, calculé au quart de la résolution."""
    if s < 6:
        return cv2.GaussianBlur(a, (0, 0), s)
    H, W = a.shape
    small = cv2.resize(a, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), s / 4), (W, H), interpolation=cv2.INTER_LINEAR)


def _fill(p: np.ndarray, keep: np.ndarray, s: float) -> np.ndarray:
    """Moyenne gaussienne (σ s) de p sur les pixels keep seulement ; là où les
    alentours sont presque tous couverts (champ dense), échelles 2 s puis 4 s."""
    out = None
    for k in (1, 2, 4):
        w, f = _blur(keep, s * k), _blur(p * keep, s * k)
        f = f / np.maximum(w, 1e-6)
        if out is None:
            out, ok = f, w
        else:
            a = np.clip(ok / 0.15, 0, 1)                     # poids des alentours < 15 % : échelle plus large
            out = out * a + f * (1 - a)
            ok = np.maximum(ok, w)
    return out


def _hot_pixels(p: np.ndarray, sig: np.ndarray) -> tuple[np.ndarray, int]:
    """Pixels chauds / froids isolés (> 6 σ de la médiane 3×3) -> médiane 3×3."""
    out, n = p.copy(), 0
    for c in range(out.shape[0]):
        med = cv2.medianBlur(out[c], 3)
        bad = np.abs(out[c] - med) > 6 * sig[c]
        bad &= cv2.boxFilter(bad.astype(np.float32), -1, (3, 3), normalize=False) <= 1.5     # isolés
        out[c][bad] = med[bad]
        n += int(bad.sum())
    return out, n


def clean_residues(starless: np.ndarray, stars: np.ndarray, sigma: np.ndarray,
                   k_star: float = 10.0, seed: int = 0) -> tuple[np.ndarray, dict]:
    """starless, stars : plans (4, H, W) ; sigma : bruit par plan -> (plans nettoyés, info)."""
    t0 = time.perf_counter()
    sig = np.asarray(sigma, np.float32)
    sl, nhot = _hot_pixels(starless.astype(np.float32), sig)    # avant : pas étalés par les remplissages
    L = (stars / sig[:, None, None]).mean(0).astype(np.float32)
    s = cv2.GaussianBlur(L, (0, 0), 1.0)
    # l'étoile doit dominer le signal local (au-dessus du fond à grande échelle) :
    # sur un cœur de galaxie très clair, le petit écart laissé par le réseau
    # dépasse vite 10 σ du fond sans être une étoile (M81 : cœur creusé puis
    # passé dans la couche d'étoiles, étiré en paliers)
    tot = ((starless + stars) / sig[:, None, None]).mean(0).astype(np.float32)
    sky = cv2.erode(_blur(np.minimum(tot, np.percentile(tot, 60)), 30.0), np.ones((5, 5), np.uint8))
    sig_tot = cv2.GaussianBlur(tot - sky, (0, 0), 1.0)
    dom = s > 0.5 * np.maximum(sig_tot, 1e-6)
    ys, xs = np.nonzero((s > k_star) & dom & (s >= cv2.dilate(s, np.ones((5, 5), np.uint8))))
    small = np.zeros(L.shape, np.uint8)
    big = np.zeros(L.shape, np.uint8)
    for x, y in zip(xs, ys):
        r = 2.0 + 3.0 * math.log2(s[y, x] / k_star + 1)
        cv2.circle(big if r > 7 else small, (int(x), int(y)), int(round(r)), 1, -1)
    disks = small | big
    keep = (1 - cv2.dilate(disks, np.ones((3, 3), np.uint8))).astype(np.float32)
    # pixels aberrants (grappes de pixels chauds) hors des moyennes : sinon étalés en taches
    odd = np.zeros(L.shape, bool)
    for c in range(sl.shape[0]):
        odd |= np.abs(sl[c] - cv2.medianBlur(sl[c], 5)) > 4 * sig[c]
    keep *= 1 - cv2.dilate(odd.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    f_small = np.stack([_fill(q, keep, 3.0) for q in sl])
    f_big = np.stack([_fill(q, keep, 8.0) for q in sl])
    bigf = cv2.GaussianBlur(big.astype(np.float32), (0, 0), 2.0)
    fill = f_small * (1 - bigf) + f_big * bigf
    # vrai résidu seulement (creux ou bosse par rapport au fond de remplacement)
    r1 = cv2.GaussianBlur(((sl - f_small) / sig[:, None, None]).mean(0), (0, 0), 1.5)
    r2 = cv2.GaussianBlur(((sl - f_big) / sig[:, None, None]).mean(0), (0, 0), 4.0)
    g1 = cv2.dilate((np.abs(r1) > 1.0).astype(np.uint8), np.ones((5, 5), np.uint8)) & small
    g2 = cv2.dilate((np.abs(r2) > 0.4).astype(np.uint8), np.ones((9, 9), np.uint8)) & big
    m = cv2.GaussianBlur((g1 | g2).astype(np.float32), (0, 0), 1.0)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(sl.shape).astype(np.float32) * (0.9 * sig[:, None, None])
    out = sl * (1 - m) + (fill + noise) * m
    return out, {"stars": int(len(xs)), "pixels": round(100 * float((m > 0.5).mean()), 1), "hot": nhot,
                 "ms": round(1000 * (time.perf_counter() - t0))}
