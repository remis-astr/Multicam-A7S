"""Débruitage temporel d'une séquence RAW (FITS) avant le montage vidéo, sur
le NPU.

Modèle appris dans npu/allsky/tdenoise.py du dépôt A7S (auto-supervisé,
Neighbor2Neighbor, sur de vraies nuits) : 5 poses consécutives en 4 plans
Bayer, noir retiré, en σ du bruit de la séquence, écrêtées à [−8, 24] σ
(entrée uint8 (u − 64) × 0,125) -> correction de la pose centrale (4 plans),
ajoutée sur le CPU à la pose non écrêtée. Bruit du fond divisé par ~5
(0,2 σ contre 0,45 pour une moyenne de 5 poses, 1 en brut).

Traînées (streaks.json de la séquence) : dans les poses voisines, leur zone
est remplacée par la pose centrale (sinon le réseau en laisse un fantôme
pâle dans la pose débruitée) ; dans la pose centrale, la traînée reprend sa
valeur d'origine légèrement lissée, sur un trait fin (largeur de la PSF,
prolongé un peu au-delà des extrémités détectées, uniforme sur sa longueur),
et seul son excès positif est multiplié par `accent` (1 = telle quelle,
> 1 = accentuée) : un masque large et flou accentuait le milieu plus que les
bouts et remettait du bruit autour (traînée en « soucoupe »).

Rémanence (option du montage, `Remanence`) : sur les poses linéaires (après
débruitage s'il y en a un), ce qui dépasse nettement le fond laisse une
traînée qui s'efface d'un facteur constant à chaque pose ; l'image courante
garde toute sa luminosité et le bruit du fond n'est pas touché.

Sortie : FITS 16 bits (même en-tête) dans un dossier à part, que le moteur
d'AllskyStudio monte ensuite comme la séquence d'origine.
"""
from __future__ import annotations

import json
import logging
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

from minicam.allsky import rowfix
from minicam.allsky.npu import run_tiled

log = logging.getLogger("minicam.allsky")

FRAMES = 5
ZERO, STEP = 64, 0.125
# poses débruitées en même temps (write_all) : pendant que le NPU passe une
# pose, le processeur prépare la suivante (le NPU est pris à tour de rôle)
WORKERS = 2
CLIP = (-8.0, 23.875)


def pack(raw: np.ndarray, black: float) -> np.ndarray:
    r = raw.astype(np.float32) - black
    return np.stack([r[0::2, 0::2], r[0::2, 1::2], r[1::2, 0::2], r[1::2, 1::2]])


def quantize(x: np.ndarray) -> np.ndarray:
    """Entrée uint8 du modèle : np.clip(np.round(np.clip(x, *CLIP) / STEP + ZERO),
    0, 255) — même arrondi au pair (OpenCV, ×8 exact), 15× plus rapide."""
    c = np.clip(x, *CLIP)
    return cv2.convertScaleAbs(c.reshape(-1, c.shape[-1]), alpha=1.0 / STEP, beta=ZERO).reshape(c.shape)


def unpack(p: np.ndarray, black: float) -> np.ndarray:
    _, h, w = p.shape
    r = np.empty((2 * h, 2 * w), np.float32)
    r[0::2, 0::2], r[0::2, 1::2], r[1::2, 0::2], r[1::2, 1::2] = p
    return r + black


class StreakMasks:
    """{indice de pose: (masque large, masque du trait)} en float32 (plans),
    dessinés à la demande : seuls les segments sont gardés pour toute la
    séquence (4 Mo de masques par pose à traînée : 28 Go pour une nuit de
    6 800 poses à fausses traînées, service tué). Large : zone remplacée dans
    les poses voisines (anti-fantôme). Trait : largeur de la PSF, prolongé de
    4 px à chaque bout, plateau uniforme."""

    def __init__(self, streaks_json: Path, shape: tuple) -> None:
        self.shape = shape
        self.segs: dict[int, list] = {}
        if streaks_json.exists():
            for s in json.loads(streaks_json.read_text()):
                self.segs.setdefault(int(s["frame"]), []).append(
                    tuple(s[c] / 2 for c in ("x1", "y1", "x2", "y2")))
        self._cache: dict[int, tuple] = {}
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self.segs)

    def get(self, k: int, default=None):
        if k not in self.segs:
            return default
        with self._lock:
            if k not in self._cache:
                if len(self._cache) > 2 * (FRAMES + WORKERS):
                    self._cache.pop(min(self._cache))
                self._cache[k] = self._draw(self.segs[k])
            return self._cache[k]

    def _draw(self, segs: list) -> tuple:
        wide = np.zeros(self.shape, np.uint8)
        core = np.zeros(self.shape, np.uint8)
        for x1, y1, x2, y2 in segs:
            cv2.line(wide, (round(x1), round(y1)), (round(x2), round(y2)), 1, 5)
            L = max(math.hypot(x2 - x1, y2 - y1), 1e-6)
            ux, uy = (x2 - x1) / L * 4, (y2 - y1) / L * 4
            cv2.line(core, (round(x1 - ux), round(y1 - uy)), (round(x2 + ux), round(y2 + uy)), 1, 3)
        return (cv2.GaussianBlur(cv2.dilate(wide, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 1.5),
                cv2.GaussianBlur(core.astype(np.float32), (0, 0), 0.7))


class Remanence:
    """Traînée « comète » : s_t = max(decay · s_{t−1}, excès_t) ; l'image
    sortie prend max(excès_t, decay · s_{t−1}) là où la traînée dépasse le
    seuil. Excès = plans (noir retiré) moins leur fond lissé ; seuil = 3 fois
    le bruit de l'excès."""

    def __init__(self, decay: float) -> None:
        self.decay = decay
        self.state: np.ndarray | None = None

    def apply(self, planes: np.ndarray) -> np.ndarray:
        bg = np.stack([cv2.GaussianBlur(p, (0, 0), 12) for p in planes])
        e = planes - bg
        sub = e[:, ::4, ::4]
        tau = 3 * float(np.median(np.abs(sub - np.median(sub))) * 1.4826 + 1e-6)
        strong = np.where(e > tau, e, 0)
        if self.state is None or self.state.shape != e.shape:
            self.state = strong
            return planes
        carry = self.decay * self.state
        out = np.where(carry > tau, np.maximum(e, carry), e)
        self.state = np.maximum(carry, strong)
        return bg + out


class _Serial:
    """Le modèle NPU pris à tour de rôle par les fils de write_all."""

    def __init__(self, model, lock: threading.Lock) -> None:
        self.model, self.lock, self.in_shape = model, lock, model.in_shape

    def run(self, x):
        with self.lock:
            return self.model.run(x)


class SequenceDenoiser:
    def __init__(self, model, files: list[Path], streaks_json: Path | None = None,
                 accent: float = 1.0, rowfix: bool = False) -> None:
        """model : NbgModel (entrée uint8 1×20×H×W, sortie 1×4×H×W), ou tout
        objet avec run() et in_shape ; None = pas de débruitage (rémanence ou
        correction des bandes seules) ; files : FITS de la séquence, dans
        l'ordre ; rowfix : bandes de lignes retirées à la lecture (IMX678)."""
        self.model = model
        self.files = files
        self.accent = accent
        self.rowfix = rowfix
        hd = fits.getheader(files[0])
        self.black = float(hd.get("BLKLEVEL", 0))
        mid = len(files) // 2
        d = self._planes(mid)[1] - self._planes(min(mid + 1, len(files) - 1))[1]
        self.sigma = float(np.median(np.abs(d - np.median(d))) * 1.4826 / math.sqrt(2)) or 1.0
        self.idx = [int(f.stem) if f.stem.isdigit() else k for k, f in enumerate(files)]
        shape = self._planes(0).shape[1:]
        self.masks = StreakMasks(streaks_json, shape) if streaks_json else {}
        self._cache: dict[int, np.ndarray] = {}
        self._loading: dict[int, threading.Event] = {}
        self._lock = threading.Lock()
        self._npu = threading.Lock()

    def _planes(self, k: int) -> np.ndarray:
        raw = fits.getdata(self.files[k])
        if self.rowfix:
            raw = rowfix.correct(raw)
        return pack(raw, self.black)

    def _norm(self, k: int) -> np.ndarray:
        return self._entry(k)[0]

    def _u8(self, k: int) -> np.ndarray:
        return self._entry(k)[1]

    def _entry(self, k: int) -> tuple:
        """(pose k normalisée, sa quantification), lues une fois même si
        plusieurs fils les demandent."""
        while True:
            with self._lock:
                v = self._cache.get(k)
                if v is not None:
                    return v
                ev = self._loading.get(k)
                mine = ev is None
                if mine:
                    ev = self._loading[k] = threading.Event()
            if not mine:
                ev.wait()
                continue        # évincée entre-temps : relue
            try:
                p = self._planes(k) / self.sigma
                # quantifiée une fois ici (la pose entre dans FRAMES fenêtres)
                v = (p, quantize(p) if self.model is not None else None)
                with self._lock:
                    if len(self._cache) > 2 * (FRAMES + WORKERS):
                        self._cache.pop(min(self._cache))
                    self._cache[k] = v
                return v
            finally:
                with self._lock:
                    del self._loading[k]
                ev.set()

    def frame(self, k: int) -> np.ndarray:
        """Pose k débruitée (RAW float32 pleine résolution, noir compris)."""
        if self.model is None:
            return unpack(self._norm(k) * self.sigma, self.black)
        n = len(self.files)
        h = FRAMES // 2
        # aux bords de la séquence, la première / dernière pose est répétée
        ks = [min(max(j, 0), n - 1) for j in range(k - h, k + h + 1)]
        centre = self._norm(k)
        stack = []
        for j in ks:
            m = self.masks.get(self.idx[j], (None,))[0] if j != k else None
            if m is None:
                stack.append(self._u8(j))
            else:
                # traînée d'une voisine : sa zone remplacée par la pose centrale
                stack.append(quantize(self._norm(j) * (1 - m) + centre * m))
        u8 = np.concatenate(stack)
        # plus grand que l'entrée du modèle (IMX477…) : tuiles recouvrantes
        corr = run_tiled(_Serial(self.model, self._npu), u8, margin=48)
        out = centre + corr
        m = self.masks.get(self.idx[k])
        if m is not None:
            core = m[1]
            res = np.stack([cv2.GaussianBlur(r, (0, 0), 0.8) for r in centre - out])
            out = out + core * (res + (self.accent - 1) * np.maximum(res, 0))
        return unpack(out * self.sigma, self.black)

    def write_all(self, out_dir: Path, progress=None, remanence: float = 0.0) -> list[Path]:
        """Toutes les poses -> FITS dans out_dir ; remanence = facteur
        d'effacement de la traînée par pose (0 = aucune)."""
        out_dir.mkdir(parents=True, exist_ok=True)
        rem = Remanence(remanence) if remanence > 0 else None
        n = len(self.files)
        workers = WORKERS if self.model is not None else 1
        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="tdenoise")
        pending = {k: pool.submit(self.frame, k) for k in range(min(workers, n))}
        try:
            return self._write_in_order(out_dir, pool, pending, workers, rem, progress)
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

    def _write_in_order(self, out_dir, pool, pending, workers, rem, progress) -> list[Path]:
        written = []
        n = len(self.files)
        for k, f in enumerate(self.files):
            raw = pending.pop(k).result()
            if k + workers < n:
                pending[k + workers] = pool.submit(self.frame, k + workers)
            if rem is not None:
                raw = unpack(rem.apply(pack(raw, self.black)), self.black)
            hd = fits.getheader(f)
            white = (1 << int(hd.get("BITDEPTH", 16))) - 1
            data = np.clip(np.round(raw), 0, white).astype(np.uint16)
            dst = out_dir / f.name
            fits.PrimaryHDU(data=data, header=hd).writeto(dst, overwrite=True)
            written.append(dst)
            if progress:
                progress(k + 1, len(self.files))
        return written
