"""Détection des traînées (satellites, météores, avions) image par image,
pour la séquence allsky de la carte.

Même principe que le mode Satellites d'AllskyStudio (_compute_Dg, _hough_E) :
différence entre l'image et la médiane des images voisines (fond + étoiles,
qui bougent peu d'une image à l'autre), seuil, segments par HoughLinesP. Ici
en continu (fenêtre glissante des N dernières images, luminance en
demi-résolution), et chaque traînée est décrite pour être classée :

- longueur, angle, largeur, luminosité moyenne ;
- profil de luminosité le long du segment : un satellite est régulier, un
  météore varie (éclat, effilement), un avion est en pointillés (feux) ;
- continuité : la traînée prolonge-t-elle une traînée de l'image
  précédente (même droite) ? Satellites et avions oui, météores non.

`classify()` applique des règles simples ; les vignettes (`crop`) servent à
constituer le jeu d'exemples étiquetés d'un futur classifieur sur le NPU.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Streak:
    x1: int
    y1: int
    x2: int
    y2: int            # extrémités, pixels de l'image d'origine
    length: float
    angle: float       # degrés, 0..180
    brightness: float  # excès moyen sur le fond (unités de l'image)
    profile_cv: float  # écart-type / moyenne du profil le long du segment
    gaps: float        # part du segment sous le seuil (pointillés)
    continues: bool    # prolonge une traînée de l'image précédente
    kind: str = "?"
    crop: np.ndarray | None = field(default=None, repr=False)


class StreakDetector:
    def __init__(self, window: int = 5, k_sigma: float = 5.0, min_len: int = 40,
                 hough_thresh: int = 30, max_gap: int = 6, scale: int = 2,
                 crop_size: int = 96, max_per_frame: int = 20) -> None:
        self.window = window
        self.k_sigma = k_sigma
        self.min_len = min_len
        self.hough_thresh = hough_thresh
        self.max_gap = max_gap
        self.scale = scale
        self.crop_size = crop_size
        # Au-delà, l'image a changé en bloc (nuage, phares, lumière, réglage
        # de pose) : rien n'est retenu, l'image est comptée « perturbée ».
        self.max_per_frame = max_per_frame
        self.disturbed = 0
        self.history: deque[np.ndarray] = deque(maxlen=window)
        self.previous: list[Streak] = []

    def _gray(self, img: np.ndarray) -> np.ndarray:
        g = img.astype(np.float32)
        if g.ndim == 3:
            g = 0.114 * g[:, :, 0] + 0.587 * g[:, :, 1] + 0.299 * g[:, :, 2]
        h, w = g.shape
        return cv2.resize(g, (w // self.scale, h // self.scale), interpolation=cv2.INTER_AREA)

    def add(self, img: np.ndarray) -> list[Streak]:
        """Image suivante (HxW ou HxWx3, BGR, n'importe quelle échelle) ->
        traînées détectées (vides tant que la fenêtre n'est pas pleine)."""
        g = self._gray(img)
        streaks: list[Streak] = []
        if len(self.history) >= 3:
            bg = np.median(np.stack(self.history), axis=0)
            diff = g - bg
            mad = np.median(np.abs(diff[::4, ::4] - np.median(diff[::4, ::4]))) * 1.4826 + 1e-6
            binary = (diff > self.k_sigma * mad).astype(np.uint8) * 255
            # isolés (étoiles qui scintillent, pixels chauds) retirés
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
            lines = cv2.HoughLinesP(binary, 1, np.pi / 180, self.hough_thresh,
                                    minLineLength=self.min_len // self.scale,
                                    maxLineGap=self.max_gap)
            if lines is not None:
                segs = _merge(lines.reshape(-1, 4))
                if len(segs) > self.max_per_frame:
                    self.disturbed += 1
                    segs = []
                for seg in segs:
                    streaks.append(self._describe(seg, diff, mad, img))
        self.history.append(g)
        for s in streaks:
            s.kind = classify(s)
        self.previous = streaks
        return streaks

    def _describe(self, seg, diff, mad, img) -> Streak:
        x1, y1, x2, y2 = (int(v) for v in seg)
        n = max(int(math.hypot(x2 - x1, y2 - y1)), 2)
        xs = np.linspace(x1, x2, n).round().astype(int).clip(0, diff.shape[1] - 1)
        ys = np.linspace(y1, y2, n).round().astype(int).clip(0, diff.shape[0] - 1)
        prof = diff[ys, xs]
        on = prof > self.k_sigma * mad
        # largeur : excès sur un petit segment perpendiculaire au milieu
        ang = math.atan2(y2 - y1, x2 - x1)
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        perp = [diff[int(np.clip(my + t * math.cos(ang), 0, diff.shape[0] - 1)),
                     int(np.clip(mx - t * math.sin(ang), 0, diff.shape[1] - 1))] for t in range(-6, 7)]
        width = float(np.sum(np.array(perp) > 0.5 * max(prof.max(), 1e-6)))
        s = self.scale
        st = Streak(x1 * s, y1 * s, x2 * s, y2 * s, length=n * s,
                    angle=math.degrees(ang) % 180, brightness=float(prof.mean()),
                    profile_cv=float(prof.std() / max(prof.mean(), 1e-6)),
                    gaps=float(1 - on.mean()), continues=self._continues(x1, y1, x2, y2))
        st.crop = _crop(img, st, self.crop_size)
        return st

    def _continues(self, x1, y1, x2, y2) -> bool:
        """Même droite qu'une traînée de l'image précédente (angle et distance)."""
        a = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180
        for p in self.previous:
            px1, py1, px2, py2 = (v / self.scale for v in (p.x1, p.y1, p.x2, p.y2))
            if min(abs(a - p.angle), 180 - abs(a - p.angle)) > 3:
                continue
            # distance du milieu courant à la droite précédente
            num = abs((py2 - py1) * (x1 + x2) / 2 - (px2 - px1) * (y1 + y2) / 2 + px2 * py1 - py2 * px1)
            if num / max(math.hypot(px2 - px1, py2 - py1), 1e-6) < 4:
                return True
        return False


def _merge(segs: np.ndarray) -> list:
    """Regroupe les segments de Hough presque colinéaires et proches."""
    out: list[list[float]] = []
    for x1, y1, x2, y2 in segs.tolist():
        a = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180
        for o in out:
            oa = math.degrees(math.atan2(o[3] - o[1], o[2] - o[0])) % 180
            if min(abs(a - oa), 180 - abs(a - oa)) < 3:
                num = abs((o[3] - o[1]) * (x1 + x2) / 2 - (o[2] - o[0]) * (y1 + y2) / 2 + o[2] * o[1] - o[3] * o[0])
                if num / max(math.hypot(o[2] - o[0], o[3] - o[1]), 1e-6) < 3:
                    pts = [(o[0], o[1]), (o[2], o[3]), (x1, y1), (x2, y2)]
                    d = np.array([math.cos(math.radians(oa)), math.sin(math.radians(oa))])
                    proj = [np.dot(p, d) for p in pts]
                    o[0], o[1] = pts[int(np.argmin(proj))]
                    o[2], o[3] = pts[int(np.argmax(proj))]
                    break
        else:
            out.append([x1, y1, x2, y2])
    return out


def _crop(img: np.ndarray, s: Streak, size: int) -> np.ndarray:
    """Vignette carrée centrée sur la traînée, côté = longueur (≥ size),
    ramenée à size×size."""
    h, w = img.shape[:2]
    side = int(max(size, s.length * 1.1))
    cx, cy = (s.x1 + s.x2) // 2, (s.y1 + s.y2) // 2
    x0, y0 = max(0, cx - side // 2), max(0, cy - side // 2)
    c = img[y0:min(h, y0 + side), x0:min(w, x0 + side)]
    return cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA)


def classify(s: Streak) -> str:
    """Règles provisoires (à remplacer par le classifieur NPU appris sur des
    vignettes étiquetées) : pointillés = avion ; prolonge l'image précédente
    ou profil régulier = satellite ; isolé à profil variable = météore."""
    if s.gaps > 0.35:
        return "avion"
    if s.continues or s.profile_cv < 0.45:
        return "satellite"
    return "météore"
