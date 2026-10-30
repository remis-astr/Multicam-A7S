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

Détecteur appris (option `model`) : StreakNet, U-Net exécuté sur le NPU
(apprentissage dans npu/allsky du dépôt A7S, sur des traînées synthétiques
injectées dans de vraies poses). Il remplace le seuil + Hough : 7 à 15 fois
plus sensible aux traînées faibles et apprend à ignorer arbres, fils et
lumières. Entrées calculées ici (mêmes fonctions qu'à l'apprentissage) :
différence courante et précédente en σ, fond, et (4 canaux) dispersion
temporelle par pixel ; sortie : probabilité « traînée » par pixel, puis
segments par composantes connexes. Hystérésis temporelle : un segment fort
(probabilité 0,95, ≥ 30 px en demi-rés.) est retenu seul ; un segment faible
(0,5, ≥ 12 px) seulement s'il prolonge un segment de la pose précédente
(satellite faible qui traverse le champ) en s'étant déplacé. Tout segment
qui retombe au même endroit qu'un segment des 10 poses précédentes est un
objet fixe qui bouge sur place (fil, poteau, feuillage, bord lumineux) et
n'est pas retenu. Au-delà de ces 10 poses, une carte de fréquentation qui
s'efface lentement (demi-vie ≈ 350 poses) rejette les traînées qui tombent
là où beaucoup d'autres ont été vues (nuit du 29/10 près d'un arbre : 95 %
des 13 000 fausses traînées de l'arbre retirées, les 11 vraies gardées).
Mesuré le 21/10 sur les poses
IMX327 du Pi Zero : 0,03–0,04 fausse détection par pose pour les segments
forts. Hough reste le secours sans modèle.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

# --- Entrées et sorties de StreakNet (communes à l'apprentissage et à la carte)
IN_CLIP = (-8.0, 24.0)        # σ ; entrée uint8 du NPU = valeur / 0,125 + 64
NET_ZERO, NET_STEP = 64, 0.125
SPREAD_FRAMES = 10
NET_STRONG = (0.95, 30)       # (seuil de probabilité, longueur min. en px demi-rés.)
NET_WEAK = (0.5, 12)
# Carte de fréquentation (pleine résolution, cases de HEAT_CELL px) : chaque
# traînée détectée y ajoute 1 sur les cases qu'elle traverse, la carte
# s'efface de HEAT_DECAY par pose (demi-vie ≈ 350 poses) ; une traînée dont
# au moins la moitié du tracé passe sur des cases ≥ HEAT_BUSY est rejetée.
HEAT_CELL, HEAT_DECAY, HEAT_BUSY = 32, 0.998, 1.0


def median5(a, b, c, d, e) -> np.ndarray:
    """Médiane exacte de 5 images par min/max (7× plus rapide que np.median)."""
    f = np.maximum(np.minimum(a, b), np.minimum(c, d))
    g = np.minimum(np.maximum(a, b), np.maximum(c, d))
    return np.maximum(np.minimum(e, f), np.minimum(np.maximum(e, f), g))


def background(frames: list) -> np.ndarray:
    return median5(*frames) if len(frames) == 5 else np.median(np.stack(frames), axis=0)


def noise_sigma(diff: np.ndarray) -> float:
    d = diff[::4, ::4]
    return float(np.median(np.abs(d - np.median(d))) * 1.4826 + 1e-6)


def spread_map(grays: list) -> np.ndarray:
    """MAD temporel par pixel des poses données (demi-rés.)."""
    g = np.stack(grays)
    return 1.4826 * np.median(np.abs(g - np.median(g, axis=0)), axis=0)


def spread_feature(spread: np.ndarray) -> np.ndarray:
    return np.clip(np.log2(spread / (np.median(spread[::4, ::4]) + 1e-6) + 1e-3), -4.0, 8.0)


def features(diff: np.ndarray, diff_prev: np.ndarray, bg: np.ndarray,
             spread: np.ndarray | None = None) -> np.ndarray:
    """(3 ou 4, H, W) float32 à partir des images demi-résolution du détecteur."""
    s = noise_sigma(diff)
    sp = noise_sigma(diff_prev)
    b = np.arcsinh((bg - np.median(bg[::4, ::4])) / (5 * s))
    ch = [np.clip(diff / s, *IN_CLIP), np.clip(diff_prev / sp, *IN_CLIP), np.clip(b, *IN_CLIP)]
    if spread is not None:
        ch.append(spread_feature(spread))
    return np.stack(ch).astype(np.float32)


def pad16(x: np.ndarray) -> np.ndarray:
    h, w = x.shape[-2:]
    ph, pw = (-h) % 16, (-w) % 16
    # zéros = « aucune différence » ; recopier le bord crée de fausses
    # traînées horizontales sur les dernières lignes (jamais vu à l'apprentissage)
    return np.pad(x, [(0, 0)] * (x.ndim - 2) + [(0, ph), (0, pw)])


def to_u8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x / NET_STEP + NET_ZERO), 0, 255).astype(np.uint8)


def collinear(a, b, max_angle: float = 6.0, max_dist: float = 6.0) -> bool:
    """Deux segments (x1, y1, x2, y2, …) sur la même droite."""
    aa = math.degrees(math.atan2(a[3] - a[1], a[2] - a[0])) % 180
    ab = math.degrees(math.atan2(b[3] - b[1], b[2] - b[0])) % 180
    if min(abs(aa - ab), 180 - abs(aa - ab)) > max_angle:
        return False
    L = max(math.hypot(a[2] - a[0], a[3] - a[1]), 1e-6)
    mx, my = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return abs((a[3] - a[1]) * (mx - a[0]) - (a[2] - a[0]) * (my - a[1])) / L < max_dist


def same_place(a, b) -> bool:
    """Même droite et presque même position (objet fixe)."""
    if not collinear(a, b):
        return False
    L = max(math.hypot(a[2] - a[0], a[3] - a[1]), math.hypot(b[2] - b[0], b[3] - b[1]))
    d = math.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2)
    return d < 0.3 * L + 4


def continues_from(p, w) -> bool:
    """w prolonge p : même droite, déplacé le long d'elle d'une longueur de
    traînée environ (pose suivante d'un objet qui traverse le champ)."""
    if not collinear(p, w):
        return False
    L = max(math.hypot(p[2] - p[0], p[3] - p[1]), math.hypot(w[2] - w[0], w[3] - w[1]))
    d = math.hypot((p[0] + p[2] - w[0] - w[2]) / 2, (p[1] + p[3] - w[1] - w[3]) / 2)
    return 0.3 * L + 4 <= d <= 2.5 * L + 10


def segments(prob: np.ndarray, thresh: float = 0.5, min_px: int = 10,
             min_len: float = 12.0) -> list:
    """Carte de probabilité (demi-rés.) -> segments (x1, y1, x2, y2, score)
    en demi-résolution : composantes connexes allongées, droite par ACP."""
    mask = (prob > thresh).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < min_px:
            continue
        x0, y0, w, h = (int(v) for v in stats[k, :4])
        ys, xs = np.nonzero(lab[y0:y0 + h, x0:x0 + w] == k)
        ys, xs = ys + y0, xs + x0
        pts = np.stack([xs, ys], 1).astype(np.float32)
        c = pts.mean(0)
        _, sv, vt = np.linalg.svd(pts - c, full_matrices=False)
        d = vt[0]
        proj = (pts - c) @ d
        length = float(proj.max() - proj.min())
        width = sv[1] / math.sqrt(len(pts)) if len(sv) > 1 else 0.0
        if length < min_len or width > 0.25 * length:
            continue
        p1, p2 = c + proj.min() * d, c + proj.max() * d
        out.append((float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1]),
                    float(prob[ys, xs].mean())))
    return out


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
                 crop_size: int = 96, max_per_frame: int = 20, model=None) -> None:
        """model : StreakNet sur le NPU (minicam.allsky.npu.NbgModel, ou tout
        objet avec run(uint8 1×C×H×W) -> logits et in_shape) ; None = Hough."""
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
        self.model = model
        self.channels = int(model.in_shape[1]) if model is not None else 0
        need = max(window + 1, SPREAD_FRAMES if self.channels == 4 else 0)
        self.history: deque[np.ndarray] = deque(maxlen=need if model is not None else window)
        self.previous: list[Streak] = []
        self._weak_prev: list = []
        self._seen: deque[list] = deque(maxlen=10)   # segments faibles des poses précédentes
        self._bg_prev: np.ndarray | None = None        # fond de la pose précédente
        self._heat: np.ndarray | None = None           # carte de fréquentation
        self.fixed = 0                                 # traînées rejetées par la carte

    def _gray(self, img: np.ndarray) -> np.ndarray:
        # mêmes poids 0,299 / 0,587 / 0,114 que l'apprentissage, calculés par
        # OpenCV en entier (arrondi ≤ 0,5 ADU, très en dessous du bruit)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        g = g.astype(np.float32)
        h, w = g.shape
        return cv2.resize(g, (w // self.scale, h // self.scale), interpolation=cv2.INTER_AREA)

    def add(self, img: np.ndarray) -> list[Streak]:
        """Image suivante (HxW ou HxWx3, BGR, n'importe quelle échelle) ->
        traînées détectées (vides tant que la fenêtre n'est pas pleine)."""
        g = self._gray(img)
        streaks: list[Streak] = []
        if self.model is not None:
            if len(self.history) == self.history.maxlen:
                segs, diff, mad = self._net(g)
                if len(segs) > self.max_per_frame:
                    self.disturbed += 1
                    segs = []
                for seg in segs:
                    streaks.append(self._describe(seg, diff, mad, img))
        elif len(self.history) >= 3:
            bg = background(list(self.history))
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
        streaks = self._not_fixed(streaks, img.shape[:2])
        for s in streaks:
            s.kind = classify(s)
        self.previous = streaks
        return streaks

    def _not_fixed(self, streaks: list[Streak], shape: tuple) -> list[Streak]:
        """Retire les traînées qui retombent là où beaucoup d'autres ont été
        vues récemment (arbre, toit, antenne : objet fixe qui bouge sur place,
        au-delà des 10 poses de `_seen`) ; toutes les détections, retenues ou
        non, alimentent la carte."""
        if self._heat is None:
            self._heat = np.zeros((shape[0] // HEAT_CELL + 1, shape[1] // HEAT_CELL + 1), np.float32)
        self._heat *= HEAT_DECAY
        cells = [_heat_cells(s, self._heat.shape) for s in streaks]
        kept = [s for s, c in zip(streaks, cells)
                if np.mean(self._heat[c] >= HEAT_BUSY) < 0.5]
        self.fixed += len(streaks) - len(kept)
        for c in cells:
            self._heat[c] += 1
        return kept

    def _net(self, g: np.ndarray):
        from minicam.allsky.npu import run_tiled
        hist = list(self.history)
        w = self.window
        bg = background(hist[-w:])
        # fond de la pose précédente : celui calculé au tour d'avant
        bgp = self._bg_prev if self._bg_prev is not None else background(hist[-w - 1:-1])
        self._bg_prev = bg
        diff = g - bg
        spread = spread_map(hist[-SPREAD_FRAMES:]) if self.channels == 4 else None
        x = to_u8(features(diff, hist[-1] - bgp, bg, spread))
        logit = run_tiled(self.model, x, margin=64, pad_value=NET_ZERO)[0]
        prob = 1 / (1 + np.exp(-logit))
        strong = segments(prob, thresh=NET_STRONG[0], min_len=NET_STRONG[1])
        weak = segments(prob, thresh=NET_WEAK[0], min_len=NET_WEAK[1])
        kept = strong + [w for w in weak
                         if not any(collinear(st, w) for st in strong)
                         and any(continues_from(p, w) for p in self._weak_prev)]
        kept = [k for k in kept if not any(same_place(p, k) for f in self._seen for p in f)]
        self._weak_prev = weak
        self._seen.append(weak)
        segs = [tuple(int(round(v)) for v in s[:4]) for s in kept]
        return segs, diff, noise_sigma(diff)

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


def _heat_cells(s: Streak, shape: tuple) -> tuple:
    """Cases de la carte de fréquentation traversées par la traînée (indices numpy)."""
    n = int(max(abs(s.x2 - s.x1), abs(s.y2 - s.y1)) // (HEAT_CELL // 2)) + 2
    cells = {(min(int(y // HEAT_CELL), shape[0] - 1), min(int(x // HEAT_CELL), shape[1] - 1))
             for x, y in zip(np.linspace(s.x1, s.x2, n), np.linspace(s.y1, s.y2, n))}
    return tuple(np.array(sorted(cells)).T)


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
