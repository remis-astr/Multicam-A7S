"""Détection des traînées (satellites, météores, avions) image par image,
pour la séquence allsky de la carte.

Même principe que le mode Satellites d'AllskyStudio (_compute_Dg, _hough_E) :
différence entre l'image et la médiane des images voisines (fond + étoiles,
qui bougent peu d'une image à l'autre), seuil, segments par HoughLinesP. Ici
en continu (fenêtre glissante des N dernières images, luminance en
demi-résolution), et chaque traînée est décrite pour être classée :

- longueur, angle, largeur, luminosité moyenne ;
- profil de luminosité le long du segment : pics réguliers (`blink`, flashs
  des stroboscopes d'un avion, toutes les ~1 s) ou lisse ;
- traînée parallèle toute proche dans la même pose (`parallel` : feux de
  bout d'aile d'un avion) ;
- trajectoire (`Tracks`) : les traînées qui se prolongent d'une pose à
  l'autre (trous de TRACK_LINK poses tolérés) forment une trajectoire, et
  une trace faible, sous le seuil de détection, dans le prolongement du
  segment sur la différence de la pose précédente ou suivante (`before`,
  `after`) la rallonge d'une pose.

Classement par trajectoire (`Tracks.kind`), revu à chaque pose tant
qu'elle est ouverte (traînées des poses précédentes comprises,
`StreakDetector.revised`) : un météore dure moins de METEOR_MAX_S, donc
une trajectoire sur plus de poses n'en est pas un ; avion si assez de ses
traînées ont des pics réguliers ou une parallèle ; satellite sinon. Mesuré
sur les nuits du 06/11 et du 13/11 (règles pose par pose d'avant) : 85 à
90 % des « météores » appartenaient à une trajectoire de 3 poses ou plus
(avions surtout : flashs sur une traînée de feux continue), et la plupart
des « avions » étaient des satellites faibles (profil sous 5σ, compté
comme des trous). Les vignettes (`crop`) servent à constituer le jeu
d'exemples étiquetés d'un futur classifieur sur le NPU.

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
Une zone d'exclusion dessinée dans la page Timelapse (`exclude`) retire
en plus, dès la première pose, les traînées dont la moitié du tracé y tombe.
Mesuré le 21/10 sur les poses
IMX327 du Pi Zero : 0,03–0,04 fausse détection par pose pour les segments
forts. Hough reste le secours sans modèle.
"""
from __future__ import annotations

import ctypes
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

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
# Pose perturbée (trop de segments) : seuls restent les segments longs (px
# pleine résolution) et contrastés (en σ du bruit), s'ils sont peu nombreux ;
# une vraie perturbation (nuage, phares) en donnerait plus.
DISTURBED_MIN_LEN, DISTURBED_MIN_SNR, DISTURBED_MAX_KEPT = 100, 5.0, 3
# Classement par trajectoire : un météore dure moins de METEOR_MAX_S ; une
# trajectoire peut manquer TRACK_LINK - 1 poses (traînée sous le seuil).
METEOR_MAX_S = 1.0
TRACK_LINK = 3
# Trace faible dans la pose voisine : excès médian le long du prolongement,
# moyenné sur 3 px de large, par rapport à des bandes parallèles (en σ du
# bruit par pixel), au moins TRACE_MIN et TRACE_Z fois son incertitude.
TRACE_MIN, TRACE_Z = 0.5, 4.0
# Pics réguliers (feux à éclats) : au moins BLINK_PEAKS pics d'au moins
# BLINK_SNR σ, séparés par un creux sous BLINK_VALLEY fois le plus faible
# des deux, espacements réguliers (écart-type / moyenne ≤ BLINK_CV).
# Deux pics suffisent si le creux entre eux tombe sous BLINK_DARK (ni un
# météore ni un satellite ne s'éteignent au milieu de leur traînée).
BLINK_PEAKS, BLINK_SNR, BLINK_VALLEY, BLINK_CV, BLINK_DARK = 3, 6.0, 0.7, 0.35, 0.3
# Parallèle : même angle (± PARALLEL_ANGLE°), à PARALLEL_DIST px (demi-rés.)
# de la droite, côte à côte sur au moins la moitié de la plus courte.
PARALLEL_ANGLE, PARALLEL_DIST = 4.0, (3.0, 25.0)
# Trajectoire « avion » : au moins cette part de ses traînées à éclats ou parallèles.
PLANE_SHARE = 0.25
# Une trajectoire relie des traînées jusqu'à TRACK_REACH px (demi-rés.) par
# pose d'écart, même courtes : un avion n'est souvent détecté qu'autour de
# ses flashs (segments de 15-20 px qui avancent de 70 px par pose). Écart à
# la droite toléré : TRACK_PERP px + TRACK_SLOPE × distance.
TRACK_REACH, TRACK_PERP, TRACK_SLOPE = 250.0, 6.0, 0.07
# Part de la pose où l'objet est visible : longueur de la traînée / avance
# d'une pose à l'autre (ramenée à la durée de pose). Un satellite est éclairé
# toute la pose (≈ 1), un avion vu seulement à ses flashs bien moins.
PLANE_DUTY = 0.5
# Une traînée isolée (trajectoire courte) n'est un météore que si elle sort
# nettement du bruit (excès moyen en σ par pixel) ; sinon « incertain » :
# nuit du 06/11, plus de 1 100 détections isolées sans rien de visible.
# Météore du 13/11 (pose 5590, JPEG étiré) : 7,8 ; détections de bruit : 0,5
# en médiane, 3,7 au 99e centile.
METEOR_SNR = 4.0
# Traînée isolée courte (< METEOR_SHORT px pleine rés.) : point ou tache
# plutôt que météore, sauf nettement au-dessus du bruit.
METEOR_SHORT, METEOR_SHORT_SNR = 60, 8.0
# Halo : bandes parallèles à HALO_OFFSETS px (demi-rés.) de la traînée, la
# plus claire rapportée à la traînée. Presque nul pour un météore ; fort pour
# une double traînée d'avion ou des fils éclairés par une lampe : pas un météore.
HALO_OFFSETS = (-15, -11, -7, 7, 11, 15)
HALO_MAX = 0.25


# Calculs par pixel autour de StreakNet en Halide (native/streakprep_gen.cpp,
# compilé sur la carte par native/build.sh) : mêmes résultats que le code
# numpy ci-dessous, qui reste le secours sans la bibliothèque. 4K : ≈ 330 ms
# de numpy par pose.
_NATIVE_LIB = Path(__file__).resolve().parents[3] / "native" / "libstreakprep.so"
_native = None          # bibliothèque chargée, False si absente
USE_NATIVE = True       # False : numpy seul (comparaisons)


def _lib():
    global _native
    if not USE_NATIVE:
        return None
    if _native is None:
        try:
            lib = ctypes.CDLL(str(_NATIVE_LIB))
            P, I, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
            lib.streak_gray_run.argtypes = [P, I, I, I, P]
            lib.streak_bg_run.argtypes = [P] * 6 + [I, I, P, P]
            lib.streak_feat_run.argtypes = [P, P, P, I, I, F, F, F, F, P]
            _native = lib
        except OSError:
            _native = False
    return _native or None


def _ptr(a: np.ndarray) -> int:
    assert a.flags.c_contiguous
    return a.ctypes.data


def _run(status: int, what: str) -> None:
    if status != 0:
        raise RuntimeError(f"Halide {what} : statut {status}")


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


def continues_from(p, w, poses: int = 1, step: float = 1.0) -> bool:
    """w prolonge p : même droite, déplacé le long d'elle d'une longueur de
    traînée environ (pose suivante d'un objet qui traverse le champ), ou
    d'autant de longueurs que de poses les séparent. step : période des
    poses / durée de pose (intervalle plus long que la pose : l'objet
    avance de step longueurs d'une pose à l'autre)."""
    if not collinear(p, w):
        return False
    L = max(math.hypot(p[2] - p[0], p[3] - p[1]), math.hypot(w[2] - w[0], w[3] - w[1]))
    d = math.hypot((p[0] + p[2] - w[0] - w[2]) / 2, (p[1] + p[3] - w[1] - w[3]) / 2)
    return 0.3 * L + 4 <= d <= poses * ((step + 1.5) * L + 10)


def segments(prob: np.ndarray, thresh: float = 0.5, min_px: int = 10,
             min_len: float = 12.0) -> list:
    """Carte de probabilité (demi-rés.) -> segments (x1, y1, x2, y2, score)
    en demi-résolution : composantes connexes allongées, droite par ACP."""
    return _components(prob > thresh, lambda ys, xs: prob[ys, xs], min_px, min_len)


def segments_logit(logit: np.ndarray, thresh: float = 0.5, min_px: int = 10,
                   min_len: float = 12.0) -> list:
    """Comme segments(), depuis les logits du réseau : la sigmoïde n'est
    calculée que sur les pixels retenus (4K : 25 ms de moins par pose)."""
    t = math.log(thresh / (1 - thresh))
    return _components(logit > t, lambda ys, xs: 1 / (1 + np.exp(-logit[ys, xs].astype(np.float64))),
                       min_px, min_len)


def _components(mask: np.ndarray, values, min_px: int, min_len: float) -> list:
    """Composantes connexes du masque -> segments, toutes à la fois : moments
    par bincount, axe principal par la matrice de covariance 2×2 (mêmes
    longueur, largeur et extrémités que l'ACP par SVD de chaque composante,
    sans boucle Python par composante)."""
    m8 = mask.astype(np.uint8)
    n, lab = cv2.connectedComponents(m8, connectivity=8)
    if n <= 1:
        return []
    idx = np.flatnonzero(m8)
    k = lab.ravel()[idx]
    ys, xs = np.divmod(idx, mask.shape[1])
    cnt = np.bincount(k, minlength=n).astype(np.float64)
    big = cnt >= min_px
    big[0] = False
    sel = big[k]
    ys, xs, k = ys[sel], xs[sel], k[sel]
    if not len(k):
        return []
    fx, fy = xs.astype(np.float64), ys.astype(np.float64)
    c = np.maximum(cnt, 1)
    cx = np.bincount(k, fx, n) / c
    cy = np.bincount(k, fy, n) / c
    dx, dy = fx - cx[k], fy - cy[k]
    sxx = np.bincount(k, dx * dx, n)
    syy = np.bincount(k, dy * dy, n)
    sxy = np.bincount(k, dx * dy, n)
    # valeurs propres de [[sxx, sxy], [sxy, syy]] (= carrés des valeurs singulières)
    half = np.sqrt(((sxx - syy) / 2) ** 2 + sxy ** 2)
    l1 = (sxx + syy) / 2 + half
    l2 = np.maximum((sxx + syy) / 2 - half, 0.0)
    ang = 0.5 * np.arctan2(2 * sxy, sxx - syy)
    ux, uy = np.cos(ang), np.sin(ang)
    proj = dx * ux[k] + dy * uy[k]
    pmin = np.full(n, np.inf)
    pmax = np.full(n, -np.inf)
    np.minimum.at(pmin, k, proj)
    np.maximum.at(pmax, k, proj)
    score = np.bincount(k, values(ys, xs), n) / c
    out = []
    for j in np.nonzero(big)[0]:
        length = pmax[j] - pmin[j]
        width = math.sqrt(l2[j] / cnt[j])
        if length < min_len or width > 0.25 * length:
            continue
        out.append((float(cx[j] + pmin[j] * ux[j]), float(cy[j] + pmin[j] * uy[j]),
                    float(cx[j] + pmax[j] * ux[j]), float(cy[j] + pmax[j] * uy[j]),
                    float(score[j])))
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
    gaps: float        # part du segment sous 0,3 × son niveau haut (trous)
    continues: bool    # prolonge une traînée d'une pose précédente
    kind: str = "?"
    crop: np.ndarray | None = field(default=None, repr=False)
    frame: int = -1
    uid: int = 0       # numéro unique dans la séquence
    snr: float = 0.0   # excès moyen le long du segment, en σ du bruit par pixel
    halo: float = 0.0  # bande parallèle la plus claire / traînée
    blink: int = 0     # nombre de pics réguliers (0 : aucun motif)
    parallel: bool = False   # traînée parallèle proche dans la même pose
    before: bool = False     # trace faible dans le prolongement, pose précédente
    after: bool | None = None  # idem pose suivante (None : pas encore vue)
    track: "Track | None" = field(default=None, repr=False)

    def half(self, scale: int) -> tuple:
        return (self.x1 / scale, self.y1 / scale, self.x2 / scale, self.y2 / scale)


@dataclass
class Track:
    """Traînées successives d'un même objet."""
    members: list = field(default_factory=list)
    first: int = 0
    last: int = 0
    duty: list = field(default_factory=list)   # longueur / avance, par liaison

    def poses(self) -> int:
        """Poses couvertes, traces faibles aux deux bouts comprises."""
        b = any(m.before for m in self.members if m.frame == self.first)
        a = any(m.after for m in self.members if m.frame == self.last)
        return self.last - self.first + 1 + int(b) + int(a)

    def kind(self, max_meteor_poses: int) -> str:
        # fragments brillants d'une même pose : l'objet s'éteint entre deux flashs
        by_frame: dict[int, int] = {}
        for m in self.members:
            if m.snr >= BLINK_SNR:
                by_frame[m.frame] = by_frame.get(m.frame, 0) + 1
        plane = sum(1 for m in self.members
                    if m.blink or m.parallel or (m.snr >= BLINK_SNR and by_frame[m.frame] > 1))
        if plane and plane >= PLANE_SHARE * len(self.members):
            return "avion"
        if self.duty and float(np.median(self.duty)) < PLANE_DUTY:
            return "avion"
        if self.poses() > max_meteor_poses:
            return "satellite"
        best = max(self.members, key=lambda m: m.snr)
        if best.snr < METEOR_SNR or min(m.halo for m in self.members) > HALO_MAX or \
                (max(m.length for m in self.members) < METEOR_SHORT and best.snr < METEOR_SHORT_SNR):
            return "incertain"
        return "météore"


def links(p: tuple, w: tuple, poses: int, step: float = 1.0) -> float | None:
    """w (demi-rés.) suit p à `poses` poses d'écart sur la même droite :
    avance par pose ramenée à la durée de pose, sinon None. Plus permissif
    que continues_from (segments courts loin l'un de l'autre)."""
    La = math.hypot(p[2] - p[0], p[3] - p[1])
    Lb = math.hypot(w[2] - w[0], w[3] - w[1])
    if min(La, Lb) < 1:
        return None
    dx, dy = (w[0] + w[2] - p[0] - p[2]) / 2, (w[1] + w[3] - p[1] - p[3]) / 2
    d = math.hypot(dx, dy)
    L = max(La, Lb)
    if not 0.3 * L + 4 <= d <= max(poses, 1) * max((step + 1.5) * L + 10, step * TRACK_REACH):
        return None

    def adiff(a, b):
        return min(abs(a - b) % 180, 180 - abs(a - b) % 180)
    aa = math.degrees(math.atan2(p[3] - p[1], p[2] - p[0])) % 180
    ab = math.degrees(math.atan2(w[3] - w[1], w[2] - w[0])) % 180
    if d >= L:
        # loin : chaque segment dans la direction du déplacement, avec une
        # tolérance plus large pour les segments courts (angle mal mesuré)
        ad = math.degrees(math.atan2(dy, dx)) % 180
        if adiff(aa, ad) > 6 + 80 / La or adiff(ab, ad) > 6 + 80 / Lb:
            return None
    else:
        if adiff(aa, ab) > 8.0:
            return None
        ux, uy = (p[2] - p[0]) / La, (p[3] - p[1]) / La
        if abs(dx * uy - dy * ux) > TRACK_PERP + TRACK_SLOPE * d:
            return None
    return d / (max(poses, 1) * step)


class Tracks:
    """Trajectoires ouvertes : une traînée rejoint celle dont elle prolonge
    une traînée des TRACK_LINK poses précédentes (dans un sens ou l'autre)."""

    def __init__(self, scale: int) -> None:
        self.scale = scale
        self.open: list[Track] = []

    def update(self, frame: int, streaks: list[Streak], max_meteor_poses: int,
               step: float = 1.0) -> list[Streak]:
        """Rattache les traînées de la pose, puis reclasse les trajectoires
        ouvertes -> traînées des poses précédentes dont le type a changé."""
        self.open = [t for t in self.open if frame - t.last <= TRACK_LINK]
        ends = [(t, [m for m in t.members if m.frame == t.last]) for t in self.open]
        for s in streaks:
            hs = s.half(self.scale)
            t = None
            for u, refs in ends:
                adv = [a for m in refs
                       if (a := links(m.half(self.scale), hs, frame - m.frame, step)) is not None]
                if adv:
                    s.continues = True
                    L = (s.length + sum(m.length for m in refs) / len(refs)) / 2 / self.scale
                    u.duty.append(L / max(min(adv), 1e-6))
                    t = u
                    break
            if t is None:
                # autre fragment de la même pose (deux flashs d'un avion)
                t = next((u for u in self.open
                          if any(m.frame == frame and links(m.half(self.scale), hs, 0, step) is not None
                                 for m in u.members[-4:])), None)
            if t is None:
                t = Track(first=frame)
                self.open.append(t)
            t.members.append(s)
            t.last = frame
            s.track = t
        revised = []
        for t in self.open:
            k = t.kind(max_meteor_poses)
            for m in t.members:
                if m.kind != k:
                    if m.frame != frame and m.kind != "?":
                        revised.append(m)
                    m.kind = k
        return revised


class StreakDetector:
    def __init__(self, window: int = 5, k_sigma: float = 5.0, min_len: int = 40,
                 hough_thresh: int = 30, max_gap: int = 6, scale: int = 2,
                 crop_size: int = 96, max_per_frame: int = 20, model=None,
                 big_model: str | None = None) -> None:
        """model : StreakNet sur le NPU (minicam.allsky.npu.NbgModel, ou tout
        objet avec run(uint8 1×C×H×W) -> logits et in_shape) ; None = Hough.
        big_model : chemin du même réseau à plus grande entrée (1088×1920),
        chargé à la première image qu'il prend en une passe et que `model`
        couvrirait en plusieurs tuiles (4K : 1 passe au lieu de 9)."""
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
        self.big_model = big_model
        self._big = None
        self.channels = int(model.in_shape[1]) if model is not None else 0
        need = max(window + 1, SPREAD_FRAMES if self.channels == 4 else 0)
        self.history: deque[np.ndarray] = deque(maxlen=need if model is not None else window)
        self.previous: list[Streak] = []
        self._weak_prev: list = []
        self._seen: deque[list] = deque(maxlen=10)   # segments faibles des poses précédentes
        self._diff_prev: np.ndarray | None = None      # différence de la pose précédente
        self._s_prev = 1.0                             # et son bruit
        self._heat: np.ndarray | None = None           # carte de fréquentation
        self.fixed = 0                                 # traînées rejetées par la carte
        # zone d'exclusion dessinée dans la page Timelapse : grille booléenne
        # de taille quelconque, étirée sur l'image entière (None = aucune)
        self.exclude: np.ndarray | None = None
        self.excluded = 0                              # traînées rejetées par la zone
        # durée de pose et période des poses (intervalle) : durée d'un météore
        # en poses, avance d'un satellite d'une pose à l'autre
        self.exposure_s = 1.0
        self.period_s = 1.0
        self.tracks = Tracks(scale)
        self.revised: list[Streak] = []    # reclassées par la dernière pose
        self._frame = 0
        self._uid = 0
        self._last_diff: tuple | None = None           # (différence, σ) de la pose précédente

    @property
    def max_meteor_poses(self) -> int:
        """Poses que peut couvrir un météore (à cheval sur deux poses)."""
        return math.ceil(METEOR_MAX_S / max(self.period_s, self.exposure_s, 0.01)) + 1

    @property
    def step(self) -> float:
        return max(self.period_s / max(self.exposure_s, 0.01), 1.0)

    def _gray(self, img: np.ndarray) -> np.ndarray:
        # mêmes poids 0,299 / 0,587 / 0,114 que l'apprentissage, calculés par
        # OpenCV en entier (arrondi ≤ 0,5 ADU, très en dessous du bruit)
        s = self.scale
        h, w = img.shape[:2]
        lib = _lib()
        if lib and img.ndim == 3 and img.dtype == np.uint16 and h % s == 0 and w % s == 0:
            img = np.ascontiguousarray(img)
            out = np.empty((h // s, w // s), np.float32)
            _run(lib.streak_gray_run(_ptr(img), w, h, s, _ptr(out)), "gris")
            return out
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        g = g.astype(np.float32)
        return cv2.resize(g, (w // s, h // s), interpolation=cv2.INTER_AREA)

    def add(self, img: np.ndarray, frame: int | None = None) -> list[Streak]:
        """Image suivante (HxW ou HxWx3, BGR, n'importe quelle échelle) ->
        traînées détectées (vides tant que la fenêtre n'est pas pleine).
        frame : numéro de la pose (sinon compté ici). Les traînées des poses
        précédentes reclassées sont dans self.revised."""
        frame = self._frame + 1 if frame is None else frame
        self._frame = frame
        g = self._gray(img)
        streaks: list[Streak] = []
        diff = None
        if self.model is not None:
            if len(self.history) == self.history.maxlen:
                segs, diff, mad = self._net(g)
                if len(segs) > self.max_per_frame:
                    self.disturbed += 1
                    segs = self._stand_out(segs, diff, mad)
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
        streaks = self._not_fixed(self._outside_zone(streaks, img.shape[:2]), img.shape[:2])
        for s in streaks:
            self._uid += 1
            s.uid, s.frame = self._uid, frame
        _mark_parallel(streaks, self.scale)
        # traces faibles : pose précédente pour celles-ci, celle-ci pour les précédentes
        if diff is not None:
            mad = noise_sigma(diff)
            if self._last_diff is not None:
                for s in streaks:
                    s.before = trace(*self._last_diff, s.half(self.scale), self.step)
            for p in self.previous:
                if p.frame == frame - 1:
                    p.after = trace(diff, mad, p.half(self.scale), self.step)
            self._last_diff = (diff, mad)
        else:
            self._last_diff = None
        self.revised = self.tracks.update(frame, streaks, self.max_meteor_poses, self.step)
        self.previous = streaks
        return streaks

    def _outside_zone(self, streaks: list[Streak], shape: tuple) -> list[Streak]:
        """Retire les traînées dont au moins la moitié du tracé est dans la
        zone d'exclusion."""
        if self.exclude is None or not streaks:
            return streaks
        gh, gw = self.exclude.shape
        kept = []
        for s in streaks:
            n = int(max(abs(s.x2 - s.x1), abs(s.y2 - s.y1))) // 4 + 2
            xs = (np.linspace(s.x1, s.x2, n) * gw / shape[1]).astype(int).clip(0, gw - 1)
            ys = (np.linspace(s.y1, s.y2, n) * gh / shape[0]).astype(int).clip(0, gh - 1)
            if self.exclude[ys, xs].mean() < 0.5:
                kept.append(s)
        self.excluded += len(streaks) - len(kept)
        return kept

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
        lib = _lib() if self.channels == 3 and w == 5 else None
        if lib:
            bg, diff = np.empty_like(g), np.empty_like(g)
            hh, ww = g.shape
            _run(lib.streak_bg_run(*(_ptr(np.ascontiguousarray(f)) for f in hist[-w:]), _ptr(g),
                                   ww, hh, _ptr(bg), _ptr(diff)), "fond")
        else:
            bg = background(hist[-w:])
            diff = g - bg
        s = noise_sigma(diff)
        # différence de la pose précédente = celle calculée au tour d'avant
        # (pose précédente moins son fond) ; au premier tour, calculée ici
        if self._diff_prev is None:
            self._diff_prev = hist[-1] - background(hist[-w - 1:-1])
            self._s_prev = noise_sigma(self._diff_prev)
        if lib:
            x = np.empty((3,) + g.shape, np.uint8)
            _run(lib.streak_feat_run(_ptr(diff), _ptr(self._diff_prev), _ptr(bg), g.shape[1], g.shape[0],
                                     s, self._s_prev, np.median(bg[::4, ::4]), 5 * s, _ptr(x)), "entrées")
        else:
            spread = spread_map(hist[-SPREAD_FRAMES:]) if self.channels == 4 else None
            x = to_u8(features(diff, self._diff_prev, bg, spread))
        self._diff_prev, self._s_prev = diff, s
        logit = run_tiled(self._model_for(g.shape), x, margin=64, pad_value=NET_ZERO)[0]
        strong = segments_logit(logit, thresh=NET_STRONG[0], min_len=NET_STRONG[1])
        weak = segments_logit(logit, thresh=NET_WEAK[0], min_len=NET_WEAK[1])
        kept = strong + [w for w in weak
                         if not any(collinear(st, w) for st in strong)
                         and any(continues_from(p, w) for p in self._weak_prev)]
        kept = [k for k in kept if not any(same_place(p, k) for f in self._seen for p in f)]
        self._weak_prev = weak
        self._seen.append(weak)
        segs = [tuple(int(round(v)) for v in s[:4]) for s in kept]
        return segs, diff, s

    def _model_for(self, shape: tuple):
        th, tw = self.model.in_shape[-2:]
        if (shape[0] <= th and shape[1] <= tw) or not self.big_model:
            return self.model
        if self._big is None:
            from minicam.allsky.npu import NbgModel
            self._big = NbgModel(str(self.big_model))
        bh, bw = self._big.in_shape[-2:]
        return self._big if shape[0] <= bh and shape[1] <= bw else self.model

    def close(self) -> None:
        """Libère les modèles du NPU."""
        for m in (self.model, self._big):
            if m is not None and hasattr(m, "close"):
                m.close()
        self._big = None

    def _stand_out(self, segs: list, diff: np.ndarray, mad: float) -> list:
        """Segments d'une pose perturbée qui ressortent nettement du reste."""
        kept = []
        for x1, y1, x2, y2 in (s[:4] for s in segs):
            length = math.hypot(x2 - x1, y2 - y1)
            if length * self.scale < DISTURBED_MIN_LEN:
                continue
            n = max(int(length), 2)
            xs = np.linspace(x1, x2, n).round().astype(int).clip(0, diff.shape[1] - 1)
            ys = np.linspace(y1, y2, n).round().astype(int).clip(0, diff.shape[0] - 1)
            if diff[ys, xs].mean() >= DISTURBED_MIN_SNR * mad:
                kept.append((x1, y1, x2, y2))
        return kept if len(kept) <= DISTURBED_MAX_KEPT else []

    def _describe(self, seg, diff, mad, img) -> Streak:
        x1, y1, x2, y2 = (int(v) for v in seg)
        n = max(int(math.hypot(x2 - x1, y2 - y1)), 2)
        xs = np.linspace(x1, x2, n).round().astype(int).clip(0, diff.shape[1] - 1)
        ys = np.linspace(y1, y2, n).round().astype(int).clip(0, diff.shape[0] - 1)
        prof = diff[ys, xs]
        band = _band(diff, x1, y1, x2, y2, n)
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
                    gaps=_gaps(band, mad), continues=False, blink=blink(band, mad),
                    snr=float(np.nanmean(band) / mad) if np.isfinite(band).any() else 0.0,
                    halo=_halo(diff, x1, y1, x2, y2, n, band))
        st.crop = _crop(img, st, self.crop_size)
        return st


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


def _band(diff: np.ndarray, x1, y1, x2, y2, n: int, offset: float = 0.0) -> np.ndarray:
    """Profil le long du segment, moyenne de 3 px de large (décalé de
    `offset` px perpendiculairement) ; NaN hors de l'image."""
    L = max(math.hypot(x2 - x1, y2 - y1), 1e-6)
    nx, ny = (y1 - y2) / L, (x2 - x1) / L
    t = np.linspace(0.0, 1.0, max(n, 2))
    h, w = diff.shape
    acc = np.zeros(len(t))
    ok = np.ones(len(t), bool)
    for o in (offset - 1, offset, offset + 1):
        xs = np.rint(x1 + t * (x2 - x1) + o * nx).astype(int)
        ys = np.rint(y1 + t * (y2 - y1) + o * ny).astype(int)
        inside = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        ok &= inside
        acc[inside] += diff[ys[inside], xs[inside]]
    acc /= 3
    acc[~ok] = np.nan
    return acc


def _halo(diff: np.ndarray, x1, y1, x2, y2, n: int, band: np.ndarray) -> float:
    """Bande parallèle la plus claire (médiane le long du segment) rapportée
    à la traînée."""
    on = float(np.nanmedian(band)) if np.isfinite(band).any() else 0.0
    if on <= 0:
        return 0.0
    side = [np.nanmedian(b) for o in HALO_OFFSETS
            if np.isfinite(b := _band(diff, x1, y1, x2, y2, n, o)).any()]
    return float(max(side) / on) if side else 0.0


def blink(band: np.ndarray, sigma: float) -> int:
    """Nombre de pics régulièrement espacés le long du profil (feux à éclats
    d'un avion : flash ~1 fois par seconde, net au-dessus de la traînée des
    feux de position), 0 s'il n'y a pas de tel motif."""
    p = band[np.isfinite(band)]
    if len(p) < 3 * BLINK_PEAKS:
        return 0
    p = np.convolve(p, [0.25, 0.5, 0.25], "same")
    floor = BLINK_SNR * sigma
    cand = [i for i in range(1, len(p) - 1) if p[i] >= p[i - 1] and p[i] > p[i + 1] and p[i] >= floor]
    peaks: list[int] = []
    for i in cand:
        if peaks and min(p[peaks[-1]:i + 1]) > BLINK_VALLEY * min(p[peaks[-1]], p[i]):
            if p[i] > p[peaks[-1]]:       # pas de creux : un seul pic, le plus haut
                peaks[-1] = i
            continue
        peaks.append(i)
    if len(peaks) == 2 and min(p[peaks[0]:peaks[1] + 1]) <= BLINK_DARK * min(p[peaks[0]], p[peaks[1]]):
        return 2
    if len(peaks) < BLINK_PEAKS:
        return 0
    sp = np.diff(peaks)
    return len(peaks) if sp.std() <= BLINK_CV * sp.mean() else 0


def _gaps(band: np.ndarray, sigma: float) -> float:
    """Part du profil sous 0,3 × son niveau haut (90e centile) ; 0 pour une
    traînée trop faible pour qu'un trou se distingue du bruit."""
    p = band[np.isfinite(band)]
    if not len(p):
        return 0.0
    top = float(np.percentile(p, 90))
    if top < BLINK_SNR * sigma:
        return 0.0
    return float(np.mean(p < 0.3 * top))


def trace(diff: np.ndarray, sigma: float, seg: tuple, step: float = 1.0) -> bool:
    """Trace faible du même objet dans une pose voisine (différence `diff`,
    demi-rés.) : dans le prolongement du segment, d'un côté ou de l'autre,
    là où l'objet serait passé pendant la pose précédente ou suivante, plus
    clair que des bandes parallèles de part et d'autre. Un satellite en laisse
    une même sous le seuil de détection, un météore non."""
    x1, y1, x2, y2 = seg
    L = math.hypot(x2 - x1, y2 - y1)
    if L < 4:
        return False
    ux, uy = (x2 - x1) / L, (y2 - y1) / L
    n = max(int(L), 4)
    t0 = (step - 1) * L + 2
    need = TRACE_MIN * sigma
    for ex, ey, sgn in ((x2, y2, 1), (x1, y1, -1)):
        a = (ex + sgn * ux * t0, ey + sgn * uy * t0)
        b = (ex + sgn * ux * (t0 + L), ey + sgn * uy * (t0 + L))
        on = _band(diff, *a, *b, n)
        if np.isfinite(on).sum() < n / 2:
            continue
        off = np.concatenate([_band(diff, *a, *b, n, o) for o in (-10, -7, 7, 10)])
        off = off[np.isfinite(off)]
        if not len(off):
            continue
        on = on[np.isfinite(on)]
        excess = float(np.median(on) - np.median(off))
        if excess >= max(need, TRACE_Z * 1.25 * sigma / math.sqrt(3 * len(on))):
            return True
    return False


def _mark_parallel(streaks: list[Streak], scale: int) -> None:
    """Traînées d'une même pose parallèles et côte à côte (feux de bout
    d'aile, feu à éclats à côté des feux de position)."""
    for i, a in enumerate(streaks):
        for b in streaks[i + 1:]:
            da = abs(a.angle - b.angle)
            if min(da, 180 - da) > PARALLEL_ANGLE:
                continue
            pa, pb = a.half(scale), b.half(scale)
            La = max(math.hypot(pa[2] - pa[0], pa[3] - pa[1]), 1e-6)
            ux, uy = (pa[2] - pa[0]) / La, (pa[3] - pa[1]) / La
            mx, my = (pb[0] + pb[2]) / 2 - pa[0], (pb[1] + pb[3]) / 2 - pa[1]
            dist = abs(mx * uy - my * ux)
            if not PARALLEL_DIST[0] <= dist <= PARALLEL_DIST[1]:
                continue
            # recouvrement le long de la droite de a
            b0 = (pb[0] - pa[0]) * ux + (pb[1] - pa[1]) * uy
            b1 = (pb[2] - pa[0]) * ux + (pb[3] - pa[1]) * uy
            lo, hi = max(0.0, min(b0, b1)), min(La, max(b0, b1))
            Lb = math.hypot(pb[2] - pb[0], pb[3] - pb[1])
            if hi - lo >= 0.5 * min(La, Lb):
                a.parallel = b.parallel = True
