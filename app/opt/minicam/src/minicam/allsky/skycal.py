"""Étalonnage astrométrique d'une séance allsky et tracé des constellations.

Porté de Rpicamera3 (backend/astrometry/skycal.py), qui l'avait repris d'ici
puis amélioré sur le ciel au 2,8 mm :

Étalonnage : les poses sont ramenées en niveaux de gris (grande image : réduite
2×2, médiane 3×3 sur les RAW contre les pixels chauds ; petite image, IMX327/462
ou binning : pleine taille, sinon ses étoiles d'un pixel disparaissent), puis
étirées linéairement du fond (médiane) aux étoiles (99,9e centile) — l'ancien
envoi brut écrasait les étoiles d'un fisheye aux coins noirs. Une pose seule
étant souvent trop bruitée, on résout la MOYENNE des poses prises en moins de
2 min (10 au plus) par le service de plate solving en mode grand champ
(projection fisheye ARC + SIP de Skyshot). Le résultat (en-tête FITS WCS,
heure moyenne des poses, cercle de l'objectif) est gardé dans `skycal.json`.

La caméra est fixe : à l'instant t, un pixel vise la même déclinaison et une
ascension droite augmentée de la rotation sidérale depuis l'étalonnage.
Un objet (α, δ) se trouve donc, à t, au pixel du WCS où α' = α − Δ, δ' = δ.

Tracé : lignes et noms des constellations (allsky/sky_overlay.json,
d3-celestial, BSD-3), étoiles brillantes et objets du catalogue GoTo
(web/catalog/catalog.json). Points tracés seulement dans le cercle du fisheye
et là où l'aller-retour pixel → ciel retombe juste ; lignes coupées aux sauts
(plus de longs traits parasites hors des étoiles appariées).
"""
from __future__ import annotations

import collections
import json
import logging
import math
import os
import threading
import time
import warnings
from pathlib import Path

import cv2
import numpy as np

from minicam import platesolve as skyshot

log = logging.getLogger("minicam.allsky.skycal")

ROOT = Path(__file__).resolve().parents[3]
OVERLAY_DATA = ROOT / "allsky" / "sky_overlay.json"
CATALOG = ROOT / "web" / "catalog" / "catalog.json"
CAL_NAME = "skycal.json"
CAL_BIN = 2              # réduction des grandes images avant résolution
SMALL_W = 3000           # en dessous (IMX327/462, binning) : pas de réduction ni de médiane
AVG_WINDOW_S = 120.0     # poses moyennées : prises en moins de 2 min (rotation du ciel)
AVG_MAX = 10
SIDEREAL_DEG_PER_S = 360.98564736629 / 86400.0
OBJECT_MAX_MAG = 6.5     # objets du catalogue tracés : assez brillants pour un champ allsky
FONT_PATHS = ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")
TMP = "/dev/shm/minicam-skycal.png"


# ------------------------------------------------------------------ étalonnage
def frame_time(path: Path) -> float:
    """Heure de la pose = heure d'écriture du fichier (comme l'incrustation)."""
    return os.stat(path).st_mtime


def reduce_gray(g: np.ndarray, hot_pixels: bool = False) -> np.ndarray:
    """Gris pleine résolution → image à résoudre. Grande image (≥ 3000 px) :
    réduite 2×2, et médiane 3×3 si `hot_pixels` (RAW). Petite image : telle
    quelle — réduite ou filtrée, ses étoiles d'un pixel disparaissent (mesuré
    sur Rpicamera3 en binning au 2,8 mm : échec avec réduction + médiane,
    391 étoiles appariées en pleine taille)."""
    g = np.asarray(g, dtype=np.float32)
    h, w = g.shape
    if w < SMALL_W:
        return g
    r = cv2.resize(g, (w // CAL_BIN, h // CAL_BIN), interpolation=cv2.INTER_AREA)
    return cv2.medianBlur(r, 3) if hot_pixels else r


def raw_gray(raw: np.ndarray, pattern: str = "RGGB") -> np.ndarray:
    """RAW Bayer (h, w) → image à résoudre (voir reduce_gray). Grande image :
    la réduction 2×2 additionne les 4 couleurs. Petite : dématriçage en gris
    pleine taille."""
    raw = np.asarray(raw)
    if raw.shape[1] >= SMALL_W:
        return reduce_gray(raw, hot_pixels=True)
    top = float(raw.max()) or 1.0
    u16 = np.clip(raw.astype(np.float32) * (65535.0 / top), 0, 65535).astype(np.uint16)
    code = {"RGGB": cv2.COLOR_BayerRG2GRAY, "BGGR": cv2.COLOR_BayerBG2GRAY,
            "GRBG": cv2.COLOR_BayerGR2GRAY, "GBRG": cv2.COLOR_BayerGB2GRAY}.get(pattern.upper(),
                                                                                 cv2.COLOR_BayerRG2GRAY)
    return cv2.cvtColor(u16, code).astype(np.float32)


def gray_small(img: np.ndarray) -> np.ndarray:
    """Pose BGR/mono 8 bits (JPEG, PNG) → image à résoudre."""
    return reduce_gray(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img)


def _file_gray(path: Path) -> np.ndarray | None:
    """Pose enregistrée de la séance (JPEG, PNG, FITS RAW) → image à résoudre."""
    if path.suffix.lower() in (".fits", ".fit"):
        from astropy.io import fits
        with fits.open(path) as hd:
            data, head = hd[0].data, hd[0].header
        if data is None:
            return None
        if data.ndim == 3:
            return reduce_gray(data.astype(np.float32).sum(axis=0))
        return raw_gray(data, str(head.get("BAYERPAT", "RGGB")).strip())
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return None if img is None else gray_small(img)


def image_circle(g: np.ndarray) -> tuple[float, float, float] | None:
    """Cercle utile d'un objectif fisheye circulaire (coins noirs) sur le gris
    réduit : (cx, cy, r) en pixels réduits, ou None si l'image est pleine
    (pas de coins noirs). Le sol sombre en bas ne gêne pas : le cercle est
    celui qui englobe la zone éclairée (ciel)."""
    b = cv2.GaussianBlur(g, (0, 0), 3)
    dark, sky = np.percentile(b, (1, 50))
    if sky - dark < 3:          # pas de contraste coins/ciel : image pleine
        return None
    thr = float(dark + 0.5 * (sky - dark))
    mask = (b > thr).astype(np.uint8)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    (cx, cy), r = cv2.minEnclosingCircle(max(cnts, key=cv2.contourArea))
    h, w = g.shape
    # coins éclairés (image pleine) : pas de cercle à imposer
    corners = [b[2, 2], b[2, w - 3], b[h - 3, 2], b[h - 3, w - 3]]
    if sum(c > thr for c in corners) >= 2 or r >= 0.5 * math.hypot(w, h) * 0.98:
        return None
    return float(cx), float(cy), float(r)


def stretch_u8(g: np.ndarray) -> np.ndarray:
    """Étirement linéaire du fond (médiane) aux étoiles (99,9e centile), 8 bits."""
    lo, hi = np.percentile(g, (50, 99.9))
    return (np.clip((g - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def solve_gray(g: np.ndarray, t: float, size: tuple[int, int], deadline_ms: float = 30000,
               wide: bool = True) -> dict | None:
    """Gris réduit (moyenne de poses) pris à l'instant t → étalonnage, ou None.
    size : taille (l, h) des poses de la séance."""
    # mesuré sur Rpicamera3 au 2,8 mm (RAW moyennés) : résolu en 2,6 s là où
    # l'ancien étirement calé sur les coins noirs du fisheye échouait
    cv2.imwrite(TMP, stretch_u8(g))
    t0 = time.monotonic()
    r = skyshot.solve_file(TMP, deadline_ms=deadline_ms, timeout_s=deadline_ms / 1000 + 30, wide=wide)
    if r.get("status") != "solved" or not r.get("fits_header"):
        log.info("[skycal] %s en %.1f s", r.get("status") or r.get("error"), time.monotonic() - t0)
        return None
    w, h = size
    b = w / g.shape[1]             # réduction appliquée (2 pour une grande image, 1 sinon)
    circ = image_circle(g)
    sx, sy = w / g.shape[1], h / g.shape[0]
    return {
        "time": t,
        # cercle de l'objectif fisheye (pixels des poses), None si image pleine
        "circle": None if circ is None else [(circ[0] + 0.5) * sx - 0.5, (circ[1] + 0.5) * sy - 0.5,
                                             circ[2] * (sx + sy) / 2],
        "image_size": [w, h],          # taille des poses de la séance
        "bin": b,                      # pixels du WCS = poses réduites d'autant
        "header": r["fits_header"],
        "ra": r["ra"], "dec": r["dec"],
        "scale_arcsec": r["scale_arcsec"] / b,
        "fov_width_deg": r["fov_width_deg"],
        "n_matches": r.get("n_matches"), "rms_px": r.get("rms_px"),
        "solved_at": time.time(), "solve_s": round(time.monotonic() - t0, 1),
    }


def _save(session_dir: Path, cal: dict) -> dict:
    (session_dir / CAL_NAME).write_text(json.dumps(cal))
    log.info("[skycal] %s étalonnée : AD %.2f Déc %+.2f, %.0f″/px, champ %.0f°, %d étoiles, "
             "%d pose(s) moyennée(s), %.1f s", session_dir.name, cal["ra"], cal["dec"],
             cal["scale_arcsec"], cal["fov_width_deg"], cal["n_matches"] or 0,
             cal.get("averaged") or 1, cal["solve_s"])
    return cal


def load(session_dir: Path) -> dict | None:
    try:
        return json.loads((session_dir / CAL_NAME).read_text())
    except (OSError, ValueError):
        return None


def _session_frames(session_dir: Path) -> list[Path]:
    for pat in ("[0-9]*.jpg", "[0-9]*.png", "[0-9]*.fits"):
        files = sorted(session_dir.glob(pat))
        if files:
            return files
    return []


def _image_size(path: Path) -> tuple[int, int]:
    if path.suffix.lower() in (".fits", ".fit"):
        from astropy.io import fits
        hd = fits.getheader(path)
        return int(hd["NAXIS1"]), int(hd["NAXIS2"])
    from PIL import Image
    with Image.open(path) as im:
        return im.size


def ensure(session_dir: Path, tries: int = 5) -> dict | None:
    """Étalonnage d'une séance passée : celui déjà fait, sinon essais sur des
    groupes de poses consécutives répartis dans la nuit (nuages, crépuscule)."""
    cal = load(session_dir)
    if cal:
        return cal
    files = _session_frames(session_dir)
    if not files:
        return None
    for k in range(tries):
        i = int((k + 0.5) * len(files) / tries)
        t_ref = frame_time(files[i])
        group = [f for f in files[i:i + AVG_MAX] if frame_time(f) - t_ref <= AVG_WINDOW_S]
        pairs = [(g, f) for g, f in ((_file_gray(f), f) for f in group) if g is not None]
        if not pairs:
            continue
        shape = pairs[0][0].shape
        pairs = [(g, f) for g, f in pairs if g.shape == shape]
        t = sum(frame_time(f) for _, f in pairs) / len(pairs)
        try:
            cal = solve_gray(sum(g for g, _ in pairs) / len(pairs), t, _image_size(pairs[0][1]))
        except skyshot.SolverUnavailable as e:
            log.warning("[skycal] %s", e)
            return None
        if cal:
            cal["frames"] = [f.name for _, f in pairs]
            cal["averaged"] = len(pairs)
            return _save(session_dir, cal)
    return None


class LiveCalibrator:
    """Pendant une séance : à partir de la pose `first`, au plus une fois par
    `every_s` secondes, résout la moyenne des poses récentes (moins de 2 min)
    jusqu'à réussir. En arrière-plan, une tentative à la fois. Les poses sont
    reçues en mémoire : le mode « événements » n'écrit pas toutes les poses.
    Espacement en temps et non en poses : au crépuscule, en poses courtes, les
    essais ne s'épuisent pas avant l'apparition des étoiles."""

    SKIP = 2   # premières poses écartées : pose et gain pas encore stabilisés

    def __init__(self, session_dir: Path, first: int = 4, every_s: float = 60.0,
                 max_tries: int = 30) -> None:
        self.session_dir, self.first, self.every_s, self.max_tries = session_dir, first, every_s, max_tries
        self.cal = load(session_dir)
        self.tries = 0
        self.last_error: str | None = None
        self._busy = False
        self._last_try = -1e9
        self._recent: collections.deque = collections.deque(maxlen=AVG_MAX)
        self._overlay = None

    def on_frame(self, idx: int, t: float, *, bgr: np.ndarray | None = None,
                 raw: np.ndarray | None = None, pattern: str = "RGGB") -> None:
        """Pose prise à t : bgr (JPEG/PNG, uint8) ou raw (FITS, Bayer)."""
        if self.cal or idx < self.SKIP or (bgr is None and raw is None):
            return
        g = gray_small(bgr) if bgr is not None else raw_gray(raw, pattern)
        src = bgr if bgr is not None else raw
        self._recent.append((g, t, (src.shape[1], src.shape[0])))
        now = time.monotonic()
        if (self._busy or self.tries >= self.max_tries or idx < self.first
                or now - self._last_try < self.every_s):
            return
        size = self._recent[-1][2]
        group = [(gg, tt) for gg, tt, ss in self._recent
                 if t - tt <= AVG_WINDOW_S and ss == size and gg.shape == g.shape]
        mean = sum(gg for gg, _ in group) / len(group)
        t_mean = sum(tt for _, tt in group) / len(group)
        self._busy = True
        self._last_try = now
        self.tries += 1

        def run() -> None:
            try:
                cal = solve_gray(mean, t_mean, size)
                if cal:
                    cal["averaged"] = len(group)
                    self.cal = _save(self.session_dir, cal)
                    self.last_error = None
                else:
                    self.last_error = f"non résolu ({len(group)} pose(s) moyennée(s))"
            except Exception as e:      # service absent, image illisible…
                self.last_error = str(e)
                log.info("[skycal] étalonnage en direct : %s", e)
            finally:
                self._busy = False
        threading.Thread(target=run, name="skycal", daemon=True).start()

    def overlay(self) -> "SkyOverlay | None":
        if not self.cal:
            return None
        if self._overlay is None or self._overlay.cal is not self.cal:
            self._overlay = SkyOverlay(self.cal)
        return self._overlay

    def state(self) -> dict:
        c = self.cal
        return {"calibrated": bool(c), "tries": self.tries, "busy": self._busy, "error": self.last_error,
                **({"ra": round(c["ra"], 2), "dec": round(c["dec"], 2),
                    "fov_deg": round(c["fov_width_deg"]), "stars": c.get("n_matches"),
                    "averaged": c.get("averaged"), "fisheye": bool(c.get("circle"))} if c else {})}


# ------------------------------------------------------------------ tracé
_fonts = threading.local()


def _font(size: int):
    """Police chargée une fois par taille et par fil (29 chargements par pose
    sinon) ; un objet FreeType par fil : montage et aperçu peuvent tracer ensemble."""
    cache = getattr(_fonts, "d", None)
    if cache is None:
        cache = _fonts.d = {}
    f = cache.get(size)
    if f is None:
        from PIL import ImageFont
        f = next((ImageFont.truetype(p, size) for p in FONT_PATHS if os.path.exists(p)), None)
        cache[size] = f = f or ImageFont.load_default()
    return f


class SkyOverlay:
    """Constellations, étoiles brillantes et objets tracés sur une pose de la séance."""

    def __init__(self, cal: dict, constellations=True, stars=True, objects=True) -> None:
        from astropy.io import fits
        from astropy.wcs import WCS
        self.cal = cal
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.wcs = WCS(fits.Header.fromstring(cal["header"]))
        self.t0 = cal["time"]
        self.bin = cal.get("bin", 1)
        self.W, self.H = cal["image_size"]
        # rayon utile autour du centre : demi-diagonale + marge (en degrés)
        self.ra_c, self.dec_c = cal["ra"], cal["dec"]
        self.radius = 0.5 * math.hypot(self.W, self.H) * cal["scale_arcsec"] / 3600 * 1.05
        self.radius = min(self.radius, 120.0)
        data = json.loads(OVERLAY_DATA.read_text()) if constellations else {"lines": [], "names": []}
        # lignes échantillonnées le long des grands cercles (tous les ~2°)
        self.lines = [self._densify(np.array(s["pts"], float)) for s in data["lines"]]
        self.cnames = data["names"]
        cat = json.loads(CATALOG.read_text()).get("objects", []) if (stars or objects) else []
        self.labels = [o for o in cat if np.isfinite(o.get("ra", np.nan)) and (
            (stars and o["cat"] == "star") or
            (objects and o["cat"] not in ("star", "solar") and (o.get("mag") or 99) <= OBJECT_MAX_MAG))]

    @staticmethod
    def _densify(pts: np.ndarray, step_deg: float = 2.0) -> np.ndarray:
        out = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            va, vb = _unit(*a), _unit(*b)
            ang = math.degrees(math.acos(float(np.clip(va @ vb, -1, 1))))
            n = max(1, int(ang / step_deg))
            for k in range(1, n + 1):
                t = k / n
                if ang > 1e-6:
                    s = math.radians(ang)
                    v = (math.sin((1 - t) * s) * va + math.sin(t * s) * vb) / math.sin(s)
                else:
                    v = vb
                out.append(_radec(v))
        return np.array(out)

    def _project(self, ra: np.ndarray, dec: np.ndarray, t: float, size: tuple[int, int]):
        """(α, δ) J2000 → pixels de l'image `size` à l'instant t ; NaN hors champ."""
        d = SIDEREAL_DEG_PER_S * (t - self.t0)
        ra0 = (ra - d) % 360.0
        # hors du rayon utile : la projection fisheye y devient fausse
        far = _sep(ra0, dec, self.ra_c, self.dec_c) > self.radius
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                x, y = self.wcs.all_world2pix(ra0, dec, 0, maxiter=30, tolerance=1e-3, quiet=True)
            except Exception:
                x, y = self.wcs.wcs_world2pix(ra0, dec, 0)
        bad = ~self._valid(x, y, ra0, dec)
        sx, sy = size[0] / (self.W / self.bin), size[1] / (self.H / self.bin)
        x = (x + 0.5) * sx - 0.5
        y = (y + 0.5) * sy - 0.5
        circ = self.cal.get("circle")
        if circ:   # fisheye circulaire : rien dans les coins noirs
            kx, ky = size[0] / self.W, size[1] / self.H
            cx, cy, r = (circ[0] + 0.5) * kx - 0.5, (circ[1] + 0.5) * ky - 0.5, circ[2] * (kx + ky) / 2
            with np.errstate(invalid="ignore"):
                bad |= np.hypot(x - cx, y - cy) > r
        far |= bad
        x[far] = np.nan
        y[far] = np.nan
        return x, y

    def _valid(self, x: np.ndarray, y: np.ndarray, ra0: np.ndarray, dec: np.ndarray) -> np.ndarray:
        """Pixels WCS dignes de confiance : l'aller-retour pixel → ciel retombe
        sur le point (la distorsion SIP extrapolée hors des étoiles appariées
        renvoie n'importe où : longues lignes parasites)."""
        ok = np.isfinite(x) & np.isfinite(y)
        if not ok.any():
            return ok
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                ra2, dec2 = self.wcs.all_pix2world(np.where(ok, x, 0), np.where(ok, y, 0), 0)
            except Exception:
                return ok
        return ok & (_sep(ra2, dec2, ra0, dec) < 0.5)

    def geometry(self, t: float, size: tuple[int, int]) -> dict:
        """Tracé à l'instant t pour une image `size` (l, h), en pixels :
        {"lines": [[(x, y), …], …], "names": [(x, y, texte)],
         "stars": [(x, y, nom)], "objects": [(x, y, nom)]}. Lignes coupées
        hors du champ utile et aux sauts (points tous les ~2° : un saut de plus
        de 8 % de la largeur est faux)."""
        w, h = size
        out = {"lines": [], "names": [], "stars": [], "objects": []}
        n_line = [len(c) for c in self.lines]
        pts = list(self.lines)
        pts.append(np.array([[n["ra"], n["dec"]] for n in self.cnames]) if self.cnames else np.zeros((0, 2)))
        pts.append(np.array([[o["ra"], o["dec"]] for o in self.labels]) if self.labels else np.zeros((0, 2)))
        allp = np.concatenate([p for p in pts if len(p)]) if any(len(p) for p in pts) else np.zeros((0, 2))
        if not len(allp):
            return out
        x, y = self._project(allp[:, 0], allp[:, 1], t, (w, h))   # toutes en une projection
        ok = np.isfinite(x) & np.isfinite(y)
        jump = 0.08 * w
        i0 = 0
        for n in n_line:
            seg: list = []
            for j in range(i0, i0 + n):
                if seg and ok[j] and math.hypot(x[j] - seg[-1][0], y[j] - seg[-1][1]) > jump:
                    if len(seg) > 1:
                        out["lines"].append(seg)
                    seg = []
                if ok[j] and -w < x[j] < 2 * w and -h < y[j] < 2 * h:
                    seg.append((float(x[j]), float(y[j])))
                elif seg:
                    if len(seg) > 1:
                        out["lines"].append(seg)
                    seg = []
            if len(seg) > 1:
                out["lines"].append(seg)
            i0 += n
        for c in self.cnames:
            if ok[i0] and 0 <= x[i0] < w and 0 <= y[i0] < h:
                out["names"].append((float(x[i0]), float(y[i0]), c["name"].upper()))
            i0 += 1
        for o in self.labels:
            if ok[i0] and 0 <= x[i0] < w and 0 <= y[i0] < h:
                if o["cat"] == "star":
                    out["stars"].append((float(x[i0]), float(y[i0]), o["name"]))
                else:
                    out["objects"].append((float(x[i0]), float(y[i0]),
                                           (o.get("desig") or o["name"]).split(" · ")[0]))
            i0 += 1
        return out

    def draw(self, img: np.ndarray, t: float) -> np.ndarray:
        """Trace sur `img` (BGR uint8 ou uint16, modifiée et renvoyée)."""
        h, w = img.shape[:2]
        top = 65535 if img.dtype == np.uint16 else 255
        k = w / 1920.0
        col_line = tuple(int(c * top / 255) for c in (150, 115, 70))     # bleu discret
        col_text = tuple(int(c * top / 255) for c in (230, 190, 140))
        col_star = tuple(int(c * top / 255) for c in (170, 230, 255))
        col_obj = tuple(int(c * top / 255) for c in (150, 230, 160))
        thick = max(1, int(round(1.2 * k)))
        g = self.geometry(t, (w, h))
        for seg in g["lines"]:
            pts = np.array([(round(px * 16), round(py * 16)) for px, py in seg], np.int32)
            cv2.polylines(img, [pts], False, col_line, thick, cv2.LINE_AA, 4)
        texts = [(px, py, name, col_text, int(15 * k), True) for px, py, name in g["names"]]
        for kind, c, rr in (("stars", col_star, 3), ("objects", col_obj, 6)):
            r = max(2, int(round(rr * k)))
            for px, py, name in g[kind]:
                cv2.circle(img, (int(px), int(py)), r, c, thick, cv2.LINE_AA)
                texts.append((px + r + 3 * k, py - r - 2 * k, name, c, int(13 * k), False))
        if texts:
            self._texts(img, texts, top)
        return img

    @staticmethod
    def _texts(img: np.ndarray, texts: list, top: int) -> None:
        """Textes accentués (PIL) sur des vignettes : seules les zones écrites sont copiées."""
        from PIL import Image, ImageDraw
        h, w = img.shape[:2]
        fonts: dict[int, object] = {}
        placed: list[tuple[int, int, int, int]] = []
        for x, y, s, c, size, centred in texts:
            f = fonts.setdefault(size, _font(max(9, size)))
            l, t_, r, b = f.getbbox(s)
            tw, th = r - l, b - t_
            x0 = int(x - tw / 2) if centred else int(x)
            y0 = int(y - th / 2) if centred else int(y - th)
            x0, y0 = max(0, min(w - tw - 2, x0)), max(0, min(h - th - 4, y0))
            # pas d'étiquette sur une autre (amas serrés) : la première placée gagne
            rect = (x0 - 2, y0 - 2, x0 + tw + 4, y0 + th + 6)
            if any(rect[0] < q[2] and q[0] < rect[2] and rect[1] < q[3] and q[1] < rect[3] for q in placed):
                continue
            placed.append(rect)
            box = img[y0:y0 + th + 4, x0:x0 + tw + 2]
            if box.size == 0:
                continue
            if img.dtype == np.uint16:
                tile = Image.fromarray((box >> 8).astype(np.uint8))
            else:
                tile = Image.fromarray(np.ascontiguousarray(box))
            d = ImageDraw.Draw(tile)
            d.text((1 - l + 1, 1 - t_ + 1), s, font=f, fill=(0, 0, 0))      # ombre
            d.text((1 - l, 1 - t_), s, font=f, fill=tuple(int(v * 255 / top) for v in c))
            out = np.asarray(tile)
            box[...] = out.astype(np.uint16) * 257 if img.dtype == np.uint16 else out


def _unit(ra: float, dec: float) -> np.ndarray:
    a, d = math.radians(ra), math.radians(dec)
    return np.array([math.cos(d) * math.cos(a), math.cos(d) * math.sin(a), math.sin(d)])


def _radec(v: np.ndarray) -> list[float]:
    v = v / np.linalg.norm(v)
    return [math.degrees(math.atan2(v[1], v[0])) % 360, math.degrees(math.asin(float(v[2])))]


def _sep(ra, dec, ra0, dec0):
    ra, dec = np.radians(ra), np.radians(dec)
    a0, d0 = np.radians(ra0), np.radians(dec0)     # scalaires ou tableaux
    c = np.sin(dec) * np.sin(d0) + np.cos(dec) * np.cos(d0) * np.cos(ra - a0)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))
