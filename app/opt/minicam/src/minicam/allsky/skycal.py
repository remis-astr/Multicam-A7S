"""Étalonnage astrométrique d'une séance allsky et tracé des constellations.

Étalonnage : une pose de la séance, réduite 2×2 en niveaux de gris, est
résolue par le service de plate solving en mode grand champ (projection
fisheye ARC + SIP de Skyshot). Le résultat (en-tête FITS WCS, heure de la
pose) est gardé dans `skycal.json` de la séance.

La caméra est fixe : à l'instant t, un pixel vise la même déclinaison et une
ascension droite augmentée de la rotation sidérale depuis la pose étalonnée.
Un objet (α, δ) se trouve donc, à t, au pixel du WCS où α' = α − Δ, δ' = δ.

Tracé : lignes et noms des constellations (allsky/sky_overlay.json,
d3-celestial, BSD-3), étoiles brillantes et objets du catalogue GoTo
(web/catalog/catalog.json).
"""
from __future__ import annotations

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

from minicam import platesolve

log = logging.getLogger("minicam.allsky.skycal")

ROOT = Path(__file__).resolve().parents[3]
OVERLAY_DATA = ROOT / "allsky" / "sky_overlay.json"
CATALOG = ROOT / "web" / "catalog" / "catalog.json"
CAL_NAME = "skycal.json"
CAL_BIN = 2
SIDEREAL_DEG_PER_S = 360.98564736629 / 86400.0
# objets du catalogue tracés : assez brillants pour un champ allsky
OBJECT_MAX_MAG = 6.5
FONT_PATHS = ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")


# ------------------------------------------------------------------ étalonnage
def frame_time(path: Path) -> float:
    """Heure de la pose = heure d'écriture du fichier (comme l'incrustation)."""
    return os.stat(path).st_mtime


def _gray(path: Path) -> np.ndarray | None:
    if path.suffix.lower() in (".fits", ".fit"):
        from astropy.io import fits
        data = fits.getdata(path)
        if data.ndim == 3:
            data = data.sum(axis=0)
            return np.clip(data / max(1.0, float(np.percentile(data, 99.9))) * 255, 0, 255).astype(np.uint8)
        mono = platesolve.bayer_to_mono(data.astype(np.uint16))
        return np.clip(mono / max(1.0, float(np.percentile(mono, 99.9))) * 255, 0, 255).astype(np.uint8)
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


def calibrate(session_dir: Path, frame: Path, deadline_ms: float = 30000) -> dict | None:
    """Résout `frame` en grand champ ; écrit et renvoie l'étalonnage (ou None)."""
    g = _gray(frame)
    if g is None:
        return None
    h, w = g.shape
    if frame.suffix.lower() not in (".fits", ".fit"):
        g = cv2.resize(g, (w // CAL_BIN, h // CAL_BIN), interpolation=cv2.INTER_AREA)
        scale = CAL_BIN
    else:
        scale = CAL_BIN       # Bayer 2×2 déjà additionné : même réduction
        w, h = g.shape[1] * CAL_BIN, g.shape[0] * CAL_BIN
    tmp = "/dev/shm/minicam-skycal.png"
    cv2.imwrite(tmp, g)
    t0 = time.monotonic()
    r = platesolve.solve_file(tmp, deadline_ms=deadline_ms, timeout_s=deadline_ms / 1000 + 30, wide=True)
    if r.get("status") != "solved" or not r.get("fits_header"):
        log.info("[skycal] %s : %s en %.1f s", frame.name, r.get("status") or r.get("error"),
                 time.monotonic() - t0)
        return None
    cal = {
        "frame": frame.name,
        "time": frame_time(frame),
        "image_size": [w, h],          # taille des poses de la séance
        "bin": scale,                  # pixels du WCS = poses réduites d'autant
        "header": r["fits_header"],
        "ra": r["ra"], "dec": r["dec"],
        "scale_arcsec": r["scale_arcsec"] / scale,
        "fov_width_deg": r["fov_width_deg"],
        "n_matches": r.get("n_matches"), "rms_px": r.get("rms_px"),
        "solved_at": time.time(), "solve_s": round(time.monotonic() - t0, 1),
    }
    (session_dir / CAL_NAME).write_text(json.dumps(cal))
    log.info("[skycal] %s étalonnée sur %s : AD %.2f Déc %+.2f, %.0f″/px, %d étoiles, %.1f s",
             session_dir.name, frame.name, cal["ra"], cal["dec"], cal["scale_arcsec"],
             cal["n_matches"] or 0, cal["solve_s"])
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


def ensure(session_dir: Path, tries: int = 5) -> dict | None:
    """Étalonnage de la séance : celui déjà fait, sinon essais sur des poses
    réparties dans la nuit (nuages, crépuscule) jusqu'à une solution."""
    cal = load(session_dir)
    if cal:
        return cal
    files = _session_frames(session_dir)
    if not files:
        return None
    for k in range(tries):
        f = files[int((k + 0.5) * len(files) / tries)]
        try:
            cal = calibrate(session_dir, f)
        except platesolve.SolverUnavailable as e:
            log.warning("[skycal] %s", e)
            return None
        if cal:
            return cal
    return None


class LiveCalibrator:
    """Pendant une séance : essaie d'étalonner une pose toutes les `every`
    poses jusqu'à réussir (en arrière-plan, une tentative à la fois)."""

    def __init__(self, session_dir: Path, first: int = 5, every: int = 40, max_tries: int = 12) -> None:
        self.session_dir, self.first, self.every, self.max_tries = session_dir, first, every, max_tries
        self.cal = load(session_dir)
        self.tries = 0
        self._busy = False
        self._overlay = None

    def on_frame(self, idx: int, path: Path) -> None:
        if (self.cal or self._busy or self.tries >= self.max_tries or idx < self.first
                or (idx - self.first) % self.every):
            return
        self._busy = True
        self.tries += 1

        def run() -> None:
            try:
                self.cal = calibrate(self.session_dir, path)
            except Exception as e:      # service absent, image illisible…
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
        return {"calibrated": bool(self.cal), "tries": self.tries, "busy": self._busy}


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
        sx, sy = size[0] / (self.W / self.bin), size[1] / (self.H / self.bin)
        x = (x + 0.5) * sx - 0.5
        y = (y + 0.5) * sy - 0.5
        x[far] = np.nan
        y[far] = np.nan
        return x, y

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
        # toutes les coordonnées en une seule projection
        n_line = [len(c) for c in self.lines]
        pts = list(self.lines)
        pts.append(np.array([[n["ra"], n["dec"]] for n in self.cnames]) if self.cnames else np.zeros((0, 2)))
        pts.append(np.array([[o["ra"], o["dec"]] for o in self.labels]) if self.labels else np.zeros((0, 2)))
        allp = np.concatenate([p for p in pts if len(p)]) if any(len(p) for p in pts) else np.zeros((0, 2))
        if not len(allp):
            return img
        x, y = self._project(allp[:, 0], allp[:, 1], t, (w, h))
        ok = np.isfinite(x) & np.isfinite(y)
        i0 = 0
        for n in n_line:
            xs, ys, oks = x[i0:i0 + n], y[i0:i0 + n], ok[i0:i0 + n]
            i0 += n
            # coupe la ligne là où elle sort du champ utile
            seg = []
            for j in range(n):
                if oks[j] and -w < xs[j] < 2 * w and -h < ys[j] < 2 * h:
                    seg.append((int(round(xs[j] * 16)), int(round(ys[j] * 16))))
                elif seg:
                    if len(seg) > 1:
                        cv2.polylines(img, [np.array(seg, np.int32)], False, col_line, thick, cv2.LINE_AA, 4)
                    seg = []
            if len(seg) > 1:
                cv2.polylines(img, [np.array(seg, np.int32)], False, col_line, thick, cv2.LINE_AA, 4)
        texts = []
        for n in self.cnames:
            if ok[i0] and 0 <= x[i0] < w and 0 <= y[i0] < h:
                texts.append((x[i0], y[i0], n["name"].upper(), col_text, int(15 * k), True))
            i0 += 1
        for o in self.labels:
            if ok[i0] and 0 <= x[i0] < w and 0 <= y[i0] < h:
                star = o["cat"] == "star"
                c = col_star if star else col_obj
                r = max(2, int(round((3 if star else 6) * k)))
                cv2.circle(img, (int(x[i0]), int(y[i0])), r, c, thick, cv2.LINE_AA)
                name = o["name"] if star else (o.get("desig") or o["name"]).split(" · ")[0]
                texts.append((x[i0] + r + 3 * k, y[i0] - r - 2 * k, name, c, int(13 * k), False))
            i0 += 1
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
    a0, d0 = math.radians(ra0), math.radians(dec0)
    c = np.sin(dec) * math.sin(d0) + np.cos(dec) * math.cos(d0) * np.cos(ra - a0)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))
