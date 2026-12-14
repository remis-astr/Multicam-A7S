"""
Plate solving d'une trame de la caméra guide (Multicam A7S en rôle guidage).

Repris du M8S (m8s-ctrl/solver.py), où il appelait ASTAP ; ici le solveur
est le service Skyshot de la carte (minicam-platesolve, client
minicam.platesolve), déjà ouvert pour le Live Stack : ≈ 0,1–3 s au lieu de
1–2 s avec indice et plus de 120 s à l'aveugle pour ASTAP.

Chaîne : trame RAW packée de la caméra de cette carte (/guide/frame sur
127.0.0.1, avec la pose et le gain réglés à la main par l'utilisateur) ->
dépaquetage -> image mono demi-résolution préparée (somme 2×2 du Bayer,
pixels chauds, étirement : minicam.platesolve.prepare_raw) -> FITS 16 bits
en RAM -> Skyshot avec indices (échelle tirée de la focale, position de la
monture) -> J2000 -> JNow. Sans solution avec indices, un second essai
garde l'échelle sans la position (monture mal alignée), puis l'aveugle.
"""
from __future__ import annotations

import datetime as dt
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

import astro
import guidecam
from minicam import platesolve as skyshot

WORK = Path("/dev/shm/minicam_guider_solve.fits")
OPTICS_PATH = Path("/var/lib/minicam/guider/optics.json")
DEADLINE_HINT_MS = 4000    # avec échelle et position
DEADLINE_SCALE_MS = 8000   # échelle seule
DEADLINE_BLIND_MS = 20000  # à l'aveugle

# Focale de l'optique qui porte la caméra guide : réglage persistant, la
# caméra pouvant changer d'optique (lunette chercheuse 177 mm, 415 mm…).
# L'échelle d'une image résolue la confirme (206,265 × pixel µm / ″/px).
GUIDE_FOCAL_MM = 177.0


def load_optics() -> None:
    global GUIDE_FOCAL_MM
    try:
        GUIDE_FOCAL_MM = float(json.loads(OPTICS_PATH.read_text())["focal_mm"])
    except Exception:
        pass


def save_optics(focal_mm: float) -> None:
    global GUIDE_FOCAL_MM
    GUIDE_FOCAL_MM = float(focal_mm)
    OPTICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    OPTICS_PATH.write_text(json.dumps({"focal_mm": GUIDE_FOCAL_MM}))


load_optics()
# Taille de pixel native des capteurs ; les modes "_bin" (binning 2×2
# matériel) la doublent.
SENSOR_PIXEL_UM = {"imx477": 1.55, "imx327": 2.9, "imx462": 2.9,
                   "imx585": 2.9, "imx662": 2.9, "imx678": 2.0}


@dataclass
class SolveResult:
    solved: bool
    ra_j2000_h: float | None = None
    dec_j2000_deg: float | None = None
    ra_jnow_h: float | None = None
    dec_jnow_deg: float | None = None
    rotation_deg: float | None = None      # CROTA2 : angle de position du champ
    scale_arcsec_px: float | None = None
    fov_height_deg: float | None = None
    capture_s: float = 0.0
    solve_s: float = 0.0
    utc: str = ""
    utc_ts: float = 0.0          # instant estimé du milieu de pose (horloge du M8S, s)
    raw_mode: str = ""
    sensor: str = ""
    exposure_ms: float = 0.0     # pose réelle de la trame (lue dans ses en-têtes)
    gain: float = 0.0
    measured_focal_mm: float | None = None
    message: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def pixel_um(frame: guidecam.RawFrame) -> float:
    """Taille effective d'un pixel de la trame : pixel du capteur, doublée
    en binning 2×2 (en-tête X-Binned, sinon suffixe « _bin » du mode)."""
    base = SENSOR_PIXEL_UM.get(frame.sensor, 1.55)
    binned = getattr(frame, "binned", None)
    if binned is None:
        binned = frame.raw_mode.endswith("_bin")
    return base * (2 if binned else 1)


def solve(hint: tuple[float, float] | None = None, radius_deg: float = 10.0) -> SolveResult:
    """`hint` = (ra_h, dec_deg) approximatifs (JNow de la monture : les 22′
    de précession sont négligeables devant la tolérance de Skyshot).
    `radius_deg` est gardé pour l'appel du M8S : Skyshot cherche autour de
    la position donnée, puis sans elle."""
    t0 = time.monotonic()
    frame = guidecam.fetch_frame()
    exposure_ms = frame.exposure_us / 1000
    utc = dt.datetime.now(dt.timezone.utc)
    utc_ts = utc.timestamp() - exposure_ms / 2000
    capture_s = time.monotonic() - t0

    scale = 206.265 * pixel_um(frame) / GUIDE_FOCAL_MM   # ″/px de la trame
    fov_h = frame.data.shape[0] * scale / 3600
    t1 = time.monotonic()
    skyshot.write_fits_u16(str(WORK), skyshot.prepare_raw(frame.data),
                           {"EXPTIME": exposure_ms / 1000, "FOCALLEN": GUIDE_FOCAL_MM})
    # image réduite 2×2 : son pixel vaut deux pixels de la trame
    tries = []
    if hint is not None:
        tries.append(dict(scale_arcsec=2 * scale, ra=hint[0] * 15.0, dec=hint[1],
                          deadline_ms=DEADLINE_HINT_MS))
    tries.append(dict(scale_arcsec=2 * scale, deadline_ms=DEADLINE_SCALE_MS))
    if hint is None:
        tries.append(dict(deadline_ms=DEADLINE_BLIND_MS))
    r: dict = {}
    for kw in tries:
        r = skyshot.solve_file(str(WORK), timeout_s=kw["deadline_ms"] / 1000 + 30, **kw)
        if r.get("status") == "solved":
            break
    solve_s = time.monotonic() - t1

    res = SolveResult(solved=False, capture_s=round(capture_s, 2), solve_s=round(solve_s, 2),
                      utc=utc.isoformat(timespec="seconds"), utc_ts=round(utc_ts, 3), raw_mode=frame.raw_mode,
                      sensor=frame.sensor, exposure_ms=exposure_ms, gain=frame.gain, fov_height_deg=round(fov_h, 3),
                      scale_arcsec_px=round(scale, 3))
    if r.get("status") != "solved":
        res.message = (r.get("error") or f"non résolu ({r.get('n_stars', '?')} étoiles détectées) — "
                       + ("vérifier la focale réglée" if hint is None else "vérifier la focale, la mise au point ou la pose"))
        return res
    ra_h = float(r["ra"]) / 15
    dec = float(r["dec"])
    ra_now, dec_now = astro.j2000_to_jnow(ra_h, dec, utc)
    res.solved = True
    res.ra_j2000_h, res.dec_j2000_deg = ra_h, dec
    res.ra_jnow_h, res.dec_jnow_deg = ra_now, dec_now
    if r.get("rotation_deg") is not None:
        res.rotation_deg = float(r["rotation_deg"])
    res.scale_arcsec_px = round(float(r["scale_arcsec"]) / 2, 3)
    if r.get("fov_height_deg"):
        res.fov_height_deg = round(float(r["fov_height_deg"]), 3)
    res.message = f"résolu ({r.get('n_matches')} étoiles)"
    if frame.sensor in SENSOR_PIXEL_UM and res.scale_arcsec_px:
        # focale déduite de l'échelle mesurée : signale une focale mal réglée
        res.measured_focal_mm = round(206.265 * pixel_um(frame) / res.scale_arcsec_px, 1)
    return res


def offset_arcsec(res: SolveResult, ra_h: float, dec_deg: float) -> float:
    return astro.separation_arcsec(res.ra_jnow_h, res.dec_jnow_deg, ra_h, dec_deg)



# ------------------------------------------------- mise en station (polar.py)
def _header_wcs(header: str) -> dict:
    """WCS TAN {crval (°), crpix (1-based), cd (°/px, 2×2)} d'un en-tête FITS
    Skyshot ; SIP ignoré (champ de quelques degrés)."""
    h = skyshot._header_values(header)
    return {"crval": (float(h["CRVAL1"]), float(h["CRVAL2"])),
            "crpix": (float(h["CRPIX1"]), float(h["CRPIX2"])),
            "cd": [[float(h["CD1_1"]), float(h["CD1_2"])], [float(h["CD2_1"]), float(h["CD2_2"])]]}


def _wcs_to_jnow(wcs: dict, utc: dt.datetime) -> dict:
    """WCS J2000 → WCS des coordonnées de la date : la mise en station se
    calcule sur le pôle vrai (en 2026 le pôle J2000 en est à ≈ 9′, de l'ordre
    de la précision visée). Trois points du champ convertis, CD réajustée."""
    import math
    from polar_align import pixel_to_sky
    c1, c2 = wcs["crpix"]
    x0, y0 = c1 - 1.0, c2 - 1.0          # pixel de référence, compté depuis 0
    pts = [(x0, y0), (x0 + 200.0, y0), (x0, y0 + 200.0)]
    now = []
    for x, y in pts:
        ra, dec = pixel_to_sky(x, y, wcs)
        rh, d = astro.j2000_to_jnow(ra / 15.0, dec, utc)
        now.append((rh * 15.0, d))
    ra0, dec0 = math.radians(now[0][0]), math.radians(now[0][1])

    def std(ra, dec):   # coordonnées standard TAN autour du nouveau centre, en degrés
        a, d = math.radians(ra), math.radians(dec)
        cosc = math.sin(dec0) * math.sin(d) + math.cos(dec0) * math.cos(d) * math.cos(a - ra0)
        xi = math.cos(d) * math.sin(a - ra0) / cosc
        eta = (math.cos(dec0) * math.sin(d) - math.sin(dec0) * math.cos(d) * math.cos(a - ra0)) / cosc
        return math.degrees(xi), math.degrees(eta)
    (x1, y1), (x2, y2) = std(*now[1]), std(*now[2])
    return {"crval": now[0], "crpix": (c1, c2), "cd": [[x1 / 200.0, x2 / 200.0], [y1 / 200.0, y2 / 200.0]]}


def solve_for_polar(hint_deg: tuple[float, float] | None = None) -> dict:
    """Une trame de la caméra guide résolue pour la mise en station :
    {solved, ra, dec (JNow, °), wcs (JNow, pixels de `image`), image (gris
    8 bits, réduite 2×2), utc, n_matches, solve_s, message}. hint_deg :
    (AD, Déc) J2000 approximatifs de la pose précédente."""
    t0 = time.monotonic()
    frame = guidecam.fetch_frame()
    utc = dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=frame.exposure_us / 2e6)
    scale = 206.265 * pixel_um(frame) / GUIDE_FOCAL_MM
    mono = skyshot.prepare_raw(frame.data)
    skyshot.write_fits_u16(str(WORK), mono)
    tries = []
    if hint_deg is not None:
        tries.append(dict(scale_arcsec=2 * scale, ra=hint_deg[0], dec=hint_deg[1], deadline_ms=DEADLINE_HINT_MS))
    tries.append(dict(scale_arcsec=2 * scale, deadline_ms=DEADLINE_SCALE_MS))
    r: dict = {}
    for kw in tries:
        r = skyshot.solve_file(str(WORK), timeout_s=kw["deadline_ms"] / 1000 + 30, **kw)
        if r.get("status") == "solved" and r.get("fits_header"):
            break
    img = (mono >> 8).astype(np.uint8)
    out = {"solved": False, "image": img, "utc": utc, "solve_s": round(time.monotonic() - t0, 1),
           "n_stars": r.get("n_stars")}
    if r.get("status") != "solved" or not r.get("fits_header"):
        out["message"] = r.get("error") or (f"non résolu ({r.get('n_stars', '?')} étoiles détectées) : "
                                             "vérifier la focale, la mise au point ou la pose")
        return out
    from polar_align import pixel_to_sky
    wcs = _wcs_to_jnow(_header_wcs(r["fits_header"]), utc)
    # centre de l'image (même pixel à chaque pose : le pixel de référence du
    # WCS, lui, peut changer d'une solution à l'autre)
    ra_c, dec_c = pixel_to_sky((img.shape[1] - 1) / 2, (img.shape[0] - 1) / 2, wcs)   # pixels comptés depuis 0
    out.update(solved=True, ra=ra_c % 360.0, dec=dec_c, wcs=wcs,
               ra_j2000=float(r["ra"]), dec_j2000=float(r["dec"]),
               n_matches=r.get("n_matches"), field_deg=r.get("fov_width_deg"),
               message=f"résolu ({r.get('n_matches')} étoiles)")
    return out
