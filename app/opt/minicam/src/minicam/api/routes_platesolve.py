"""Plate solving d'une trame de la caméra (service `minicam-platesolve`).

POST /platesolve  {"ra"?, "dec"?, "scale_arcsec"?, "deadline_ms"?, "blind"?}
  (scale_arcsec : ″ par pixel natif du capteur)
  Prend les prochaines trames RAW (≈ 2 s de pose en tout, 10 au plus, comme
  sur Rpicamera3 : en pose courte une trame seule montre trop peu d'étoiles),
  les moyenne, résout et renvoie centre, échelle, rotation, champ et WCS
  (pixels de l'image réduite 2×2, voir minicam.platesolve).
  Sans échelle donnée, celle de la dernière solution du même capteur et du même
  mode est réutilisée (« blind »: true pour l'ignorer) : la première résolution
  est aveugle, les suivantes ≈ 0,1 s sur l'A7S. La dernière solution est gardée
  sur le disque (LAST_FILE) : l'échelle sert encore après un redémarrage.
GET /platesolve/last  dernière solution (ou 404).
POST /platesolve/image?width&height&bin&full_height[&target][&framing=0]
  corps : luminance de l'empilement réduite bin×bin, uint16 petit-boutiste, première
  ligne = haut de l'image. Résout l'image et renvoie les cartes FITS (80 caractères)
  du FITS pleine résolution écrit de bas en haut par le navigateur : WCS complet
  (CRVAL, CRPIX, CD, SIP) et centre (RA, DEC, OBJCTRA, OBJCTDEC). Non résolue :
  centre de la dernière solution du cadrage (PLTSOLVD = F), sinon aucune carte ;
  framing=0 (empilement de fichiers) : ni indication ni repli sur le cadrage.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from minicam import platesolve
from minicam.api.routes_capture import unpack_raw

log = logging.getLogger("minicam.api.platesolve")
router = APIRouter()
_lock = asyncio.Lock()

LAST_FILE = Path("/var/lib/minicam/platesolve_last.json")
AVG_EXPOSURE_S = 2.0     # pose totale moyennée pour une résolution
AVG_MAX_FRAMES = 10


def _get_last(app) -> dict | None:
    """Dernière solution ; à la première demande après un démarrage, relue sur le disque."""
    if not hasattr(app.state, "platesolve_last"):
        last = None
        try:
            last = json.loads(LAST_FILE.read_text())
        except FileNotFoundError:
            pass
        except (OSError, ValueError):
            log.exception("dernière solution illisible (%s)", LAST_FILE)
        app.state.platesolve_last = last
    return app.state.platesolve_last


def _set_last(app, last: dict) -> None:
    app.state.platesolve_last = last
    try:
        LAST_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = LAST_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(last))
        tmp.replace(LAST_FILE)
    except OSError:
        log.exception("dernière solution non enregistrée (%s)", LAST_FILE)


class _SolveRequest(BaseModel):
    ra: float | None = None
    dec: float | None = None
    scale_arcsec: float | None = None
    deadline_ms: float | None = None
    blind: bool = False


@router.post("/platesolve")
async def solve_frame(request: Request, body: _SolveRequest | None = None) -> JSONResponse:
    app = request.app
    body = body or _SolveRequest()
    if app.state.indi_mode:
        return JSONResponse({"ok": False, "error": "mode INDI actif"}, status_code=409)
    if _lock.locked():
        return JSONResponse({"ok": False, "error": "plate solving déjà en cours"}, status_code=409)
    async with _lock:
        t0 = time.perf_counter()
        camera = app.state.camera
        loop = asyncio.get_running_loop()
        width, _ = camera.raw_size
        n = max(1, min(AVG_MAX_FRAMES, math.ceil(AVG_EXPOSURE_S / max(1e-4, camera.exposure_us / 1e6))))

        def grab() -> tuple[np.ndarray, dict]:
            acc, meta = None, {}
            for _ in range(n):
                raw, meta = camera.capture_raw()
                b = unpack_raw(raw, camera.raw_bits, width).astype(np.float32)
                if acc is not None and b.shape != acc.shape:   # mode changé en route
                    acc = None
                acc = b if acc is None else acc + b
            return acc / n, meta
        try:
            bayer, meta = await loop.run_in_executor(None, grab)
        except RuntimeError as e:
            return JSONResponse({"ok": False, "error": str(e)}, status_code=503)
        key = (camera.sensor, camera.raw_mode)
        last = _get_last(app)
        scale = body.scale_arcsec
        if scale is None and not body.blind and last and last["key"] == list(key):
            scale = last["native_scale_arcsec"]
        deadline = body.deadline_ms or (2000.0 if scale else 4000.0)
        exposure_us = meta.get("ExposureTime", camera.exposure_us)
        cards = {"INSTRUME": camera.sensor.upper(), "EXPTIME": exposure_us / 1e6, "NCOMBINE": n}
        try:
            r = await loop.run_in_executor(None, lambda: platesolve.solve_raw(
                bayer, cards=cards, native_scale_arcsec=scale, ra=body.ra, dec=body.dec,
                deadline_ms=deadline))
        except platesolve.SolverUnavailable as e:
            return JSONResponse({"ok": False, "error": str(e)}, status_code=503)
        r.update({
            "sensor": camera.sensor,
            "raw_mode": camera.raw_mode,
            "exposure_us": exposure_us,
            "scale_hint_arcsec": scale,
            "frames": n,
            "total_ms": (time.perf_counter() - t0) * 1e3,
            "time": time.time(),
        })
        if r.get("status") == "solved":
            await loop.run_in_executor(None, _set_last, app, {**r, "key": list(key)})
        log.info("plate solving %s en %.0f ms (indication d'échelle %s)",
                 r.get("status") or r.get("error"), r["total_ms"], scale)
        return JSONResponse(r)


@router.get("/platesolve/last")
async def last_solution(request: Request) -> JSONResponse:
    last = _get_last(request.app)
    if not last:
        return JSONResponse({"ok": False, "error": "aucune solution"}, status_code=404)
    return JSONResponse(last)


STACK_PATH = "/dev/shm/minicam-platesolve-stack.fits"
FRAMING_MAX_AGE_S = 12 * 3600


@router.post("/platesolve/image")
async def solve_image(request: Request, width: int, height: int, full_height: int,
                      bin: int = 2, target: str | None = None,
                      framing: bool = True) -> JSONResponse:
    app = request.app
    if not (16 <= width <= 8192 and 16 <= height <= 8192 and bin in (1, 2, 4)
            and height * bin <= full_height + bin and full_height <= 16384):
        return JSONResponse({"ok": False, "error": "dimensions invalides"}, status_code=400)
    data = await request.body()
    if len(data) != width * height * 2:
        return JSONResponse({"ok": False, "error": "taille du corps incorrecte"}, status_code=400)
    img = np.frombuffer(data, "<u2").reshape(height, width)
    last = _get_last(app)
    if not framing or (last and time.time() - last.get("time", 0) > FRAMING_MAX_AGE_S):
        last = None   # empilement de fichiers, ou cadrage trop ancien
    loop = asyncio.get_running_loop()
    t0 = time.perf_counter()
    cards: list[str] = []
    out = {"ok": True, "solved": False, "source": None}
    async with _lock:
        def run() -> dict:
            platesolve.write_fits_u16(STACK_PATH, img)
            r = {}
            if last:
                # pixel de l'empilement = pixel natif (dématriçage pleine résolution)
                r = platesolve.solve_file(STACK_PATH, scale_arcsec=last["native_scale_arcsec"] * bin,
                                          ra=last["ra"], dec=last["dec"], deadline_ms=3000)
            if r.get("status") != "solved":
                r = platesolve.solve_file(STACK_PATH, deadline_ms=5000)
            return r
        try:
            r = await loop.run_in_executor(None, run)
        except platesolve.SolverUnavailable as e:
            r = {"ok": False, "error": str(e)}
    if r.get("status") == "solved" and r.get("fits_header"):
        cards = platesolve.center_cards(r["ra"], r["dec"], True, "plate solving de l'image empilee")
        cards += platesolve.wcs_cards(r["fits_header"], bin, full_height)
        out.update(solved=True, source="stack", ra=r["ra"], dec=r["dec"],
                   scale_arcsec=r["scale_arcsec"] / bin, rotation_deg=r.get("rotation_deg"))
    elif last:
        cards = platesolve.center_cards(last["ra"], last["dec"], False,
                                        "centre du cadrage (Live Stack), approximatif")
        out.update(source="framing", ra=last["ra"], dec=last["dec"])
    if target and cards:
        cards.insert(0, platesolve._card("OBJECT", target, "cible choisie"))
    out.update(cards=cards, error=r.get("error"), n_stars=r.get("n_stars"),
               total_ms=(time.perf_counter() - t0) * 1e3)
    log.info("plate solving de l'empilement : %s (%s) en %.0f ms",
             out["source"] or "aucune coordonnée", r.get("status") or r.get("error"), out["total_ms"])
    return JSONResponse(out)
