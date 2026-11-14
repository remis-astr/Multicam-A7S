"""Plate solving d'une trame de la caméra (service `minicam-platesolve`).

POST /platesolve  {"ra"?, "dec"?, "scale_arcsec"?, "deadline_ms"?, "blind"?}
  (scale_arcsec : ″ par pixel natif du capteur)
  Prend la prochaine trame RAW, la résout et renvoie centre, échelle, rotation,
  champ et WCS (pixels de l'image réduite 2×2, voir minicam.platesolve).
  Sans échelle donnée, celle de la dernière solution du même capteur et du même
  mode est réutilisée (« blind »: true pour l'ignorer) : la première résolution
  est aveugle, les suivantes ≈ 0,1 s sur l'A7S.
GET /platesolve/last  dernière solution (ou 404).
"""
from __future__ import annotations

import asyncio
import logging
import time

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from minicam import platesolve
from minicam.api.routes_capture import unpack_raw

log = logging.getLogger("minicam.api.platesolve")
router = APIRouter()
_lock = asyncio.Lock()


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
        try:
            raw, meta = await loop.run_in_executor(None, camera.capture_raw)
        except RuntimeError as e:
            return JSONResponse({"ok": False, "error": str(e)}, status_code=503)
        width, _ = camera.raw_size
        bayer = unpack_raw(raw, camera.raw_bits, width)
        key = (camera.sensor, camera.raw_mode)
        last = getattr(app.state, "platesolve_last", None)
        scale = body.scale_arcsec
        if scale is None and not body.blind and last and last["key"] == list(key):
            scale = last["native_scale_arcsec"]
        deadline = body.deadline_ms or (2000.0 if scale else 4000.0)
        exposure_us = meta.get("ExposureTime", camera.exposure_us)
        cards = {"INSTRUME": camera.sensor.upper(), "EXPTIME": exposure_us / 1e6}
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
            "total_ms": (time.perf_counter() - t0) * 1e3,
            "time": time.time(),
        })
        if r.get("status") == "solved":
            app.state.platesolve_last = {**r, "key": list(key)}
        log.info("plate solving %s en %.0f ms (indication d'échelle %s)",
                 r.get("status") or r.get("error"), r["total_ms"], scale)
        return JSONResponse(r)


@router.get("/platesolve/last")
async def last_solution(request: Request) -> JSONResponse:
    last = getattr(request.app.state, "platesolve_last", None)
    if not last:
        return JSONResponse({"ok": False, "error": "aucune solution"}, status_code=404)
    return JSONResponse(last)
