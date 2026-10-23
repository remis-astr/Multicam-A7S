"""NPU de l'A733 pour la page Live Stack : débruitage de l'empilement affiché.

    GET  /npu/stackdn                      -> {"available": bool}
    POST /npu/stackdn?w=&h=&bayer=&sigma=  corps : mosaïque empilée, float32
                                           little-endian, w×h (unités du
                                           stacker, noir retiré)
         -> correction float32 w×h à ajouter à la mosaïque ; en-tête
            X-Stackdn-Info (JSON : σ utilisés, temps CPU/NPU en ms).

sigma = bruit temporel de l'empilement pour les 4 cases de la cellule Bayer
(y, x) = 00, 01, 10, 11 (σ d'une pose / √N, mesuré par l'empileur du
navigateur, voir minicam/stackdn.py) ; absent, il est estimé sur l'image (un
peu trop fort quand le bruit fixe domine).
"""
from __future__ import annotations

import asyncio
import json
import logging
import threading
from pathlib import Path

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

log = logging.getLogger("minicam.api.npu")
router = APIRouter()

STACKDN_MODEL = Path(__file__).resolve().parents[3] / "npu" / "stackdn.nb"
_dn = None
_dn_lock = threading.Lock()


def _denoiser():
    global _dn
    with _dn_lock:
        if _dn is None:
            from minicam.stackdn import StackDenoiser
            _dn = StackDenoiser(str(STACKDN_MODEL))
            log.info("débruiteur d'empilement chargé (%s)", STACKDN_MODEL)
        return _dn


@router.get("/npu/stackdn")
async def stackdn_status() -> dict:
    return {"available": STACKDN_MODEL.exists()}


@router.post("/npu/stackdn")
async def stackdn(request: Request, w: int, h: int, bayer: str = "RGGB", sigma: str = "") -> Response:
    from minicam.stackdn import ORDER
    if not STACKDN_MODEL.exists():
        raise HTTPException(503, "modèle stackdn.nb absent")
    if bayer not in ORDER or w < 16 or h < 16:
        raise HTTPException(400, f"paramètres invalides : {w}×{h} {bayer}")
    body = await request.body()
    if len(body) != 4 * w * h:
        raise HTTPException(400, f"{len(body)} octets reçus, {4 * w * h} attendus")
    s = None
    if sigma:
        s = np.array([float(v) for v in sigma.split(",")], np.float32)
        if s.shape != (4,) or not np.all(s > 0):
            raise HTTPException(400, f"sigma invalide : {sigma}")
        s = s[ORDER[bayer]]                     # cases de la cellule -> plans R, G1, G2, B
    mos = np.frombuffer(body, "<f4").reshape(h, w)

    def work():
        return _denoiser().mosaic_correction(mos, bayer, s)

    try:
        delta, info = await asyncio.to_thread(work)
    except Exception as e:                      # NPU indisponible, modèle illisible…
        log.exception("débruitage d'empilement")
        raise HTTPException(500, f"débruitage : {e}") from e
    return Response(content=delta.astype("<f4").tobytes(), media_type="application/octet-stream",
                    headers={"X-Stackdn-Info": json.dumps(info)})
