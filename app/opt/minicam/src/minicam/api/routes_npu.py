"""NPU de l'A733 pour la page Live Stack : débruitage de l'empilement affiché.

    GET  /npu/stackdn                      -> {"available": bool, "starless": bool, "gradient": bool, "coma": bool, "clean": bool}
    POST /npu/stackdn?w=&h=&bayer=&sigma=&denoise=1&starless=0&gradient=0&coma=0&clean=0
                                           corps : mosaïque empilée, float32
                                           little-endian, w×h (unités du
                                           stacker, noir retiré)
         -> correction float32 w×h à ajouter à la mosaïque ; en-tête
            X-Stackdn-Info (JSON : σ utilisés, temps CPU/NPU en ms).

starless=1 : retrait des étoiles (minicam/starless.py, modèle starnet.nb)
avant le débruitage (denoise=0 : retrait seul) ; une seule correction
renvoyée pour les deux, suivie de la couche d'étoiles (mosaïque w×h float32,
image avant retrait − image sans étoiles, linéaire) pour la recomposition
dans la page (corps de 2×4×w×h octets, en-tête X-Stackdn-Layers: stars).

clean=1 (avec starless=1) : nettoyage des résidus d'étoiles de l'image sans
étoiles (minicam/residue.py, CPU) : creux, liserés, restes de halo aux
positions des étoiles, pixels chauds isolés ; avant la couche d'étoiles, qui
reste exacte (empilement − image nettoyée).

coma=0…1 (avec starless=1) : correction de la coma et des autres
déformations des étoiles qui varient dans le champ (minicam/coma.py, CPU),
sur la couche d'étoiles seule : chaque zone ramenée à la PSF ronde de la
zone la plus nette ; la force mélange le résultat à la couche d'origine.

gradient=1 : retrait du gradient (minicam/gradient.py, modèle gradnet.onnx,
calculé sur le CPU), en premier, avant les étoiles et le débruitage.

    GET  /npu/luckydn                      -> {"available": bool, "sharp": bool}
    POST /npu/luckydn?w=&h=&sharp=0        corps : empilement RVB du Lucky Stack,
                                           float32 little-endian, h×w×3
         -> correction du débruitage float32 h×w×3 (minicam/luckydn.py) ;
            sharp=1 : suivie de la correction de netteté de l'image débruitée
            (luckysharp.nb) ; gen=1 : correction des détails inventés
            (luckysharp_gen.nb) ; couches renvoyées à la suite, dans l'ordre
            de l'en-tête X-Luckydn-Layers (« sharp,gen »), dosées par la
            page ; en-tête X-Luckydn-Info (temps NPU en ms).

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
STARNET_MODEL = Path(__file__).resolve().parents[3] / "npu" / "starnet.nb"
GRADNET_MODEL = Path(__file__).resolve().parents[3] / "npu" / "gradnet.onnx"
LUCKYDN_MODEL = Path(__file__).resolve().parents[3] / "npu" / "luckydn.nb"
LUCKYSHARP_MODEL = Path(__file__).resolve().parents[3] / "npu" / "luckysharp.nb"
LUCKYGEN_MODEL = Path(__file__).resolve().parents[3] / "npu" / "luckysharp_gen.nb"
_dn = None
_ld = None
_sl = None
_gr = None
_dn_lock = threading.Lock()


def _denoiser():
    global _dn
    with _dn_lock:
        if _dn is None:
            from minicam.stackdn import StackDenoiser
            _dn = StackDenoiser(str(STACKDN_MODEL))
            log.info("débruiteur d'empilement chargé (%s)", STACKDN_MODEL)
        return _dn


def _remover():
    global _sl
    with _dn_lock:
        if _sl is None:
            from minicam.starless import StarRemover
            _sl = StarRemover(str(STARNET_MODEL))
            log.info("retrait des étoiles chargé (%s)", STARNET_MODEL)
        return _sl


def _gradient():
    global _gr
    with _dn_lock:
        if _gr is None:
            from minicam.gradient import GradientRemover
            _gr = GradientRemover(str(GRADNET_MODEL))
            log.info("retrait du gradient chargé (%s)", GRADNET_MODEL)
        return _gr


def _lucky():
    global _ld
    with _dn_lock:
        if _ld is None:
            from minicam.luckydn import LuckyDenoiser
            opt = lambda p: str(p) if p.exists() else None   # noqa: E731
            _ld = LuckyDenoiser(str(LUCKYDN_MODEL), opt(LUCKYSHARP_MODEL), opt(LUCKYGEN_MODEL))
            log.info("débruiteur Lucky chargé (%s)", LUCKYDN_MODEL)
        return _ld


@router.get("/npu/luckydn")
async def luckydn_status() -> dict:
    ok = LUCKYDN_MODEL.exists()
    return {"available": ok, "sharp": ok and LUCKYSHARP_MODEL.exists(), "gen": ok and LUCKYGEN_MODEL.exists()}


@router.post("/npu/luckydn")
async def luckydn(request: Request, w: int, h: int, sharp: int = 0, gen: int = 0) -> Response:
    if not LUCKYDN_MODEL.exists():
        raise HTTPException(503, "modèle luckydn.nb absent")
    body = await request.body()
    if len(body) != 12 * w * h:
        raise HTTPException(400, f"corps de {len(body)} octets, {12 * w * h} attendus (h×w×3 float32)")
    rgb = np.frombuffer(body, "<f4").reshape(h, w, 3)
    try:
        want = [k for k, on in (("sharp", sharp), ("gen", gen)) if on]
        delta, layers, info = await asyncio.to_thread(lambda: _lucky().process(rgb, want))
    except Exception as e:                       # noqa: BLE001
        log.exception("débruitage Lucky")
        raise HTTPException(500, str(e)) from e
    headers = {"X-Luckydn-Info": json.dumps(info)}
    content = delta.astype("<f4").tobytes()
    for v in layers.values():
        content += v.astype("<f4").tobytes()
    if layers:
        headers["X-Luckydn-Layers"] = ",".join(layers)
    return Response(content=content, media_type="application/octet-stream", headers=headers)


@router.get("/npu/stackdn")
async def stackdn_status() -> dict:
    return {"available": STACKDN_MODEL.exists(), "starless": STARNET_MODEL.exists(),
            "gradient": GRADNET_MODEL.exists(), "coma": True, "clean": True}


@router.post("/npu/stackdn")
async def stackdn(request: Request, w: int, h: int, bayer: str = "RGGB", sigma: str = "",
                  denoise: int = 1, starless: int = 0, gradient: int = 0, coma: float = 0.0,
                  clean: int = 0) -> Response:
    from minicam.stackdn import ORDER, to_mosaic, to_planes
    if denoise and not STACKDN_MODEL.exists():
        raise HTTPException(503, "modèle stackdn.nb absent")
    if starless and not STARNET_MODEL.exists():
        raise HTTPException(503, "modèle starnet.nb absent")
    if gradient and not GRADNET_MODEL.exists():
        raise HTTPException(503, "modèle gradnet.onnx absent")
    if not (denoise or starless or gradient):
        raise HTTPException(400, "rien à faire (denoise=0, starless=0, gradient=0)")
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
        m = mos[:h // 2 * 2, :w // 2 * 2]
        p0 = to_planes(m, bayer)
        p, info = p0, {}
        if gradient:
            p, i = _gradient().remove(p)
            info["gradient"] = i
        stars = None
        if starless:
            q, i = _remover().remove(p, s)
            info["starless"] = i
            if clean:
                from minicam.residue import clean_residues
                from minicam.stackdn import noise_sigma
                q, info["clean"] = clean_residues(q, p - q, noise_sigma(p) if s is None else s)
            layer = p - q
            if coma > 0:
                from minicam.coma import ComaCorrector
                from minicam.stackdn import noise_sigma
                layer, info["coma"] = ComaCorrector().correct(layer, noise_sigma(p) if s is None else s,
                                                              min(float(coma), 1.0), cells=ORDER[bayer])
            stars = np.zeros_like(mos, dtype=np.float32)
            stars[:m.shape[0], :m.shape[1]] = to_mosaic(layer, bayer)
            p = q
        if denoise:
            p, i = _denoiser().denoise(p, s)
            info.update(i)
        delta = np.zeros_like(mos, dtype=np.float32)
        delta[:m.shape[0], :m.shape[1]] = to_mosaic(p - p0, bayer)
        return delta, stars, info

    try:
        delta, stars, info = await asyncio.to_thread(work)
    except Exception as e:                      # NPU indisponible, modèle illisible…
        log.exception("débruitage d'empilement")
        raise HTTPException(500, f"débruitage : {e}") from e
    headers = {"X-Stackdn-Info": json.dumps(info)}
    content = delta.astype("<f4").tobytes()
    if stars is not None:
        content += stars.astype("<f4").tobytes()
        headers["X-Stackdn-Layers"] = "stars"
    return Response(content=content, media_type="application/octet-stream", headers=headers)
