"""Client du service de plate solving (`native/platesolve`, socket Unix).

La trame RAW est réduite en image mono (somme 2×2 du Bayer, demi-résolution,
comme dans le banc `tools/platesolve`), écrite en FITS 16 bits dans /dev/shm
puis confiée au service, qui garde l'index Skyshot ouvert. Les coordonnées
pixel de la solution (WCS) sont celles de l'image réduite : pixel natif =
2 × pixel réduit + 0,5.
"""
from __future__ import annotations

import json
import os
import socket
import time

import numpy as np

SOCKET = os.environ.get("MINICAM_PLATESOLVE_SOCKET", "/run/minicam-platesolve/solve.sock")
SHM_PATH = "/dev/shm/minicam-platesolve.fits"
BIN = 2


class SolverUnavailable(RuntimeError):
    """Service absent (socket introuvable) ou réponse illisible."""


def bayer_to_mono(raw: np.ndarray) -> np.ndarray:
    """Somme 2×2 d'une trame Bayer uint16 → image mono uint16 demi-résolution."""
    h, w = raw.shape[0] // 2 * 2, raw.shape[1] // 2 * 2
    a = raw[:h, :w].astype(np.uint32)
    s = a[0::2, 0::2] + a[0::2, 1::2] + a[1::2, 0::2] + a[1::2, 1::2]
    return np.minimum(s, 65535).astype(np.uint16)


def write_fits_u16(path: str, img: np.ndarray, cards: dict | None = None) -> None:
    """FITS minimal 16 bits non signé (BZERO 32768), écrit d'un bloc puis renommé."""
    h, w = img.shape
    head = {"SIMPLE": "T", "BITPIX": 16, "NAXIS": 2, "NAXIS1": w, "NAXIS2": h,
            "BZERO": 32768, "BSCALE": 1}
    head.update(cards or {})
    lines = []
    for k, v in head.items():
        if isinstance(v, str) and v != "T":   # chaîne : commence colonne 11
            card = f"{k:<8}= '{v.replace(chr(39), chr(39) * 2):<8}'"
        else:                                  # logique, entier, réel : cadré colonne 30
            card = f"{k:<8}= {v if v == 'T' else repr(v):>20}"
        lines.append(card[:80].ljust(80))
    lines.append("END".ljust(80))
    hdr = "".join(lines).encode("ascii")
    hdr += b" " * (-len(hdr) % 2880)
    data = (img.astype(np.int32) - 32768).astype(">i2").tobytes()
    data += b"\0" * (-len(data) % 2880)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(hdr)
        f.write(data)
    os.replace(tmp, path)


def solve_file(path: str, *, scale_arcsec: float | None = None, ra: float | None = None,
               dec: float | None = None, deadline_ms: float | None = None,
               timeout_s: float = 30.0, wide: bool = False) -> dict:
    """Envoie une requête au service et renvoie sa réponse (dict). wide : champ
    fisheye/allsky (projections ARC et panoramiques, en-tête FITS renvoyé)."""
    req = {"image": path}
    if wide:
        req["wide"] = True
    for k, v in (("scale_arcsec", scale_arcsec), ("ra", ra), ("dec", dec),
                 ("deadline_ms", deadline_ms)):
        if v is not None:
            req[k] = float(v)
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            # premier appel : systemd démarre le service et il ouvre l'index (~0,5 s à froid)
            s.settimeout(timeout_s)
            s.connect(SOCKET)
            s.sendall((json.dumps(req) + "\n").encode())
            buf = b""
            while not buf.endswith(b"\n"):
                chunk = s.recv(65536)
                if not chunk:
                    break
                buf += chunk
    except (FileNotFoundError, ConnectionRefusedError) as e:
        raise SolverUnavailable(f"service de plate solving absent ({SOCKET})") from e
    except OSError as e:
        raise SolverUnavailable(f"service de plate solving : {e}") from e
    try:
        return json.loads(buf)
    except json.JSONDecodeError as e:
        raise SolverUnavailable("réponse illisible du service de plate solving") from e


def solve_raw(raw: np.ndarray, *, cards: dict | None = None,
              native_scale_arcsec: float | None = None, **hints) -> dict:
    """Trame Bayer uint16 → solution. L'échelle indiquée est celle des pixels
    natifs du capteur (″/px) ; ajoute le temps de préparation et le binning."""
    t0 = time.perf_counter()
    mono = bayer_to_mono(raw)
    write_fits_u16(SHM_PATH, mono, cards)
    prep_ms = (time.perf_counter() - t0) * 1e3
    if native_scale_arcsec:
        hints["scale_arcsec"] = native_scale_arcsec * BIN
    r = solve_file(SHM_PATH, **hints)
    r["prep_ms"] = prep_ms
    r["binning"] = BIN
    if r.get("status") == "solved":
        r["native_scale_arcsec"] = r["scale_arcsec"] / BIN
    return r
