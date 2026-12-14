"""Client du service de plate solving (`native/platesolve`, socket Unix).

La trame RAW (ou la moyenne de quelques trames) est réduite en image mono
(somme 2×2 du Bayer, demi-résolution, comme dans le banc `tools/platesolve`),
débarrassée des pixels chauds par une médiane 3×3 quand le capteur est grand
(≥ 3000 px de large : une étoile y couvre plusieurs pixels réduits), étirée
linéairement du fond (médiane) aux étoiles (99,9e centile) comme sur
Rpicamera3, écrite en FITS 16 bits dans /dev/shm puis confiée au service, qui
garde l'index Skyshot ouvert. Les coordonnées pixel de la solution (WCS) sont
celles de l'image réduite : pixel natif = 2 × pixel réduit + 0,5.
"""
from __future__ import annotations

import json
import os
import socket
import time
import unicodedata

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


HOT_PIXEL_W = 3000   # largeur RAW à partir de laquelle la médiane 3×3 est sûre


def prepare_raw(raw: np.ndarray) -> np.ndarray:
    """Trame Bayer (ou moyenne de trames, réels) → image mono uint16
    demi-résolution prête à résoudre : somme 2×2, médiane 3×3 contre les
    pixels chauds sur un grand capteur, étirement linéaire fond → étoiles."""
    import cv2
    h, w = raw.shape[0] // 2 * 2, raw.shape[1] // 2 * 2
    a = np.asarray(raw[:h, :w], dtype=np.float32)
    m = a[0::2, 0::2] + a[0::2, 1::2] + a[1::2, 0::2] + a[1::2, 1::2]
    if raw.shape[1] >= HOT_PIXEL_W:
        m = cv2.medianBlur(m, 3)
    lo, hi = np.percentile(m, (50, 99.9))
    return (np.clip((m - lo) / max(float(hi - lo), 1e-6), 0, 1) * 65535).astype(np.uint16)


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
    """Trame Bayer (uint16, ou moyenne de trames) → solution. L'échelle indiquée est celle des pixels
    natifs du capteur (″/px) ; ajoute le temps de préparation et le binning."""
    t0 = time.perf_counter()
    mono = prepare_raw(raw)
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


# ------------------------------------------------------------ cartes FITS
_KEEP = ("CTYPE1", "CTYPE2", "RADESYS", "CUNIT1", "CUNIT2", "LONPOLE", "LATPOLE",
         "A_ORDER", "B_ORDER")


def _ascii(t: str) -> str:
    """Texte FITS : ASCII imprimable seulement (accents retirés)."""
    t = unicodedata.normalize("NFKD", str(t)).encode("ascii", "ignore").decode()
    return "".join(ch for ch in t if " " <= ch <= "~")


def _card(key: str, value, comment: str = "") -> str:
    if isinstance(value, str):
        v = "'" + _ascii(value).replace("'", "''")[:60].ljust(8) + "'"
        c = f"{key:<8}= {v:<20}"
    elif isinstance(value, bool):
        c = f"{key:<8}= {'T' if value else 'F':>20}"
    elif isinstance(value, int):
        c = f"{key:<8}= {value:>20}"
    else:
        c = f"{key:<8}= {value:20.12E}"
    if comment:
        c += " / " + _ascii(comment)
    return c[:80].ljust(80)


def _header_values(header: str) -> dict:
    out = {}
    for i in range(0, len(header), 80):
        c = header[i:i + 80]
        key = c[:8].strip()
        if key in ("", "END", "COMMENT", "HISTORY") or c[8:10] != "= ":
            continue
        v = c[10:].split(" /")[0].strip()
        out[key] = v.strip("'").strip() if v.startswith("'") else v
    return out


def wcs_cards(header: str, bin_: int, height: int) -> list[str]:
    """En-tête WCS du service (image réduite bin_×bin_, première ligne = haut de
    l'image) → cartes de 80 caractères pour l'image pleine résolution de
    `height` lignes écrite de bas en haut (FITS du navigateur).

    Pixel final (x, y) (0 en bas) → pixel réduit u = (x + ½)/b − ½,
    v = (H − ½ − y)/b − ½ : application linéaire M = diag(1/b, −1/b).
    CD' = CD·M ; SIP : A'_pq = A_pq·m1^(p−1)·m2^q, B'_pq = B_pq·m1^p·m2^(q−1)."""
    h = _header_values(header)
    b = float(bin_)
    m1, m2 = 1.0 / b, -1.0 / b
    cu, cv = float(h["CRPIX1"]) - 1.0, float(h["CRPIX2"]) - 1.0
    x0 = b * (cu + 0.5) - 0.5
    y0 = height - 0.5 - b * (cv + 0.5)
    cards = [_card("WCSAXES", 2, "WCS sur les deux axes de l'image")]
    for k in _KEEP[:5]:
        if k in h:
            cards.append(_card(k, h[k]))
    for k in sorted(h):
        if k.startswith("PV"):
            cards.append(_card(k, float(h[k])))
    for k in _KEEP[5:7]:
        if k in h:
            cards.append(_card(k, float(h[k])))
    cards += [
        _card("CRVAL1", float(h["CRVAL1"])),
        _card("CRVAL2", float(h["CRVAL2"])),
        _card("CRPIX1", x0 + 1.0),
        _card("CRPIX2", y0 + 1.0),
        _card("CD1_1", float(h["CD1_1"]) * m1),
        _card("CD1_2", float(h["CD1_2"]) * m2),
        _card("CD2_1", float(h["CD2_1"]) * m1),
        _card("CD2_2", float(h["CD2_2"]) * m2),
    ]
    if "A_ORDER" in h:
        cards += [_card("A_ORDER", int(h["A_ORDER"])), _card("B_ORDER", int(h["B_ORDER"]))]
        for k in sorted(h):
            if k[:2] in ("A_", "B_") and k[2:3].isdigit():
                p, q = (int(n) for n in k[2:].split("_"))
                f = m1 ** (p - 1) * m2 ** q if k[0] == "A" else m1 ** p * m2 ** (q - 1)
                cards.append(_card(k, float(h[k]) * f))
    return cards


def _sexa(v: float, hours: bool) -> str:
    if hours:
        v = (v % 360.0) / 15.0
    sign = "-" if v < 0 else ("+" if not hours else "")
    v = abs(v)
    d = int(v)
    m = int((v - d) * 60)
    s = ((v - d) * 60 - m) * 60
    if round(s, 2) >= 60:
        s, m = 0.0, m + 1
    if m >= 60:
        m, d = 0, d + 1
    return f"{sign}{d:02d} {m:02d} {s:05.2f}" if hours else f"{sign}{d:02d} {m:02d} {s:04.1f}"


def center_cards(ra: float, dec: float, solved: bool, comment: str) -> list[str]:
    """Centre du champ en cartes RA/DEC (degrés) et OBJCTRA/OBJCTDEC (texte)."""
    return [
        _card("PLTSOLVD", solved, comment),
        _card("RA", float(ra), "centre du champ [deg]"),
        _card("DEC", float(dec), "centre du champ [deg]"),
        _card("OBJCTRA", _sexa(ra, True), "centre du champ [h m s]"),
        _card("OBJCTDEC", _sexa(dec, False), "centre du champ [d m s]"),
        _card("EQUINOX", 2000.0),
    ]
