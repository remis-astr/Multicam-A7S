"""
Récupération des trames de guidage.

Sur le M8S, la caméra était une autre carte (Minicam, lien USB) ; sur une
Multicam A7S en rôle guidage, c'est la caméra de cette carte : le service
minicam-api livre le RAW *packé* sur GET /guide/frame (routes_guide.py) en
boucle locale, et le guideur le dépaquette ici, dans son propre processus.
MINICAM_GUIDE_CAMERA_URL permet de viser une autre carte.
"""
from __future__ import annotations

import os
import time
import urllib.request
from dataclasses import dataclass

import numpy as np

ALLSKY_URL = os.environ.get("MINICAM_GUIDE_CAMERA_URL", "http://127.0.0.1:8000")


@dataclass
class RawFrame:
    data: np.ndarray        # uint16 (H, W), valeurs brutes sur `bits` bits
    bits: int
    bayer: str              # motif de Bayer réel (ex. "BGGR")
    raw_mode: str
    sensor: str
    exposure_us: int
    gain: float
    sensor_ts_ns: int
    wall_time: float        # horloge d'allsky au moment de l'envoi
    fetch_s: float          # durée totale de la requête vue du M8S
    binned: bool | None = None   # binning 2×2 matériel annoncé par allsky (X-Binned)


def unpack(buf: bytes, width: int, height: int, stride: int, bits: int) -> np.ndarray:
    rows = np.frombuffer(buf, dtype=np.uint8).reshape(height, stride)
    if bits == 12:
        tight = rows[:, : width // 2 * 3].astype(np.uint16)
        out = np.empty((height, width), dtype=np.uint16)
        out[:, 0::2] = (tight[:, 0::3] << 4) | (tight[:, 2::3] & 0x0F)
        out[:, 1::2] = (tight[:, 1::3] << 4) | (tight[:, 2::3] >> 4)
        return out
    if bits == 10:
        tight = rows[:, : width // 4 * 5].astype(np.uint16)
        lsb = tight[:, 4::5]
        out = np.empty((height, width), dtype=np.uint16)
        for k in range(4):
            out[:, k::4] = (tight[:, k::5] << 2) | ((lsb >> (2 * k)) & 0x03)
        return out
    raise ValueError(f"profondeur RAW non supportée: {bits} bits")


def fetch_frame(base_url: str = ALLSKY_URL, timeout: float = 30.0) -> RawFrame:
    """Trame courante, avec la pose et le gain réglés par l'utilisateur sur
    la page d'allsky : le M8S ne modifie jamais ces réglages."""
    t0 = time.monotonic()
    with urllib.request.urlopen(f"{base_url}/guide/frame", timeout=timeout) as r:
        h = r.headers
        buf = r.read()
    fetch_s = time.monotonic() - t0
    width, height = int(h["X-Width"]), int(h["X-Height"])
    stride, bits = int(h["X-Stride"]), int(h["X-Bits"])
    if len(buf) != stride * height:
        raise ValueError(f"trame tronquée: {len(buf)} octets, attendu {stride * height}")
    if h.get("X-Format") == "u16le":    # Multicam A7S : déjà dépaquetée
        data = np.frombuffer(buf, dtype="<u2").reshape(height, stride // 2)[:, :width]
    else:                               # Minicam (Pi) : RAW packé de picamera2
        data = unpack(buf, width, height, stride, bits)
    return RawFrame(
        data=data,
        bits=bits,
        bayer=h["X-Bayer"],
        raw_mode=h["X-Raw-Mode"],
        sensor=h["X-Sensor"],
        exposure_us=int(h["X-Exposure-Us"]),
        gain=float(h["X-Gain"]),
        sensor_ts_ns=int(h["X-Sensor-Timestamp-Ns"]),
        wall_time=float(h["X-Wall-Time"]),
        fetch_s=fetch_s,
        binned=(h["X-Binned"] == "1") if "X-Binned" in h else None,
    )

