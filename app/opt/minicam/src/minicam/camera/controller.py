from __future__ import annotations

import ctypes
import logging
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from minicam.config import load_config, read_state, write_state
from minicam.camera.request import FrameRequest
from minicam.camera.sensors import (HCG_CTRL, HDR_EXP_MIN_LINES, HDR_GAIN_MAX, SENSOR_PROFILES, WDR_CTRL,
                                    RawMode, bits_from_format, flipped_bayer, get_sensor_profile, hdr_linear_lut)
from minicam.camera.v4l2cam import (V4L2_CID_EXPOSURE, V4L2_CID_GAIN, Frame, V4L2Camera, find_sensor,
                                    set_subdev_ctrl)

log = logging.getLogger(__name__)

TONE_CURVES = ("gamma", "asinh")
SKY_LEVEL = 0.10     # courbe asinh : niveau du fond du ciel dans l'image (0..1), par défaut
SKY_LEVEL_RANGE = (0.05, 0.30)   # bornes du réglage « Fond »
SKY_PCT = 20.0       # courbe asinh : percentile de l'image pris pour le fond, par défaut
SKY_PCT_RANGE = (5.0, 50.0)      # bornes du réglage « Noir » (50 = médiane)
SKY_EMA = 0.15       # lissage du fond et du bruit mesurés d'une pose à l'autre


def _asinh_k(ped: float, level: float) -> float:
    """k tel que asinh(k·ped) / asinh(k) = level (fond posé à `level`)."""
    lo, hi = 1e-1, 1e8
    for _ in range(60):
        mid = (lo * hi) ** 0.5
        if np.arcsinh(mid * ped) / np.arcsinh(mid) < level:
            lo = mid
        else:
            hi = mid
    return (lo * hi) ** 0.5

# Cubie A7S : capture V4L2 directe (VIN Allwinner), sans libcamera ni ISP.
# Même interface publique que la version picamera2 de Multicam ; le RAW est
# livré en uint16 non empaqueté (0..2**bits-1), et le flux couleur "main" est
# calculé en logiciel à partir du RAW (_develop).

# Ligne nominale de l'IMX327 (HMAX 4400 à 148,5 MHz) : unité de
# V4L2_CID_EXPOSURE en Q4 (16 = une ligne) pour TOUS les drivers de l'A7S
# (drivers/imx327, starvis2, imx477), qui la convertissent en lignes de leur
# capteur.
_LINE_US = 4400 / 148.5

# Images à attendre après un changement de pose/gain avant qu'une capture
# reflète les nouveaux réglages : le capteur les prend à la frontière d'image
# suivante (REGHOLD), l'image en cours de lecture garde les anciens.
_SETTLE_FRAMES = 2

# Changement de pose ou de gain pendant une pose longue : redémarrer le flux
# (STREAMOFF coupe la pose en cours sur l'A7S) coûte ≈ _RESTART_S + 3 poses
# nouvelles (la 1re image d'un flux arrive après 2 poses et sa pose est
# incomplète : écartée), écrire à chaud coûte le reste de la pose en cours +
# 2 poses nouvelles. On redémarre si ce reste dépasse _RESTART_S + une pose
# nouvelle. IMX678, 30/10 : de 10 s à 100 ms, 8,2 s -> 1,75 s.
_RESTART_S = 1.5

# Rendu demi-résolution de l'aperçu en Halide (native/, compilé sur la carte
# par native/build.sh) : ~10x plus rapide que la version numpy, qui reste le
# repli si la bibliothèque manque.
_DEVELOP_LIB = Path(__file__).resolve().parents[3] / "native" / "libdevelop.so"
_u16p = ctypes.POINTER(ctypes.c_uint16)
_u8p = ctypes.POINTER(ctypes.c_uint8)


def _load_develop() -> Any:
    try:
        lib = ctypes.CDLL(str(_DEVELOP_LIB))
    except OSError:
        log.warning("%s absente : aperçu rendu en numpy (plus lent)", _DEVELOP_LIB)
        return None
    fn = lib.develop_half_run
    fn.argtypes = [_u16p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                   _u8p, _u8p, _u8p, ctypes.c_int, ctypes.c_int, _u8p]
    fn.restype = ctypes.c_int
    return fn


_develop_half_run: Any = None
_develop_loaded = False

# OpenCV nomme ses codes Bayer d'après la 2e ligne du motif (voir
# routes_capture._CV2_BAYER_CODE) ; ici en sortie BGR.
_CV2_BAYER_BGR = {
    "RGGB": cv2.COLOR_BayerBG2BGR,
    "BGGR": cv2.COLOR_BayerRG2BGR,
    "GRBG": cv2.COLOR_BayerGB2BGR,
    "GBRG": cv2.COLOR_BayerGR2BGR,
}


class CameraController:
    def __init__(self) -> None:
        cfg = load_config()
        state = read_state()
        self.sensor: str = cfg["camera"].get("sensor", "imx327")
        # A7S : le capteur est celui dont le driver est chargé (overlay actif)
        detected = find_sensor(SENSOR_PROFILES)
        if detected and detected != self.sensor:
            log.info("Capteur détecté : %s (config : %s)", detected, self.sensor)
            self.sensor = detected
        try:
            self.profile = get_sensor_profile(self.sensor)
        except ValueError:
            log.error("Capteur inconnu %r en config — repli sur imx327", self.sensor)
            self.sensor = "imx327"
            self.profile = get_sensor_profile(self.sensor)
        # ClearHDR (profile.clear_hdr) : RAW12 compressé par le capteur,
        # linéarisé ici en 16 bits (hdr_linear_lut) dès la capture
        self.hdr: bool = bool(state.get("hdr", False)) and self.profile.clear_hdr
        self._orientation: int | None = self._read_orientation()
        self.gain: float = min(state.get("gain", cfg["camera"]["default_gain"]), self.gain_max)
        self.exposure_us: int = int(state.get("exposure_us", cfg["camera"]["default_exposure_ms"] * 1000))
        self.raw_mode: str = state.get("raw_mode", self.profile.raw_modes[0].name)
        if self.raw_mode not in {m.name for m in self.profile.raw_modes}:
            self.raw_mode = self.profile.raw_modes[0].name
        self.wb_red: float = state.get("wb_red", 1.0)
        self.wb_blue: float = state.get("wb_blue", 1.0)
        # Balance des blancs automatique (gray world sur le RAW, _auto_wb) :
        # sans ISP ni matrice couleur, le RAW brut tire franchement vers le vert.
        self.wb_auto: bool = bool(state.get("wb_auto", True))
        self.contrast: float = float(state.get("contrast", 1.0))
        self.sharpness: float = float(state.get("sharpness", 1.0))
        self.saturation: float = float(state.get("saturation", 1.0))
        self.brightness: float = float(state.get("brightness", 0.0))
        self.noise_reduction: int = int(state.get("noise_reduction", 1))
        # Courbe de la table RAW -> 8 bits : "gamma" (2,2, historique) ou
        # "asinh" (étirement de nuit : noir de chaque canal posé sur le fond
        # du ciel, mesuré à chaque pose et lissé, fond posé à SKY_LEVEL ;
        # même coût, une table par canal). Les JPEG/PNG d'une nuit en
        # « asinh » sont déjà étirés : le montage ne les réétire pas.
        self.tone_curve: str = state.get("tone_curve", "gamma")
        if self.tone_curve not in TONE_CURVES:
            self.tone_curve = "gamma"
        self.sky_level: float = min(SKY_LEVEL_RANGE[1], max(SKY_LEVEL_RANGE[0], float(state.get("sky_level", SKY_LEVEL))))
        self.sky_pct: float = min(SKY_PCT_RANGE[1], max(SKY_PCT_RANGE[0], float(state.get("sky_pct", SKY_PCT))))
        self._sky: "np.ndarray | None" = None     # fond R, G, B (ADU, noir retiré)
        self._sky_last: "np.ndarray | None" = None  # médiane R, G, B de la dernière pose, non lissée
        self._sky_sigma: float | None = None      # bruit du fond (ADU, plan G)
        # Fenêtre du capteur (profile.zone) : décalage depuis la position
        # centrée du mode, pixels natifs de l'image, déplacé pendant le flux ;
        # taille du mode "zone" (fenêtre libre).
        self.crop_offset: tuple[int, int] = tuple(state.get("crop_offset", (0, 0)))
        self.zone_size: tuple[int, int] = tuple(state.get("zone_size", (1024, 768)))
        self._lock = threading.Lock()
        self._cam: V4L2Camera | None = None
        self._thread: threading.Thread | None = None
        self._running = False
        # Dernière image reçue + attente des suivantes (capture_*)
        self._cond = threading.Condition()
        self._frame: Frame | None = None
        # Captures en attente d'une image : le fil de capture ne copie une
        # image que si quelqu'un l'attend (ou si une fonction de rappel est
        # inscrite) — voir V4L2Camera.read(copy=).
        self._waiters = 0
        # Réglages effectivement sur le capteur à partir de l'image _settle_seq
        self._settle_seq = 0
        # gain changé sans attente (set_gain_live) : images avant _live_seq
        # étiquetées avec _live_prev_gain
        self._live_seq = 0
        self._live_prev_gain = 0.0
        # Numéros d'image croissants d'un flux à l'autre (redémarrage du flux
        # pendant une pose longue : les attentes en cours restent valables)
        self._seq_base = 0
        self._restarting = False
        self._sensor_exp_us = self.exposure_us
        self._sensor_gain = self.gain
        self._prev_exp_us = self.exposure_us
        self._prev_gain = self.gain
        # Appelées par le thread de capture pour chaque image produite — voir
        # add_frame_callback.
        self._frame_callbacks: list = []
        self._luts: tuple | None = None
        self._hdr_lut: np.ndarray | None = None
        # Intervalle mesuré entre images (s), moyenne glissante : la cadence
        # réelle, pose comprise (estimation des durées d'enregistrement SER).
        self.frame_interval: float | None = None

    # --- modes ---------------------------------------------------------------
    def _mode_info(self, mode: RawMode) -> RawMode:
        """Le mode "zone" prend la taille choisie (zone_size) ; sans fenêtre
        horizontale sur le capteur (hw_x faux), la largeur est un recadrage
        logiciel de la lecture pleine largeur."""
        zone = self.profile.zone
        if mode.name != "zone" or zone is None:
            return mode
        if zone.hw_x:
            return replace(mode, size=self.zone_size, analog=self.zone_size)
        w, h = self.zone_size
        return replace(mode, size=(zone.array[0], h), analog=(w, h),
                       crop_width=w if w < zone.array[0] else None)

    @property
    def current_mode(self) -> RawMode:
        return self._mode_info(self.profile.get_raw_mode(self.raw_mode))

    def _raw_stream(self) -> tuple[tuple[int, int], str]:
        """True sensor capture size+format of the selected raw_mode. Use
        `raw_size` for data as delivered (modes with a `crop_width` deliver
        a narrower width than they capture)."""
        mode = self.current_mode
        return mode.size, mode.format

    @property
    def raw_bits(self) -> int:
        if self.hdr:
            return 16
        _, raw_format = self._raw_stream()
        return bits_from_format(raw_format)

    @property
    def gain_max(self) -> float:
        return HDR_GAIN_MAX if self.hdr else self.profile.gain_max

    @property
    def raw_white(self) -> int:
        """Valeur RAW de saturation (échelle de raw_bits)."""
        if self.hdr:
            return int(hdr_linear_lut(self.profile.black_level / 16, self.profile.black_level)[-1])
        return 2 ** self.raw_bits - 1

    @property
    def raw_size(self) -> tuple[int, int]:
        return self.current_mode.delivered_size

    @property
    def bayer_pattern(self) -> str:
        """Vrai ordre Bayer de l'image : celui du mode, tourné par
        l'orientation si le capteur ne décale pas sa lecture (IMX477). La
        capture V4L2 garde le code du driver (mode.bayer)."""
        if self.profile.flip_bayer and self._orientation:
            return flipped_bayer(self.current_mode.bayer, self._orientation)
        return self.current_mode.bayer

    def width_crop_x0(self) -> int:
        """Première colonne du recadrage logiciel en largeur (crop_width)
        dans l'image capturée : centré, décalé de crop_offset[0] pour les
        capteurs sans fenêtre horizontale (zone.hw_x faux) ; pair (phase
        Bayer)."""
        mode = self.current_mode
        if mode.crop_width is None:
            return 0
        x0 = (mode.size[0] - mode.crop_width) // 2
        if self.profile.zone and not self.profile.zone.hw_x:
            x0 += self.crop_offset[0]
        return max(0, min(mode.size[0] - mode.crop_width, x0)) & ~1

    def _apply_width_crop(self, raw_arr: np.ndarray) -> np.ndarray:
        """Recadre la largeur à crop_width (RawMode.crop_width), à partir
        de width_crop_x0."""
        mode = self.current_mode
        if mode.crop_width is None:
            return raw_arr
        x0 = self.width_crop_x0()
        return raw_arr[:, x0:x0 + mode.crop_width]

    # --- ouverture / fermeture -----------------------------------------------
    def open(self) -> None:
        with self._lock:
            self._open_locked()

    def _open_locked(self) -> None:
        self._orientation = self._read_orientation()
        mode = self.current_mode
        cam = V4L2Camera(mode.size[0], mode.size[1], bayer=mode.bayer,
                         sensor_prefix=self.sensor + "_mipi",
                         bits=bits_from_format(mode.format))
        zone = self.profile.zone
        if zone and cam.subdev:
            # taille de la fenêtre libre avant le S_FMT ; position prise
            # au démarrage du flux
            if mode.name == "zone":
                for cid, v in zip(zone.ctrl_roi, mode.size):
                    if cid is not None:
                        set_subdev_ctrl(cam.subdev, cid, v)
            self.crop_offset = self._clamp_crop(mode, *self.crop_offset)
            for cid, v in zip(zone.ctrl_crop, self.crop_offset):
                if cid is not None:
                    set_subdev_ctrl(cam.subdev, cid, v)
        if self.profile.clear_hdr and cam.subdev:
            set_subdev_ctrl(cam.subdev, WDR_CTRL, int(self.hdr))
        self._hdr_lut = (hdr_linear_lut(self.profile.black_level / 16, self.profile.black_level)
                         if self.hdr else None)
        # pose et gain dans le driver avant le flux : la première image est
        # déjà prise avec eux
        lines_q4, gain_q4 = self._ctrl_values(self.exposure_us, self.gain)
        cam.start({V4L2_CID_EXPOSURE: lines_q4, V4L2_CID_GAIN: gain_q4})
        self._cam = cam
        try:
            self._write_controls(self.exposure_us, self.gain)
        except Exception:
            cam.stop()
            self._cam = None
            raise
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, name="v4l2-capture", daemon=True)
        self._thread.start()
        log.info("Camera opened mode=%s gain=%.1f exposure_us=%d", self.raw_mode, self.gain, self.exposure_us)

    def _restart_locked(self, exposure_us: int, gain: float) -> None:
        """Coupe la pose en cours (arrêt du flux) et repart avec ces
        réglages ; les captures en attente prennent la première image du
        nouveau flux, déjà au nouveau réglage (voir _open_locked)."""
        t0 = time.monotonic()
        with self._cond:
            self._restarting = True
            self._seq_base = (self._frame.sequence + 1) if self._frame else self._seq_base
        try:
            self._stop_locked()
            self.exposure_us, keep_exp = exposure_us, self.exposure_us
            self.gain, keep_gain = gain, self.gain
            try:
                self._open_locked()
            finally:
                self.exposure_us, self.gain = keep_exp, keep_gain
            with self._cond:
                self._prev_exp_us, self._prev_gain = exposure_us, gain
                self._sensor_exp_us, self._sensor_gain = exposure_us, gain
                self._settle_seq = self._seq_base + 1   # 1re image du flux : pose incomplète
        finally:
            with self._cond:
                self._restarting = False
                self._cond.notify_all()
        log.info("Pose longue interrompue : flux redémarré en %.2f s (pose %d µs, gain %.2f)",
                 time.monotonic() - t0, exposure_us, gain)

    def close(self) -> None:
        with self._lock:
            self._stop_locked()
            log.info("Camera closed")

    def _stop_locked(self) -> None:
        self._running = False
        self.frame_interval = None
        if self._thread:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self._cam:
            self._cam.stop()
            self._cam = None
        with self._cond:
            self._frame = None
            self._cond.notify_all()

    def _capture_loop(self) -> None:
        cam = self._cam
        base = self._seq_base
        while self._running and cam is self._cam:
            try:
                frame = cam.read(0.5, copy=self._waiters > 0 or bool(self._frame_callbacks))
            except OSError:
                log.exception("Lecture V4L2 en échec")
                time.sleep(0.5)
                continue
            if frame is None:
                continue
            frame.sequence += base
            lut = self._hdr_lut
            if lut is not None and frame.array is not None:
                frame.array = lut[frame.array]
            prev = self._frame
            if prev is not None and frame.sequence > prev.sequence:
                dt = (frame.timestamp - prev.timestamp) / (frame.sequence - prev.sequence)
                fi = self.frame_interval
                self.frame_interval = dt if fi is None or abs(dt / fi - 1) > 0.5 else 0.9 * fi + 0.1 * dt
            with self._cond:
                if frame.sequence >= self._settle_seq:
                    exp_us, gain = self._sensor_exp_us, self._sensor_gain
                else:
                    exp_us, gain = self._prev_exp_us, self._prev_gain
                if frame.sequence < self._live_seq:
                    gain = self._live_prev_gain
                frame.exposure_us, frame.gain = exp_us, gain
                self._frame = frame
                self._cond.notify_all()
            if self._frame_callbacks and frame.array is not None:
                mode = self.current_mode
                request = FrameRequest(frame.array, mode.size, self._metadata(frame))
                for fn in list(self._frame_callbacks):
                    try:
                        fn(request)
                    except Exception:
                        log.exception("Callback d'image en échec")

    def add_frame_callback(self, fn) -> None:
        """`fn(request)` est appelée dans le thread de capture pour chaque
        image produite (présélection Lucky Stack : aucune image ratée). Elle
        doit rendre la main vite. Survit aux réouvertures de la caméra."""
        self._frame_callbacks.append(fn)

    def remove_frame_callback(self, fn) -> None:
        if fn in self._frame_callbacks:
            self._frame_callbacks.remove(fn)

    # --- réglages du capteur ------------------------------------------------
    def _ctrl_values(self, exposure_us: int, gain: float) -> tuple[int, int]:
        lines_q4 = max(16 * HDR_EXP_MIN_LINES if self.hdr else 16, int(exposure_us * 16 / _LINE_US))
        return lines_q4, max(16, int(round(gain * 16)))

    def _write_controls(self, exposure_us: int, gain: float) -> None:
        """Pose et gain sur le subdev du capteur ; les captures suivantes
        attendent que l'image les reflète (_settle_seq). Pendant une pose de
        plus de _RESTART_MIN_US, le flux est redémarré avec les nouveaux
        réglages plutôt que d'attendre la fin de la pose en cours."""
        cam = self._cam
        if cam is None:
            return
        with self._cond:
            frame = self._frame
            same = (exposure_us, gain) == (self._sensor_exp_us, self._sensor_gain)
            # pose en cours : celle de l'image qui suit la dernière reçue
            nxt = self._sensor_exp_us if frame is None or frame.sequence + 1 >= self._settle_seq \
                else self._prev_exp_us
        if not same and frame is not None and self._thread is not None:
            remaining = frame.timestamp + nxt / 1e6 - time.monotonic()
            if remaining > _RESTART_S + exposure_us / 1e6:
                self._restart_locked(exposure_us, gain)
                return
        lines_q4, gain_q4 = self._ctrl_values(exposure_us, gain)
        cam.set_ctrl(V4L2_CID_EXPOSURE, lines_q4)
        cam.set_ctrl(V4L2_CID_GAIN, gain_q4)
        with self._cond:
            last = self._frame.sequence if self._frame else -1
            self._prev_exp_us, self._prev_gain = self._sensor_exp_us, self._sensor_gain
            self._sensor_exp_us, self._sensor_gain = exposure_us, gain
            self._settle_seq = last + 1 + _SETTLE_FRAMES

    def set_gain(self, gain: float) -> None:
        with self._lock:
            self.gain = max(1.0, min(self.gain_max, gain))
            self._write_controls(self.exposure_us, self.gain)
        self._persist()
        log.info("Gain set to %.2f", self.gain)

    def set_gain_transient(self, gain: float) -> float:
        """Apply gain to the sensor without updating self.gain or persisting.
        Used by timelapse auto-gain so restore_preview_settings recovers the original value."""
        clamped = max(1.0, min(self.gain_max, gain))
        with self._lock:
            self._write_controls(self.exposure_us, clamped)
        return clamped

    def set_gain_live(self, gain: float) -> float:
        """Gain automatique des timelapses : gain écrit sur le capteur sans
        que les captures attendent qu'il s'applique (set_gain_transient perdait
        _SETTLE_FRAMES poses à chaque changement : 3 s par pose de 1 s). Le
        capteur l'applique _SETTLE_FRAMES images plus tard ; d'ici là les images
        gardent l'étiquette (et le GAIN des FITS) de l'ancien gain. Pas de
        redémarrage du flux. Ni self.gain ni l'état enregistré ne changent."""
        clamped = max(1.0, min(self.gain_max, gain))
        with self._lock:
            cam = self._cam
            if cam is None or self.hdr:
                return self.set_gain_transient(clamped) if cam is not None else clamped
            _, gain_q4 = self._ctrl_values(self.exposure_us, clamped)
            cam.set_ctrl(V4L2_CID_GAIN, gain_q4)
            with self._cond:
                last = self._frame.sequence if self._frame else -1
                self._live_prev_gain = self._sensor_gain
                self._sensor_gain = clamped
                self._live_seq = last + 1 + _SETTLE_FRAMES
        return clamped

    def set_exposure_ms(self, ms: float) -> None:
        with self._lock:
            self.exposure_us = int(max(0.1, min(120000.0, ms)) * 1000)
            self._write_controls(self.exposure_us, self.gain)
        self._persist()
        log.info("Exposure set to %d µs", self.exposure_us)

    def set_mode(self, name: str) -> None:
        """Switch the active raw sensor mode (crop size)."""
        self.profile.get_raw_mode(name)  # raises ValueError if unknown
        if name == self.raw_mode and self._cam is not None:
            return  # même mode : ne pas rouvrir la caméra (~180 ms sans image)
        reopen = self._cam is not None
        with self._lock:
            self._stop_locked()
            self.raw_mode = name
        if reopen:
            self.open()
        self._persist()
        log.info("Raw mode set to %s", self.raw_mode)

    # --- fenêtre du capteur (profile.zone) -----------------------------------
    def _clamp_crop(self, mode: RawMode, x: int, y: int) -> tuple[int, int]:
        """Décalage borné au capteur et ramené vers 0 sur le pas du driver
        (zone.crop_step) : la valeur gardée est la position réelle."""
        zone = self.profile.zone
        if zone is None or mode.analog is None:
            return (0, 0)
        st = zone.crop_step
        out = []
        for v, a, s in zip((x, y), zone.array, mode.analog):
            m = (a - s) // 2
            v = max(-m, min(m, int(v)))
            out.append(v // st * st if v >= 0 else -((-v) // st * st))
        return out[0], out[1]

    def crop_move_unavailable(self) -> str | None:
        """None si la fenêtre du mode courant peut bouger pendant le flux,
        sinon la raison (suivi de la planète, crop_tracker.py)."""
        if self.profile.zone is None:
            return f"{self.sensor} : fenêtre du capteur non déplaçable"
        if self._cam is None:
            return "caméra fermée"
        mode = self.current_mode
        if mode.analog is None or mode.analog == self.profile.zone.array:
            return "mode plein champ (choisir un crop ou tracer une zone)"
        return None

    def settled(self, sequence: int) -> bool:
        """L'image `sequence` a-t-elle été prise avec la fenêtre et les
        réglages en cours (pas pendant un déplacement de la fenêtre ou un
        changement de pose) ? Pour les fonctions appelées à chaque image
        (présélection, SER, suivi), que _next_frame ne filtre pas."""
        return sequence >= self._settle_seq

    def set_crop(self, x: int, y: int, persist: bool = True) -> tuple[int, int]:
        """Déplace la fenêtre du mode courant pendant le flux (pas de
        réouverture) : position prise par le capteur 2 images plus tard (IMX327 :
        la 2e est une transition surexposée), écartées des captures.
        persist=False : suivi de la planète (plusieurs fois par seconde, état
        écrit sur la SD à l'arrêt du suivi)."""
        zone = self.profile.zone
        if zone is None:
            raise ValueError(f"{self.sensor} : fenêtre du capteur non déplaçable")
        with self._lock:
            self.crop_offset = self._clamp_crop(self.current_mode, x, y)
            if self._cam is not None:
                for cid, v in zip(zone.ctrl_crop, self.crop_offset):
                    if cid is not None:
                        self._cam.set_ctrl(cid, v)
                with self._cond:
                    last = self._frame.sequence if self._frame else -1
                    self._settle_seq = max(self._settle_seq, last + 2 + _SETTLE_FRAMES)
        if persist:
            self._persist()
            log.info("Fenêtre du capteur décalée de %s", self.crop_offset)
        return self.crop_offset

    def set_zone(self, width: int, height: int, x: int, y: int) -> None:
        """Passe dans le mode "zone" (fenêtre libre width x height, pixels
        natifs, décalée de x, y depuis le centre) : caméra rouverte."""
        zone = self.profile.zone
        if zone is None:
            raise ValueError(f"{self.sensor} : pas de fenêtre libre")
        size = []
        for v, lo, hi, st in zip((width, height), zone.roi_min, zone.roi_max, zone.roi_step):
            v = lo + round((max(lo, min(hi, int(v))) - lo) / st) * st
            size.append(min(v, hi - (hi - lo) % st))
        # le VIN prend le premier mode de cette taille : éviter celles des
        # modes fixes (binnés surtout, champ double) ; sans fenêtre
        # horizontale, la taille lue est la pleine largeur × hauteur
        fixed = {m.size for m in self.profile.raw_modes if m.name != "zone"}
        i = 0 if zone.hw_x else 1
        hw = tuple(size) if zone.hw_x else (zone.array[0], size[1])
        if hw in fixed:
            size[i] += -zone.roi_step[i] if size[i] - zone.roi_step[i] >= zone.roi_min[i] else zone.roi_step[i]
        reopen = self._cam is not None
        with self._lock:
            self._stop_locked()
            self.zone_size = (size[0], size[1])
            self.raw_mode = "zone"
            self.crop_offset = self._clamp_crop(self.current_mode, x, y)
        if reopen:
            self.open()
        self._persist()
        log.info("Fenêtre libre %dx%d, décalage %s", size[0], size[1], self.crop_offset)

    def set_hdr(self, enabled: bool) -> None:
        """ClearHDR marche/arrêt (profile.clear_hdr) : caméra rouverte, gain
        ramené sous le plafond du HDR."""
        if not self.profile.clear_hdr:
            raise ValueError(f"{self.sensor} : pas de ClearHDR")
        reopen = self._cam is not None
        with self._lock:
            self._stop_locked()
            self.hdr = bool(enabled)
            self.gain = min(self.gain, self.gain_max)
            self._luts = None
        if reopen:
            self.open()
        self._persist()
        log.info("ClearHDR %s", "activé" if self.hdr else "désactivé")

    @property
    def orientation(self) -> int | None:
        """Orientation lue à l'ouverture de la caméra (_read_orientation)."""
        return self._orientation

    def _read_orientation(self) -> int | None:
        """Orientation lue dans le paramètre flip du driver (bit 0 miroir
        horizontal, bit 1 miroir vertical, 3 = 180°), relative à l'image
        normale du profil ; None si le capteur n'en a pas."""
        base = self.profile.flip_base
        if base is None:
            return None
        try:
            with open(f"/sys/module/{self.sensor}_mipi/parameters/flip") as f:
                return (int(f.read()) ^ base) & 3
        except (OSError, ValueError):
            return None

    def reopen(self) -> None:
        """Rouvre la caméra : le driver relit ses paramètres (flip) au
        démarrage du flux."""
        if self._cam is None:
            self._orientation = self._read_orientation()
            return
        with self._lock:
            self._stop_locked()
        self.open()

    def _zone_line_min(self) -> int:
        """Longueur de ligne minimale du lien en cours (IMX327 : HMAX 2200 à
        891 Mb/s, 4400 sinon — paramètre mipi_891 du driver)."""
        zone = self.profile.zone
        if zone.line_min_slow is not None:
            try:
                p = Path(f"/sys/module/{self.sensor}_mipi/parameters/mipi_891")
                if p.read_text().strip() in ("N", "0"):
                    return zone.line_min_slow
            except OSError:
                pass
        return zone.line_min

    def _zone_line_clk(self) -> float:
        """Horloges de ligne par bit transmis du lien en cours : moitié
        en 4 voies (paramètre lanes des drivers starvis2)."""
        zone = self.profile.zone
        try:
            p = Path(f"/sys/module/{self.sensor}_mipi/parameters/lanes")
            if p.read_text().strip() == "4":
                return zone.line_clk_per_bit / 2
        except OSError:
            pass
        return zone.line_clk_per_bit

    def zone_status(self) -> dict[str, Any] | None:
        zone = self.profile.zone
        if zone is None:
            return None
        mode = self.current_mode
        return {
            "array": list(zone.array), "roi_min": list(zone.roi_min), "roi_max": list(zone.roi_max),
            "roi_step": list(zone.roi_step),
            "timing": {"clock_hz": zone.clock_hz, "line_clk_per_bit": self._zone_line_clk(),
                       "line_extra": zone.line_extra, "line_min": self._zone_line_min(),
                       "vblank": zone.vblank, "bits": zone.bits,
                       # ClearHDR : trame de deux lectures (VMAX doublé)
                       "frame_mult": 2 if self.hdr else 1},
            "crop_offset": list(self.crop_offset),
            "crop_range": [(a - s) // 2 for a, s in zip(zone.array, mode.analog)] if mode.analog else [0, 0],
            # taille livrée (après recadrage logiciel en largeur) : celle de l'aperçu
            "mode": mode.name, "size": list(mode.delivered_size),
            "analog": list(mode.analog) if mode.analog else None,
            "binned": mode.binned,
            # plein champ le plus léger (binné de préférence) pour choisir une zone
            "full_mode": min((m for m in self.profile.raw_modes if m.analog == zone.array),
                             key=lambda m: m.size[0] * m.size[1]).name,
        }

    def hcg_status(self) -> dict[str, Any] | None:
        """Gain de conversion (pastille LCG/HCG des pages) : état lu dans le
        driver si la caméra est ouverte, sinon déduit du seuil ; None si le
        capteur n'a pas de bascule automatique."""
        t = self.profile.hcg_threshold
        if t is None or self.hdr:
            return None
        hcg = self.gain >= t
        cam = self._cam
        if cam is not None and cam.subdev:
            try:
                hcg = bool(cam.get_ctrl(HCG_CTRL))
            except OSError:
                pass
        return {"threshold": t, "active": hcg}

    def reset_mode_to_default(self) -> None:
        """Revenir (caméra fermée) au mode par défaut, persisté pour le
        prochain démarrage."""
        self.raw_mode = self.profile.raw_modes[0].name
        self._persist()

    def set_isp_controls(self, contrast: float, sharpness: float, saturation: float,
                         brightness: float, noise_reduction: int) -> None:
        """Réglages du rendu couleur (_develop) ; noise_reduction est gardé
        pour l'interface mais sans effet (pas d'ISP)."""
        with self._lock:
            self.contrast = max(0.0, min(32.0, contrast))
            self.sharpness = max(0.0, min(16.0, sharpness))
            self.saturation = max(0.0, min(32.0, saturation))
            self.brightness = max(-1.0, min(1.0, brightness))
            self.noise_reduction = max(0, min(3, noise_reduction))
            self._luts = None
        self._persist()
        log.info("ISP controls: contrast=%.1f sharpness=%.1f saturation=%.1f brightness=%.2f NR=%d",
                 self.contrast, self.sharpness, self.saturation, self.brightness, self.noise_reduction)

    def set_tone_curve(self, curve: str) -> None:
        if curve not in TONE_CURVES:
            raise ValueError(f"courbe inconnue : {curve}")
        with self._lock:
            self.tone_curve = curve
            self._sky = self._sky_sigma = self._sky_last = None
            self._luts = None
        self._persist()
        log.info("Tone curve: %s", curve)

    def set_sky_level(self, level: float) -> None:
        """Courbe asinh : niveau du fond du ciel dans l'image (réglage « Fond »)."""
        with self._lock:
            self.sky_level = min(SKY_LEVEL_RANGE[1], max(SKY_LEVEL_RANGE[0], float(level)))
            self._luts = None
        self._persist()
        log.info("Sky level: %.2f", self.sky_level)

    def set_sky_pct(self, pct: float) -> None:
        """Courbe asinh : percentile de l'image pris pour le fond (réglage
        « Noir »). Un ciel inégal (nuages, lueur) sous la médiane partirait au
        noir : un percentile plus bas le garde, au prix d'un ciel plus clair."""
        with self._lock:
            self.sky_pct = min(SKY_PCT_RANGE[1], max(SKY_PCT_RANGE[0], float(pct)))
            self._sky = self._sky_sigma = None
            self._luts = None
        self._persist()
        log.info("Sky percentile: %.0f", self.sky_pct)

    def _measure_sky(self, raw: np.ndarray) -> None:
        """Courbe asinh : fond de chaque canal (percentile sky_pct, 1 pixel sur 8) et
        bruit (écart de pixels voisins de même couleur, plan G), lissés
        d'une pose à l'autre ; tables refaites si le fond bouge de plus de
        0,1 σ ou le bruit de plus de 2 %."""
        bits = self.raw_bits
        black = self.profile.black_level / 2 ** (16 - bits) if self.profile.black_level else 0.0
        pattern = self.bayer_pattern
        low: dict[str, list[float]] = {}
        med: dict[str, list[float]] = {}
        for dy in (0, 1):
            for dx in (0, 1):
                c = pattern[dy * 2 + dx]
                p, m = np.percentile(raw[dy::8, dx::8], (self.sky_pct, 50.0))
                low.setdefault(c, []).append(float(p) - black)
                med.setdefault(c, []).append(float(m) - black)
        sky = np.array([np.mean(low["R"]), np.mean(low["G"]), np.mean(low["B"])])
        gi = pattern.index("G")
        dy, dx = gi // 2, gi % 2
        g = raw[dy::8, dx::4].astype(np.float32)
        d = g[:, 1:] - g[:, :-1]
        sigma = float(np.median(np.abs(d))) * 1.4826 / np.sqrt(2)
        # gain automatique : médiane, indépendante du réglage « Noir »
        self._sky_last = np.array([np.mean(med["R"]), np.mean(med["G"]), np.mean(med["B"])])
        a = SKY_EMA
        if self._sky is None:
            new_sky, new_sigma = sky, sigma
        else:
            new_sky = (1 - a) * self._sky + a * sky
            new_sigma = (1 - a) * self._sky_sigma + a * sigma
        if (self._sky is None or np.max(np.abs(new_sky - self._sky)) > 0.1 * max(new_sigma, 1e-3)
                or abs(new_sigma / max(self._sky_sigma, 1e-6) - 1) > 0.02):
            self._sky, self._sky_sigma = new_sky, new_sigma
            self._luts = None
        else:
            self._sky, self._sky_sigma = new_sky, new_sigma

    def sky_lum(self) -> "float | None":
        """Courbe asinh : fond du ciel de la dernière pose (médiane, non
        lissée) rendu comme par la courbe gamma (balance des blancs, gamma 2,2,
        contraste, luminosité ; moyenne R, G, B sur 8 bits). Sert au gain
        automatique : en asinh, l'image développée pose toujours le fond au
        même niveau et ne dit plus rien du gain. None en gamma."""
        sky = self._sky_last
        if self.tone_curve != "asinh" or sky is None:
            return None
        bits = self.raw_bits
        black = self.profile.black_level / 2 ** (16 - bits) if self.profile.black_level else 0.0
        span = self.raw_white - black
        g = np.array([self.wb_red, 1.0, self.wb_blue])
        v = np.clip(sky / span * g, 0.0, 1.0) ** (1 / 2.2)
        v = np.clip((v - 0.5) * self.contrast + 0.5 + self.brightness, 0.0, 1.0)
        return float(v.mean()) * 255

    def set_wb(self, red: float, blue: float) -> None:
        with self._lock:
            self.wb_red = max(0.1, min(8.0, red))
            self.wb_blue = max(0.1, min(8.0, blue))
            self._luts = None
        self._persist()
        log.info("WB set R=%.2f B=%.2f", self.wb_red, self.wb_blue)

    def set_wb_auto(self, enabled: bool) -> None:
        """Balance automatique ; en la coupant, les derniers gains calculés
        restent comme réglage manuel."""
        with self._lock:
            self.wb_auto = enabled
        self._persist()
        log.info("WB auto %s (R=%.2f B=%.2f)", "on" if enabled else "off", self.wb_red, self.wb_blue)

    def _auto_wb(self, raw: np.ndarray) -> None:
        """Gray world : gains R et B qui égalisent les moyennes des plans R,
        G, B (noir retiré), sur une image sous-échantillonnée, lissés d'une
        image à l'autre. Tables refaites seulement si un gain bouge de >1 %."""
        bits = self.raw_bits
        black = self.profile.black_level / 2 ** (16 - bits) if self.profile.black_level else 0.0
        means = {}
        pattern = self.bayer_pattern
        for dy in (0, 1):
            for dx in (0, 1):
                c = pattern[dy * 2 + dx]
                m = float(raw[dy::8, dx::8].mean()) - black
                means[c] = means.get(c, 0.0) + m / (2 if c == "G" else 1)
        if min(means.values()) <= 1.0:
            return  # image noire : rien à équilibrer
        alpha = 0.3
        red = min(8.0, max(0.1, (1 - alpha) * self.wb_red + alpha * means["G"] / means["R"]))
        blue = min(8.0, max(0.1, (1 - alpha) * self.wb_blue + alpha * means["G"] / means["B"]))
        if abs(red / self.wb_red - 1) > 0.01 or abs(blue / self.wb_blue - 1) > 0.01:
            self.wb_red, self.wb_blue = red, blue
            self._luts = None

    # --- captures -----------------------------------------------------------
    def _metadata(self, frame: Frame) -> dict[str, Any]:
        return {
            "ExposureTime": frame.exposure_us,
            "AnalogueGain": frame.gain,
            "SensorTimestamp": int(frame.timestamp * 1e9),
            "FrameSequence": frame.sequence,
        }

    def _next_frame(self) -> Frame:
        """Prochaine image reçue après l'appel, prise avec les réglages en
        cours (attend _settle_seq après un changement)."""
        with self._cond:
            if self._cam is None:
                raise RuntimeError("Camera not open")
            last = self._frame.sequence if self._frame else -1
            target = max(last + 1, self._settle_seq)
            timeout = 3.0 + (_SETTLE_FRAMES + 2) * max(self._sensor_exp_us, self._prev_exp_us) / 1e6
            self._waiters += 1
            try:
                # pendant un redémarrage du flux (_restart_locked), on attend
                # la première image du nouveau flux au lieu d'échouer
                ok = self._cond.wait_for(
                    lambda: (self._cam is None and not self._restarting)
                    or (self._frame is not None and self._frame.array is not None
                        and self._frame.sequence >= max(target, self._settle_seq)),
                    timeout)
            finally:
                self._waiters -= 1
            if self._cam is None:
                raise RuntimeError("Camera closed")
            if not ok:
                raise RuntimeError(f"aucune image de la caméra en {timeout:.0f} s")
            return self._frame

    def capture_raw(self) -> tuple[Any, dict[str, Any]]:
        frame = self._next_frame()
        return self._apply_width_crop(frame.array), self._metadata(frame)

    def capture_raw_with_settings(self, gain: float, exposure_ms: float) -> Any:
        """Capture one RAW frame with temporary settings, then restore."""
        with self._lock:
            if not self._cam:
                raise RuntimeError("Camera not open")
            exp_us = int(max(0.1, min(120000.0, exposure_ms)) * 1000)
            self._write_controls(exp_us, max(1.0, min(self.gain_max, gain)))
        try:
            frame = self._next_frame()
        finally:
            with self._lock:
                self._write_controls(self.exposure_us, self.gain)
        return self._apply_width_crop(frame.array)

    def capture_frame(self, fix_rows: bool = False) -> Any:
        """Image développée (BGR 8 bits). fix_rows : bandes de lignes retirées
        du RAW avant développement (IMX678, JPEG des timelapses, ≈ 150 ms en 4K)."""
        frame = self._next_frame()
        raw = self._apply_width_crop(frame.array)
        if fix_rows:
            from minicam.allsky import rowfix
            raw = rowfix.correct_u16(raw)
            # une correction positive sur un pixel saturé dépasserait la table
            np.minimum(raw, (1 << self.raw_bits) - 1, out=raw)
        return self._develop(raw)

    def capture_preview(self) -> Any:
        """Image couleur de l'aperçu, en pleine résolution (même rendu que
        capture_frame) : 1080p ~23 ms de rendu + ~18 ms de JPEG sur l'A7S,
        contre ~9 ms en demi-résolution (_develop_half, gardé pour mémoire)."""
        frame = self._next_frame()
        return self._develop(self._apply_width_crop(frame.array))

    def capture_frame_with_settings(self, gain: float, exposure_ms: float) -> Any:
        """Capture one frame with temporary settings, then restore preview settings."""
        return self._develop(self.capture_raw_with_settings(gain, exposure_ms))

    def capture_frame_full_res(self) -> Any:
        """Image couleur du mode courant : sans ISP, pas de flux "main" plus
        petit que le RAW, donc rien à reconfigurer."""
        return self.capture_frame()

    def apply_timelapse_settings(self) -> None:
        """Remettre les réglages mémorisés sur le capteur et attendre une
        image qui les reflète."""
        with self._lock:
            if not self._cam:
                raise RuntimeError("Camera not open")
            self._write_controls(self.exposure_us, self.gain)
        frame = self._next_frame()
        log.info("Timelapse settings applied from frame #%d: exposure=%d µs gain=%.2f",
                 frame.sequence, frame.exposure_us, frame.gain)

    def restore_preview_settings(self) -> None:
        """Restore persistent preview settings after a sequence or timelapse."""
        with self._lock:
            self._write_controls(self.exposure_us, self.gain)
        log.info("Preview settings restored: gain=%.2f exposure_us=%d", self.gain, self.exposure_us)

    # --- rendu couleur (remplace l'ISP) --------------------------------------
    def _lut_set(self) -> tuple:
        """Tables RAW -> 8 bits pour R, G, B : noir, balance des blancs,
        luminosité/contraste, gamma ~sRGB, en une seule indexation."""
        bits = self.raw_bits
        luts = self._luts
        # tables propres à la profondeur du mode (IMX477 : RAW12 natif,
        # RAW10 binné, noir 256 ou 64) : à refaire quand elle change
        if luts is not None and luts[0].size == 2 ** bits:
            return luts
        black = self.profile.black_level / 2 ** (16 - bits) if self.profile.black_level else 0.0
        x = np.arange(2 ** bits, dtype=np.float32)
        lin = np.clip((x - black) / (self.raw_white - black), 0.0, None)

        def finish(v: np.ndarray) -> np.ndarray:
            v = (v - 0.5) * self.contrast + 0.5 + self.brightness
            return (np.clip(v, 0.0, 1.0) * 255 + 0.5).astype(np.uint8)

        if self.tone_curve == "asinh" and self._sky is not None:
            # x = signal au-dessus du fond du canal (balance des blancs
            # appliquée) + piédestal de 2 σ : ciel neutre, bruit non écrêté
            span = self.raw_white - black
            sig = max(self._sky_sigma / span, 1e-6)
            ped = 2 * sig
            k = _asinh_k(ped, self.sky_level)
            ak = float(np.arcsinh(k))

            def lut(gain: float, sky: float) -> np.ndarray:
                x = np.clip(lin * gain - sky / span * gain + ped, 0.0, None)
                return finish(np.minimum(np.arcsinh(k * x) / ak, 1.0))

            luts = (lut(self.wb_red, self._sky[0]), lut(1.0, self._sky[1]), lut(self.wb_blue, self._sky[2]))
        else:
            def lut(gain: float) -> np.ndarray:
                return finish(np.clip(lin * gain, 0.0, 1.0) ** (1 / 2.2))

            luts = (lut(self.wb_red), lut(1.0), lut(self.wb_blue))
        self._luts = luts
        return luts

    def _develop(self, raw: np.ndarray) -> np.ndarray:
        """RAW uint16 -> BGR uint8 (h, w, 3), comme le flux "main" de l'ISP."""
        if self.wb_auto:
            self._auto_wb(raw)
        if self.tone_curve == "asinh":
            self._measure_sky(raw)
        lut_r, lut_g, lut_b = self._lut_set()
        pattern = self.bayer_pattern
        out = np.empty(raw.shape, dtype=np.uint8)
        for dy in (0, 1):
            for dx in (0, 1):
                c = pattern[dy * 2 + dx]
                lut = lut_r if c == "R" else lut_b if c == "B" else lut_g
                out[dy::2, dx::2] = lut[raw[dy::2, dx::2]]
        return self._finish(cv2.cvtColor(out, _CV2_BAYER_BGR[pattern]))

    def _develop_half(self, raw: np.ndarray) -> np.ndarray:
        """RAW uint16 -> BGR uint8 en demi-résolution : chaque carré 2x2 du
        motif Bayer donne un pixel (R, moyenne des deux G, B), sans
        dématriçage — comme tools/preview."""
        global _develop_half_run, _develop_loaded
        if self.wb_auto:
            self._auto_wb(raw)
        if self.tone_curve == "asinh":
            self._measure_sky(raw)
        lut_r, lut_g, lut_b = self._lut_set()
        if not _develop_loaded:
            _develop_half_run, _develop_loaded = _load_develop(), True
        if _develop_half_run is not None and lut_r.size == 4096 and raw.strides[1] == 2:
            pattern = self.bayer_pattern
            ri = pattern.index("R")
            h, w = raw.shape
            out = np.empty((h // 2, w // 2, 3), dtype=np.uint8)
            err = _develop_half_run(
                raw.ctypes.data_as(_u16p), w, h, raw.strides[0] // 2,
                lut_r.ctypes.data_as(_u8p), lut_g.ctypes.data_as(_u8p), lut_b.ctypes.data_as(_u8p),
                ri % 2, ri // 2, out.ctypes.data_as(_u8p))
            if err == 0:
                return self._finish(out)
            log.warning("develop_half_run : erreur Halide %d, repli numpy", err)
        planes: dict[str, list[np.ndarray]] = {"R": [], "G": [], "B": []}
        pattern = self.bayer_pattern
        for dy in (0, 1):
            for dx in (0, 1):
                planes[pattern[dy * 2 + dx]].append(raw[dy::2, dx::2])
        g0, g1 = planes["G"]
        g = (g0 + g1) >> 1   # 2 x 12 bits tient dans uint16
        bgr = cv2.merge([lut_b[planes["B"][0]], lut_g[g], lut_r[planes["R"][0]]])
        return self._finish(bgr)

    def _finish(self, bgr: np.ndarray) -> np.ndarray:
        """Saturation et netteté, communes aux deux rendus."""
        if abs(self.saturation - 1.0) > 1e-3:
            gray = cv2.cvtColor(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            bgr = cv2.addWeighted(bgr, self.saturation, gray, 1.0 - self.saturation, 0)
        if self.sharpness > 1.0 + 1e-3:
            blur = cv2.GaussianBlur(bgr, (0, 0), 1.0)
            amount = min(self.sharpness - 1.0, 4.0)
            bgr = cv2.addWeighted(bgr, 1.0 + amount, blur, -amount, 0)
        return bgr

    # --- état ---------------------------------------------------------------
    def status(self) -> dict[str, Any]:
        return {
            "sensor": self.sensor,
            "gain": self.gain,
            "gain_max": self.gain_max,
            "hcg": self.hcg_status(),
            "hdr": self.hdr if self.profile.clear_hdr else None,
            "exposure_us": self.exposure_us,
            "exposure_ms": self.exposure_us / 1000,
            "raw_mode": self.raw_mode,
            "raw_modes": [m.name for m in self.profile.raw_modes],
            # Dimensions livrées de chaque mode (Live Stack : choix du mode et du ROI)
            "raw_modes_info": [
                {"name": m.name, "width": m.delivered_size[0], "height": m.delivered_size[1],
                 "binned": m.binned, "bits": bits_from_format(m.format)}
                for m in map(self._mode_info, self.profile.raw_modes)
            ],
            "sensor_zone": self.zone_status(),
            "raw_size": list(self.raw_size),
            "fps": round(1 / self.frame_interval, 2) if self.frame_interval else None,
            "wb_red": self.wb_red,
            "wb_blue": self.wb_blue,
            "wb_auto": self.wb_auto,
            "contrast": self.contrast,
            "sharpness": self.sharpness,
            "saturation": self.saturation,
            "brightness": self.brightness,
            "noise_reduction": self.noise_reduction,
            "tone_curve": self.tone_curve,
            "sky_level": self.sky_level,
            "sky_pct": self.sky_pct,
            "open": self._cam is not None,
        }

    def persist(self) -> None:
        self._persist()

    def _persist(self) -> None:
        state = read_state()
        state.update({
            "gain": self.gain,
            "exposure_us": self.exposure_us,
            "raw_mode": self.raw_mode,
            "wb_red": self.wb_red,
            "wb_blue": self.wb_blue,
            "wb_auto": self.wb_auto,
            "contrast": self.contrast,
            "sharpness": self.sharpness,
            "saturation": self.saturation,
            "brightness": self.brightness,
            "noise_reduction": self.noise_reduction,
            "tone_curve": self.tone_curve,
            "sky_level": self.sky_level,
            "sky_pct": self.sky_pct,
            "crop_offset": list(self.crop_offset),
            "zone_size": list(self.zone_size),
            "hdr": self.hdr,
        })
        write_state(state)
