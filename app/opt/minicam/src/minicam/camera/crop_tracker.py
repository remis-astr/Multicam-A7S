"""Suivi de la planète par la fenêtre du capteur (page Lucky Stack).

Repris de Rpicamera3 (backend/modes/lucky_stack/crop_tracker.py, 2026-12-08).
La fenêtre du capteur se déplace pendant le flux (CameraController.set_crop :
pas de réouverture, position prise 2 images plus tard) : on garde une petite
zone rapide sur une planète qui dérive. Quand le disque s'écarte du centre,
la fenêtre le rattrape.

Mesure sur le flux caméra lui-même (fonction appelée à chaque image), pas
sur les seules images envoyées : la page en demande parfois peu par seconde.
Une mesure au plus tous les MEASURE_S, dans un fil à part (le fil de capture
rend la main tout de suite), et seulement si une page lit /ws/raw.

Le navigateur recentre déjà chaque image sur son barycentre (cible Planète) :
rien à lui transmettre. Les images prises pendant un déplacement ne sont ni
envoyées ni enregistrées en SER (CameraController.settled).

Pas de poursuite d'un objet plus grand que la fenêtre (Lune, Soleil en gros
plan) : un disque coupé par le bord n'est rattrapé que s'il était entier
il y a peu (EDGE_GRACE_S).
"""
from __future__ import annotations

import logging
import threading
import time

import cv2
import numpy as np

log = logging.getLogger(__name__)

MEASURE_S = 0.1          # une mesure de position au plus tous les 100 ms
CONFIRM = 3              # mesures consécutives hors zone morte avant de bouger
SETTLE_S = 0.5           # délai minimal entre deux déplacements
EDGE_GRACE_S = 3.0       # disque au bord : rattrapé s'il était entier il y a peu
PLANE_MAX = 640          # largeur maximale du plan mesuré (px), sous-échantillonné au-delà


def locate_disc(plane: np.ndarray, min_contrast: float = 0.0) -> tuple[float, float, bool] | None:
    """Barycentre (x, y) de la zone brillante d'un plan d'une couleur, en px
    du plan, et si elle touche le bord. None s'il n'y a pas d'objet net
    au-dessus du fond (10 écarts-types du bruit et `min_contrast`)."""
    img = plane.astype(np.float32)
    small = cv2.GaussianBlur(img, (0, 0), 2.0)
    bg = float(np.median(small))
    peak = float(small.max())
    noise = 1.4826 * float(np.median(np.abs(img[::4, ::4] - bg))) + 1e-3
    if peak - bg < max(10 * noise, min_contrast):
        return None
    mask = (small > bg + 0.3 * (peak - bg)).astype(np.uint8)
    m = cv2.moments(mask, binaryImage=True)
    if m["m00"] < 16:
        return None
    edge = bool(mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any())
    return m["m10"] / m["m00"], m["m01"] / m["m00"], edge


class CropTracker:
    def __init__(self, camera, active_fn) -> None:
        """`active_fn()` : une page lit-elle le flux (sinon pas de mesure)."""
        self.camera = camera
        self._active = active_fn
        self.enabled = False
        self.state = "arrêté"
        self.moves = 0
        self.error = (0, 0)          # écart du disque au centre (px natifs)
        # Sens du décalage par axe : +1 = la fenêtre va du côté du disque.
        # Retourné si un déplacement éloigne le disque (orientation de
        # l'image qui inverserait le sens du décalage, non mesuré partout).
        self._sign = [1, 1]
        self._wrong = [0, 0]         # déplacements de suite contredisant le sens
        self._last_move: tuple[int, int, float, float] | None = None   # dx, dy, ex, ey
        self._t_measure = 0.0
        self._t_move = 0.0
        self._t_whole = -1e9
        self._streak = 0
        self._busy = False
        self._lock = threading.Lock()

    # --- marche / arrêt ----------------------------------------------------
    def set_enabled(self, on: bool) -> None:
        on = bool(on)
        with self._lock:
            was = self.enabled
            self.enabled = on
            self._streak = 0
            self._last_move = None
            self._sign, self._wrong = [1, 1], [0, 0]
            self.state = "en attente" if on else "arrêté"
        # fonction par image seulement pendant le suivi : sa présence fait
        # copier chaque image hors des tampons du driver
        if on and not was:
            self.camera.add_frame_callback(self._on_frame)
        elif was and not on:
            self.camera.remove_frame_callback(self._on_frame)
            if self.moves:
                self.camera.persist()   # position gardée pour la prochaine ouverture

    def status(self) -> dict:
        reason = self.camera.crop_move_unavailable()
        return {"enabled": self.enabled, "state": self.state, "moves": self.moves,
                "error": list(self.error), "offset": list(self.camera.crop_offset),
                "available": reason is None, "reason": reason}

    # --- fil de capture ----------------------------------------------------
    def _on_frame(self, request) -> None:
        """Rend la main tout de suite : la mesure part dans un fil à part,
        une seule à la fois."""
        if not self.enabled or self._busy:
            return
        now = time.monotonic()
        if now - self._t_measure < MEASURE_S or not self._active():
            return
        meta = request.get_metadata()
        if not self.camera.settled(meta.get("FrameSequence", 0)):
            return      # prise pendant un déplacement : position incertaine
        self._busy, self._t_measure = True, now
        threading.Thread(target=self._measure, args=(request, now),
                         name="crop-track", daemon=True).start()

    def _measure(self, request, now: float) -> None:
        try:
            cam = self.camera
            mode = cam.current_mode
            if tuple(request.config["raw"]["size"]) != tuple(mode.size):
                return      # changement de mode en cours
            reason = cam.crop_move_unavailable()
            if reason:
                self.state = "indisponible : " + reason
                return
            raw = request.array
            dw, dh = mode.delivered_size
            x0 = cam.width_crop_x0()
            # un plan vert (une couleur : pas de motif Bayer), sous-échantillonné
            gx = 0 if cam.bayer_pattern[0] == "G" else 1
            step = 2 * max(1, -(-dw // (2 * PLANE_MAX)))
            plane = raw[0:dh:step, x0 + gx:x0 + dw:step]
            found = locate_disc(plane, 0.01 * cam.raw_white)
            if found is None:
                self.state = "pas de disque détecté"
                self._streak = 0
                return
            px, py, edge = found
            # px du plan → px natifs depuis le centre de la fenêtre
            sx, sy = mode.analog[0] / dw, mode.analog[1] / dh
            ex = ((px + 0.5) * step + gx - dw / 2) * sx
            ey = ((py + 0.5) * step - dh / 2) * sy
            self.error = (int(round(ex)), int(round(ey)))
            self._check_sign(ex, ey)
            self._decide(ex, ey, edge, now, mode)
        except Exception as exc:  # noqa: BLE001
            log.exception("Suivi : mesure en échec")
            self.state = f"erreur : {exc}"
        finally:
            self._busy = False

    def _check_sign(self, ex: float, ey: float) -> None:
        """Après un déplacement d de la fenêtre vers le disque, l'écart doit
        être passé de e0 à ~e0 - d ; sens inversé, il serait ~e0 + d. L'axe
        n'est retourné que si le sens inversé explique mieux la mesure deux
        déplacements de suite : un disque qui dérive vite ou saute (seeing,
        objet qui passe) ne doit pas le retourner à tort."""
        last, self._last_move = self._last_move, None
        if last is None:
            return
        dx, dy, ex0, ey0 = last
        for i, (d, e0, e) in enumerate(((dx, ex0, ex), (dy, ey0, ey))):
            if abs(d) < 16:
                continue
            if abs(e - (e0 + d)) < 0.5 * abs(e - (e0 - d)):
                self._wrong[i] += 1
            else:
                self._wrong[i] = 0
            if self._wrong[i] >= 2:
                self._wrong[i] = 0
                self._sign[i] = -self._sign[i]
                log.warning("Suivi : sens de l'axe %s retourné (écart %.0f → %.0f px après %+d)",
                            "xy"[i], e0, e, d)

    def _decide(self, ex: float, ey: float, edge: bool, now: float, mode) -> None:
        if edge:
            if now - self._t_whole > EDGE_GRACE_S:
                self.state = "objet plus grand que la fenêtre : pas de suivi"
                self._streak = 0
                return
            urgent = True
        else:
            self._t_whole = now
            urgent = False
        w, h = mode.analog
        # Zone morte : 8 % de la fenêtre, entre 16 et 40 px natifs
        dead = min(40.0, max(16.0, 0.08 * min(w, h)))
        if not urgent and abs(ex) <= dead and abs(ey) <= dead:
            self._streak = 0
            self.state = "suit (centré)"
            return
        self._streak += 1
        if (not urgent and self._streak < CONFIRM) or now - self._t_move < SETTLE_S:
            return
        cam = self.camera
        old = cam.crop_offset
        dx, dy = int(round(ex)) * self._sign[0], int(round(ey)) * self._sign[1]
        try:
            new = cam.set_crop(old[0] + dx, old[1] + dy, persist=False)
        except Exception as exc:  # noqa: BLE001
            self.state = f"erreur : {exc}"
            log.warning("Suivi : déplacement refusé (%s)", exc)
            msg = self.state

            def stop() -> None:
                self.set_enabled(False)
                self.state = msg
            threading.Thread(target=stop, daemon=True).start()
            return
        self._streak = 0
        done = (new[0] - old[0], new[1] - old[1])
        if done == (0, 0):
            self.state = "bord du capteur atteint"
            return
        self.moves += 1
        self._t_move = now
        self._last_move = (done[0] * self._sign[0], done[1] * self._sign[1], ex, ey)
        stuck = [a for a, want, got in (("x", dx, done[0]), ("y", dy, done[1])) if abs(want) >= 8 and not got]
        self.state = f"suit · bord du capteur en {'/'.join(stuck)}" if stuck else "suit"
        log.info("Suivi : écart %+.0f/%+.0f px, fenêtre %s → %s", ex, ey, old, new)
