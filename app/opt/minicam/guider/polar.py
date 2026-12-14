"""Mise en station polaire d'une monture équatoriale ou d'une table
équatoriale, par plate solving des trames de la caméra guide.

Porté de Rpicamera3 (backend/modes/minicam/polar_controller.py, calculs
inchangés dans polar_align.py) pour le guideur de la Multicam A7S en rôle
caméra de guidage : la page Guidage de la caméra principale le pilote par le
relais de son port 8080, comme le reste du guideur. Différences :

- images : la caméra guide de cette carte (trames RAW, guidecam), résolues
  par Skyshot (solver.solve_for_polar) ; coordonnées ramenées à la date
  (pôle vrai : le pôle J2000 en est à ≈ 9′ en 2026) ;
- monture pilotée ici même (onstep) : rotation de l'axe AD entre les poses,
  suivi coupé pendant le réglage des vis, GoTo Polaire ;
- lieu lu sur la monture (:Gt#, :Gg#), sinon celui des réglages ;
- pas de réglage par l'IMU (la Minicam en avait une, pas l'A7S) : le réglage
  se fait sur l'image.

Déroulé :
  1. SETUP      : nombre de poses, support (monture ou table).
  2. CAPTURING  : l'axe AD (ou la table) tourne d'une position à l'autre,
                  Déc bloquée ; à chaque position une trame est résolue →
                  (AD, Déc). L'axe de rotation est l'axe du cercle décrit.
  3. RESULT     : écart ΔHauteur / ΔAzimut de l'axe au pôle et sens de
                  correction ; carte du pôle.
  4. ADJUST     : réglage sur l'image : support à l'arrêt, plate solving en
                  boucle ; le déplacement du champ depuis l'image de référence
                  donne la rotation faite aux vis, donc l'erreur restante,
                  affichée en flèches sur l'image (polar_align.measure_knobs).
  5. VERIFY     : nouveau cycle de poses pour vérifier.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

import solver
from onstep import OnStep, OnStepError, parse_degrees
from polar_align import (Capture, Phase, PolarAlignmentState, axis_errors, axis_vector,
                         compute_axis, correction_needed, direction_hint, knob_geometry,
                         knob_rotation, local_to_radec, measure_knobs, pixel_to_sky,
                         polaris_hour_angle_deg, polaris_position, radec_to_local, sky_to_pixel)

log = logging.getLogger("polar")

SETTINGS_PATH = Path("/var/lib/minicam/guider/polar.json")
TABLE_TRAVEL_DEG = 14.0      # course utile d'une table équatoriale 3 pieds
RA_ROTATE_RATE = 8           # vitesse de raquette OnStep « ½ max »
RA_ROTATE_TIMEOUT_S = 90.0
FONT_PATHS = ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")

DEFAULT_SETTINGS = {
    "lat": 47.312, "lon": 0.482,     # repli si la monture ne donne pas son lieu
    "n_captures": 3,
    "support": "mount",              # mount (monture équatoriale) | table
    "mount_travel_deg": 30.0,        # monture : rotation AD totale du cycle
    "mount_dir": "w",                # monture : sens de rotation AD (w | e)
    "mount_auto": True,              # monture : rotation par le guideur entre les poses
}


class PolarController:
    def __init__(self, mount: OnStep, busy=None) -> None:
        self.mount = mount
        self._busy = busy or (lambda: None)   # → texte si le guidage ou l'alignement occupe la monture
        self.settings = dict(DEFAULT_SETTINGS)
        try:
            self.settings.update(json.loads(SETTINGS_PATH.read_text()))
        except FileNotFoundError:
            pass
        except Exception:
            log.warning("réglages de mise en station illisibles (%s)", SETTINGS_PATH)
        self.state = PolarAlignmentState()
        self.state.n_captures = int(self.settings["n_captures"])
        self._lock = threading.Lock()
        self.solving = False
        self.error = ""
        self.last_solve: dict | None = None
        self._site: tuple[float, float, str] | None = None
        self._abort = threading.Event()
        self._auto_thread: threading.Thread | None = None
        self.auto_stage = ""
        self.auto_progress = 0.0
        self._need_rotate = False
        self._hint: tuple[float, float] | None = None     # AD, Déc J2000 de la dernière pose
        self._adj_thread: threading.Thread | None = None
        self._adj_stop = threading.Event()
        self._adj_jpeg: bytes | None = None
        self._track_restore = False
        self.adjust: dict = {}
        self.geometry: dict | None = None
        self.goto_state = ""

    # ── Réglages et lieu ─────────────────────────────────────────────────
    def update_settings(self, **kwargs) -> dict:
        for k, v in kwargs.items():
            if k in DEFAULT_SETTINGS and v is not None:
                self.settings[k] = v
        if not self.active:
            self.state.n_captures = int(self.settings["n_captures"])
        try:
            SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
            SETTINGS_PATH.write_text(json.dumps(self.settings, indent=1))
        except OSError:
            log.exception("réglages de mise en station non enregistrés")
        return dict(self.settings)

    def site(self, query: bool = True) -> tuple[float, float, str]:
        """(latitude, longitude Est, source) : lus sur la monture une fois par
        cycle (query), sinon ceux des réglages. L'état de la page ne
        l'interroge jamais : sans monture, chaque essai rescannerait les ports."""
        if self._site is None and query:
            try:
                info = self.mount.site_time()
                lat = parse_degrees(info["latitude"])
                lon = -parse_degrees(info["longitude"])     # LX200 : Est négatif
                self._site = (lat, lon, "monture")
            except (OnStepError, KeyError, TypeError) as e:
                log.info("lieu de la monture illisible (%s) : réglages", e)
                return float(self.settings["lat"]), float(self.settings["lon"]), "réglages"
        if self._site is None:
            return float(self.settings["lat"]), float(self.settings["lon"]), "réglages"
        return self._site

    @staticmethod
    def now_utc() -> datetime:
        return datetime.now(timezone.utc)

    # ── Support ──────────────────────────────────────────────────────────
    @property
    def is_mount(self) -> bool:
        return self.settings.get("support") == "mount"

    def travel_deg(self) -> float:
        return float(self.settings["mount_travel_deg"]) if self.is_mount else TABLE_TRAVEL_DEG

    def step_deg(self) -> float:
        return self.travel_deg() / max(1, self.state.n_captures - 1)

    def auto_enabled(self) -> bool:
        return self.is_mount and bool(self.settings.get("mount_auto"))

    @property
    def auto_running(self) -> bool:
        return self._auto_thread is not None and self._auto_thread.is_alive()

    @property
    def active(self) -> bool:
        """La mise en station occupe la caméra ou la monture."""
        return (self.auto_running or self.solving or self.goto_state == "running"
                or (self._adj_thread is not None and self._adj_thread.is_alive()))

    def _check_free(self) -> None:
        busy = self._busy()
        if busy:
            raise RuntimeError(busy)

    # ── Monture ──────────────────────────────────────────────────────────
    def _rotate_ra(self, deg: float, direction: str) -> float:
        """Tourne l'axe AD d'environ deg degrés (déclinaison inchangée),
        boucle fermée sur l'AD lue sur la monture. Rend l'angle parcouru."""
        st = self.mount.status()
        if st.get("mount_type") not in ("GEM", "FORK"):
            raise RuntimeError(f"monture {st.get('mount_type')} : rotation AD réservée aux montures équatoriales")
        ra0 = float(st["ra_h"])
        saved = self.mount.guide_rate_index()
        done, t0 = 0.0, time.monotonic()
        self.mount.move_start(direction, RA_ROTATE_RATE)
        try:
            while done < deg - 0.3:
                if self._abort.is_set():
                    raise RuntimeError("annulé")
                if time.monotonic() - t0 > RA_ROTATE_TIMEOUT_S:
                    raise RuntimeError(f"rotation AD trop lente ({done:.1f}° en {RA_ROTATE_TIMEOUT_S:.0f} s)")
                time.sleep(0.25)
                ra = float(self.mount.status()["ra_h"])
                done = abs(((ra - ra0) * 15.0 + 180.0) % 360.0 - 180.0)
                self.auto_progress = done
                if time.monotonic() - t0 > 8.0 and done < 0.2:
                    raise RuntimeError("l'axe AD ne tourne pas (limite de méridien ou d'horizon ?)")
        finally:
            try:
                self.mount.move_stop(direction)
            except OnStepError:
                self.mount.stop()
            if saved is not None:
                try:
                    self.mount.set_guide_rate_index(saved)
                except OnStepError:
                    pass
        time.sleep(1.0)   # amortir les vibrations avant la pose
        return abs(((float(self.mount.status()["ra_h"]) - ra0) * 15.0 + 180.0) % 360.0 - 180.0)

    # ── Cycle ────────────────────────────────────────────────────────────
    def start_cycle(self, verify: bool = False) -> None:
        if self.auto_running or self.solving:
            raise RuntimeError("cycle en cours : Annuler d'abord")
        self._check_free()
        self.stop_adjust()
        with self._lock:
            self.state.reset_cycle()
            self.state.n_captures = int(self.settings["n_captures"])
            self.state.is_verify = verify
            self.state.phase = Phase.VERIFY if verify else Phase.CAPTURING
            self.error = ""
        self._need_rotate = False
        self._hint = None
        self._site = None      # relu sur la monture
        if self.auto_enabled():
            self.resume_auto()

    def resume_auto(self) -> None:
        """Monture : enchaîne seul rotation AD → pose jusqu'à la fin du cycle
        (aussi pour reprendre après une pose non résolue)."""
        if not self.auto_enabled():
            raise RuntimeError("rotation automatique indisponible (support monture)")
        if self.state.phase not in (Phase.CAPTURING, Phase.VERIFY):
            raise RuntimeError("pas de cycle de poses en cours")
        if self.auto_running or self.solving:
            raise RuntimeError("déjà en cours")
        self._check_free()
        self._abort.clear()
        self.error = ""
        self._auto_thread = threading.Thread(target=self._auto_worker, daemon=True, name="polar-auto")
        self._auto_thread.start()

    def _auto_worker(self) -> None:
        try:
            while self.state.phase in (Phase.CAPTURING, Phase.VERIFY) and not self._abort.is_set():
                if self._need_rotate:
                    self.auto_stage, self.auto_progress = "rotation", 0.0
                    self._rotate_ra(self.step_deg(), self.settings["mount_dir"])
                    self._need_rotate = False
                if self._abort.is_set():
                    break
                self.auto_stage = "pose"
                self.error = ""
                self.solving = True
                self._capture_worker()        # remet solving à False
                if self.error:
                    break                     # pose non résolue : « Reprendre » la refait
        except Exception as exc:
            if not self._abort.is_set():
                log.exception("cycle automatique de mise en station en échec")
                self.error = str(exc)
        finally:
            self.auto_stage, self.auto_progress = "", 0.0

    def cancel(self) -> None:
        self.stop_adjust()
        self._abort.set()
        self._need_rotate = False
        with self._lock:
            self.state.reset_cycle()
            self.state.phase = Phase.SETUP
            self.error = ""

    def set_phase(self, name: str) -> None:
        phase = {"setup": Phase.SETUP, "result": Phase.RESULT, "adjust": Phase.ADJUST}[name]
        if phase in (Phase.RESULT, Phase.ADJUST) and self.state.result is None:
            raise RuntimeError("aucun résultat")
        if phase == Phase.ADJUST:
            self.start_adjust()
            return
        self.stop_adjust()
        self.state.phase = phase

    def capture(self) -> None:
        if self.solving:
            raise RuntimeError("résolution déjà en cours")
        if self.state.phase not in (Phase.CAPTURING, Phase.VERIFY):
            raise RuntimeError("pas de cycle de poses en cours")
        if self.auto_running:
            raise RuntimeError("cycle automatique en cours")
        self._check_free()
        self.solving = True
        self.error = ""
        threading.Thread(target=self._capture_worker, daemon=True, name="polar-solve").start()

    def _capture_worker(self) -> None:
        try:
            res = solver.solve_for_polar(self._hint)
            self.last_solve = {k: res.get(k) for k in ("solved", "message", "solve_s", "n_matches",
                                                       "n_stars", "field_deg")}
            if not res["solved"]:
                self.error = res["message"]
                return
            if self.state.phase not in (Phase.CAPTURING, Phase.VERIFY):
                return                       # cycle annulé pendant la résolution
            self._hint = (res["ra_j2000"], res["dec_j2000"])
            self.add_solved(res["ra"], res["dec"], res["utc"])
            self._need_rotate = True
        except Exception as exc:
            log.exception("pose de mise en station en échec")
            self.error = str(exc)
        finally:
            self.solving = False

    def add_solved(self, ra_deg: float, dec_deg: float, t_utc: datetime | None = None) -> None:
        """Enregistre une pose résolue (coordonnées de la date). Aussi pour les essais."""
        with self._lock:
            self.state.add_capture(Capture(ra_deg=ra_deg, dec_deg=dec_deg,
                                           timestamp_utc=t_utc or self.now_utc(), imu_state=None))
            if self.state.is_cycle_complete():
                self._finish_cycle()

    def _finish_cycle(self) -> None:
        lat, lon, _ = self.site()
        result = compute_axis(self.state.captures, lat, lon)
        self.state.result = result
        self.state.history.append(result)
        last = self.state.captures[-1]
        self.geometry = knob_geometry(radec_to_local(last.ra_deg, last.dec_deg, last.timestamp_utc, lat, lon))
        self.state.phase = Phase.RESULT
        log.info("mise en station : erreur %.1f′ (hauteur %+.1f′, azimut %+.1f′), %d poses",
                 result.total_error_arcmin, result.delta_alt_arcmin, result.delta_az_arcmin, result.n_captures)

    # ── Réglage sur l'image ──────────────────────────────────────────────
    def start_adjust(self) -> None:
        if self.state.result is None:
            raise RuntimeError("aucun résultat")
        if self.auto_running or self.solving:
            raise RuntimeError("cycle en cours")
        self._check_free()
        if self._adj_thread is not None and self._adj_thread.is_alive():
            self.state.phase = Phase.ADJUST
            return
        self._adj_stop.clear()
        self._adj_jpeg = None
        self.adjust = {"ref": False, "solves": 0, "error": "", "tracking": ""}
        self.state.phase = Phase.ADJUST
        self._adj_thread = threading.Thread(target=self._adjust_worker, daemon=True, name="polar-adjust")
        self._adj_thread.start()

    def stop_adjust(self) -> None:
        self._adj_stop.set()
        t = self._adj_thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=40)
        self._adj_thread = None
        self._restore_tracking()

    def _stop_tracking(self) -> None:
        """Monture : le champ ne doit bouger que par les vis → suivi coupé
        pendant le réglage (rétabli en sortant). Table : arrêtée par l'utilisateur."""
        if not self.is_mount:
            return
        try:
            if self.mount.status().get("tracking"):
                self.mount.tracking(False)
                self._track_restore = True
                self.adjust["tracking"] = "stopped"
            else:
                self.adjust["tracking"] = "off"
        except OnStepError as exc:
            log.warning("suivi de la monture non coupé : %s", exc)
            self.adjust["tracking"] = "manual"

    def _restore_tracking(self) -> None:
        if self._track_restore:
            try:
                self.mount.tracking(True)
            except OnStepError as exc:
                log.warning("suivi de la monture non rétabli : %s", exc)
        self._track_restore = False

    def _adjust_worker(self) -> None:
        lat, lon, _ = self.site()
        axis0 = axis_vector(self.state.result)
        ref = None
        hint = self._hint
        self._stop_tracking()
        if self.adjust.get("tracking") == "stopped":
            time.sleep(2.0)   # la monture s'immobilise
        while not self._adj_stop.is_set():
            t0 = time.perf_counter()
            try:
                res = solver.solve_for_polar(hint)
                if self._adj_stop.is_set():
                    break
                if not res["solved"]:
                    self.adjust["error"] = res["message"]
                    self._adj_stop.wait(1.0)
                    continue
                hint = (res["ra_j2000"], res["dec_j2000"])
                t_img = res["utc"]
                c = radec_to_local(res["ra"], res["dec"], t_img, lat, lon)
                if ref is None:
                    geo = knob_geometry(c)
                    self.adjust["geometry"] = geo
                    if not geo["ok"]:
                        # Les deux vis y déplacent le champ dans la même direction :
                        # leur rotation n'est pas mesurable, les valeurs seraient fausses
                        self.adjust["error"] = ("champ défavorable : "
                                                + ("la vis de hauteur" if geo["alt"] < geo["az"] else "la vis d'azimut")
                                                + " n'y déplace presque pas les étoiles")
                        self.adjust["blocked"] = True
                        break
                    ref = c
                d_alt_k, d_az_k = measure_knobs(ref, c)
                axis = knob_rotation(d_alt_k, d_az_k) @ axis0
                e_alt, e_az, total = axis_errors(axis, lat)
                need = correction_needed(axis, lat)
                hints = self._hints(e_alt, e_az)
                img = cv2.cvtColor(res["image"], cv2.COLOR_GRAY2BGR)
                self._adj_jpeg = self._draw_adjust(img, res["wcs"], t_img, (lat, lon), need,
                                                   (e_alt, e_az, total), hints)
                self.adjust.update({
                    "ref": True, "error": "", "solves": self.adjust["solves"] + 1,
                    "delta_alt_arcmin": round(e_alt, 2), "delta_az_arcmin": round(e_az, 2),
                    "total_arcmin": round(total, 2), "alt_hint": hints[0], "az_hint": hints[1],
                    "turned_alt_arcmin": round(d_alt_k * 60, 1), "turned_az_arcmin": round(d_az_k * 60, 1),
                    "cycle_s": round(time.perf_counter() - t0, 1)})
            except Exception as exc:
                log.exception("réglage sur l'image : pose en échec")
                self.adjust["error"] = str(exc)
                if self._adj_stop.wait(2.0):
                    break

    def _draw_adjust(self, img, wcs, t, site, need, errs, hints) -> bytes | None:
        """Image résolue + étoile repère (la plus brillante près du centre),
        cible où elle doit arriver une fois les vis tournées, et les deux
        composantes : vis de hauteur, vis d'azimut."""
        lat, lon = site
        h, w = img.shape[:2]
        out = img.copy()
        u = max(1, round(w / 900))   # épaisseurs et textes à l'échelle de l'image
        gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (0, 0), 1.5)
        y0, y1, x0, x1 = h // 4, 3 * h // 4, w // 4, 3 * w // 4
        _, mx, _, loc = cv2.minMaxLoc(gray[y0:y1, x0:x1])
        star = (loc[0] + x0, loc[1] + y0) if mx > np.median(gray) + 25 else (w // 2, h // 2)
        ra, dec = pixel_to_sky(star[0], star[1], wcs)
        sv = radec_to_local(ra, dec, t, lat, lon)

        def target(d_alt, d_az):
            # Le support tourne de R : l'étoile (fixe) apparaît là où R⁻¹·s était
            v = knob_rotation(d_alt, d_az).T @ sv
            return sky_to_pixel(*local_to_radec(v, t, lat, lon), wcs)

        def clip(p):
            # Cible hors champ : flèche arrêtée au bord, dans la bonne direction
            if p is None:
                return None
            dx, dy = p[0] - star[0], p[1] - star[1]
            fx = min(1.0, (w - 8 - star[0]) / dx) if dx > 0 else min(1.0, (star[0] - 8) / -dx) if dx < 0 else 1.0
            fy = min(1.0, (h - 8 - star[1]) / dy) if dy > 0 else min(1.0, (star[1] - 8) / -dy) if dy < 0 else 1.0
            k = max(0.0, min(fx, fy))
            return (int(round(star[0] + dx * k)), int(round(star[1] + dy * k))), k < 1.0

        e_alt, e_az, total = errs
        col = (100, 200, 60) if total < 5 else (50, 150, 220) if total < 15 else (70, 70, 220)   # BGR
        font = cv2.FONT_HERSHEY_SIMPLEX
        for (d_alt, d_az), c, label in (((need[0], 0.0), (255, 200, 0), f"hauteur {e_alt:+.1f}'"),
                                        ((0.0, need[1]), (255, 0, 200), f"azimut {e_az:+.1f}'")):   # BGR
            r = clip(target(d_alt, d_az))
            if r and abs(d_alt) + abs(d_az) > 1 / 600:
                p, cut = r
                cv2.arrowedLine(out, star, p, c, 2 * u, cv2.LINE_AA, tipLength=0.08)
                cv2.putText(out, label + (" (hors champ)" if cut else ""), (p[0] + 6 * u, p[1] - 6 * u),
                            font, 0.5 * u, c, u, cv2.LINE_AA)
        r = clip(target(*need))
        if r:
            p, _ = r
            cv2.circle(out, p, 14 * u, col, 2 * u, cv2.LINE_AA)
            cv2.drawMarker(out, p, col, cv2.MARKER_CROSS, 40 * u, u, cv2.LINE_AA)
        cv2.circle(out, star, 10 * u, (255, 255, 255), u, cv2.LINE_AA)
        lines = [(f"Erreur restante {total:.1f}'", col[::-1]),
                 (f"Hauteur {e_alt:+.1f}'  {hints[0]}", (0, 200, 255)),
                 (f"Azimut {e_az:+.1f}'  {hints[1]}", (200, 0, 255)),
                 ("Amener l'étoile cerclée dans la cible", (240, 240, 240))]
        from PIL import Image, ImageDraw, ImageFont
        pil = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
        dr = ImageDraw.Draw(pil)
        path = next((p for p in FONT_PATHS if os.path.exists(p)), None)
        f = ImageFont.truetype(path, 16 * u) if path else ImageFont.load_default()
        for i, (txt, rgb) in enumerate(lines):
            dr.text((10 * u, (8 + 22 * i) * u), txt, font=f, fill=rgb, stroke_width=3 * u, stroke_fill=(0, 0, 0))
        out = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buf.tobytes() if ok else None

    def adjust_jpeg(self) -> bytes | None:
        return self._adj_jpeg

    def goto_pole(self) -> None:
        """Monture : GoTo vers la Polaire (les deux vis y déplacent bien le champ)."""
        if not self.is_mount:
            raise RuntimeError("GoTo réservé à la monture")
        if self.goto_state == "running":
            raise RuntimeError("GoTo déjà en cours")
        self._check_free()
        self.stop_adjust()
        if self.state.result is not None:
            self.state.phase = Phase.RESULT
        ra, dec = polaris_position(self.now_utc())      # coordonnées de la date
        self.goto_state = "running"
        self._abort.clear()

        def run():
            try:
                self.mount.goto(ra / 15.0, dec)
                self.mount.wait_goto_done(abort=self._abort.is_set)
                time.sleep(2.0)   # amortir les vibrations
                self.goto_state = "done"
            except Exception as exc:
                log.warning("GoTo Polaire : %s", exc)
                self.goto_state = f"erreur : {exc}"
        threading.Thread(target=run, daemon=True, name="polar-goto").start()

    def shutdown(self) -> None:
        self._abort.set()
        self.stop_adjust()

    # ── État pour la page ────────────────────────────────────────────────
    def _result_dict(self, r) -> dict:
        d = asdict(r)
        d["timestamp"] = r.timestamp.isoformat()
        d["alt_hint"], d["az_hint"] = self._hints(r.delta_alt_arcmin, r.delta_az_arcmin)
        return d

    def _hints(self, d_alt: float, d_az: float) -> tuple[str, str]:
        if self.is_mount:   # vis de réglage de la monture plutôt que pieds de la table
            return (("↓ Baisser l'axe polaire" if d_alt > 0 else "↑ Lever l'axe polaire") + " (vis de hauteur)",
                    ("← Tourner l'axe vers l'Ouest" if d_az > 0 else "→ Tourner l'axe vers l'Est") + " (vis d'azimut)")
        return direction_hint(d_az, d_alt)

    def status(self) -> dict:
        st = self.state
        now = self.now_utc()
        lat, lon, site_src = self.site(query=False)
        _, polaris_dec = polaris_position(now)
        return {
            "phase": {Phase.IDLE: "setup", Phase.VERIFY: "capturing"}.get(st.phase, st.phase.name.lower()),
            "is_verify": st.is_verify,
            "n_captures": st.n_captures, "done": len(st.captures), "step_deg": round(self.step_deg(), 1),
            "captures": [{"ra": round(c.ra_deg, 4), "dec": round(c.dec_deg, 4), "t": c.timestamp_utc.isoformat()}
                         for c in st.captures],
            "solving": self.solving, "error": self.error, "last_solve": self.last_solve,
            "support": "mount" if self.is_mount else "table", "travel_deg": round(self.travel_deg(), 1),
            "auto": {"enabled": self.auto_enabled(), "running": self.auto_running,
                     "stage": self.auto_stage, "progress_deg": round(self.auto_progress, 1)},
            "result": None if st.result is None else self._result_dict(st.result),
            "history": [self._result_dict(r) for r in st.history[:-1]],
            "adjust": dict(self.adjust) if st.phase == Phase.ADJUST else None,
            "geometry": self.geometry,
            "goto": {"available": self.is_mount, "state": self.goto_state},
            "polaris": {"ha_deg": round(polaris_hour_angle_deg(now, lon), 3),
                        "rho_arcmin": round((90.0 - polaris_dec) * 60.0, 2)},
            "site": {"lat": round(lat, 4), "lon": round(lon, 4), "source": site_src},
            "utc": now.isoformat(timespec="seconds"),
            "focal_mm": solver.GUIDE_FOCAL_MM,
            "settings": dict(self.settings),
        }
