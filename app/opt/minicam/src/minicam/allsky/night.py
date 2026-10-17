"""Traitement allsky d'une séquence timelapse sur la carte.

- Pendant la séquence : détection des traînées (satellites, météores,
  avions) sur chaque image enregistrée -> <session>/streaks.json et une
  vignette par traînée dans <session>/streaks/ (exemples à étiqueter pour un
  futur classifieur NPU).
- À la fin : timelapse MP4 par le moteur d'AllskyStudio (même rendu que sur
  le PC), avec débruitage NPU en option, en tâche de fond à basse priorité,
  une séquence à la fois -> <session>/timelapse.mp4 ; état dans
  session_info.json (« video » : queued / running / done / error).

Réglages du rendu : /var/lib/minicam/allsky_settings.json s'il existe (copie
de ~/.config/allsky_app/settings.json du PC), sinon ceux de
engine.DEFAULT_SETTINGS.
"""
from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from minicam.allsky import engine
from minicam.allsky.streaks import StreakDetector

log = logging.getLogger(__name__)

ALLSKY_APP = Path(__file__).resolve().parents[3] / "allsky" / "allsky_app.py"
NPU_MODEL = Path(__file__).resolve().parents[3] / "npu" / "dncnn.nb"
SETTINGS = Path("/var/lib/minicam/allsky_settings.json")

_CV2_BAYER_BGR = {"RGGB": cv2.COLOR_BayerBG2BGR, "BGGR": cv2.COLOR_BayerRG2BGR,
                  "GRBG": cv2.COLOR_BayerGB2BGR, "GBRG": cv2.COLOR_BayerGR2BGR}


def npu_model_available() -> bool:
    return NPU_MODEL.exists() and os.path.exists("/dev/vipcore")


def _update_info(session_dir: Path, **kv) -> None:
    f = session_dir / "session_info.json"
    try:
        info = json.loads(f.read_text()) if f.exists() else {}
    except Exception:
        info = {}
    info.update(kv)
    f.write_text(json.dumps(info))


class NightSession:
    def __init__(self, session_dir: Path, bayer: str, options: dict) -> None:
        self.dir = session_dir
        self.bayer = bayer
        self.video = bool(options.get("allsky_video"))
        self.denoise = bool(options.get("allsky_denoise")) and npu_model_available()
        self.streaks = bool(options.get("allsky_streaks"))
        self.detector = StreakDetector() if self.streaks else None
        self.found: list[dict] = []
        self._lock = threading.Lock()
        _update_info(session_dir, allsky={"video": self.video, "denoise": self.denoise,
                                          "streaks": self.streaks})

    def on_frame(self, idx: int, raw: np.ndarray | None = None, bgr: np.ndarray | None = None) -> None:
        """Image enregistrée : RAW uint16 (Bayer) ou BGR 8 bits."""
        if self.detector is None:
            return
        try:
            img = bgr if bgr is not None else cv2.cvtColor(raw, _CV2_BAYER_BGR[self.bayer])
            with self._lock:
                streaks = self.detector.add(img)
            if not streaks:
                return
            (self.dir / "streaks").mkdir(exist_ok=True)
            for k, s in enumerate(streaks):
                name = f"{idx:08d}_{k}_{s.kind}.jpg"
                c = s.crop.astype(np.float32)
                lo, hi = np.percentile(c, (1, 99.8))
                c = np.clip((c - lo) / max(hi - lo, 1e-6), 0, 1) ** 0.5
                cv2.imwrite(str(self.dir / "streaks" / name), (c * 255).astype(np.uint8),
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
                self.found.append(dict(frame=idx, kind=s.kind, crop=name,
                                       x1=s.x1, y1=s.y1, x2=s.x2, y2=s.y2,
                                       length=round(s.length), angle=round(s.angle, 1),
                                       brightness=round(s.brightness, 1),
                                       profile_cv=round(s.profile_cv, 2), gaps=round(s.gaps, 2),
                                       continues=s.continues))
            (self.dir / "streaks.json").write_text(json.dumps(self.found))
        except Exception:
            log.exception("[allsky] traînées, image %d", idx)

    def finish(self) -> None:
        counts: dict[str, int] = {}
        for s in self.found:
            counts[s["kind"]] = counts.get(s["kind"], 0) + 1
        _update_info(self.dir, streak_counts=counts,
                     disturbed_frames=self.detector.disturbed if self.detector else 0)
        if self.video:
            queue_video(self.dir, self.bayer, self.denoise)


# --- montage vidéo : une file, un thread à basse priorité ------------------
_jobs: queue.Queue = queue.Queue()
_worker: threading.Thread | None = None
_app = None


def queue_video(session_dir: Path, bayer: str, denoise: bool) -> None:
    global _worker
    _update_info(session_dir, video="queued")
    _jobs.put((session_dir, bayer, denoise))
    if _worker is None or not _worker.is_alive():
        _worker = threading.Thread(target=_video_worker, name="allsky-video", daemon=True)
        _worker.start()


def _video_worker() -> None:
    global _app
    # nice 10 pour ce thread et ceux qu'il crée (pools d'AllskyStudio, ffmpeg)
    try:
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
    except OSError:
        pass
    while True:
        session_dir, bayer, denoise = _jobs.get()
        t0 = time.monotonic()
        model = None
        try:
            if _app is None:
                _app = engine.load(str(ALLSKY_APP))
            settings = json.loads(SETTINGS.read_text()) if SETTINGS.exists() else {}
            # l'ordre Bayer est celui du capteur branché, jamais celui des
            # réglages copiés du PC (faits pour un autre capteur peut-être)
            settings["fits_pattern"] = bayer
            settings["fits_bayer"] = True
            settings.setdefault("video_codec", "H.264 (compatible partout)")
            if denoise:
                from minicam.allsky.npu import NbgModel
                model = NbgModel(str(NPU_MODEL))
            _update_info(session_dir, video="running")
            out = session_dir / "timelapse.mp4"
            engine.night_video(_app, engine.frames_dir(str(session_dir)), str(out),
                               settings, denoise=model)
            _update_info(session_dir, video="done", video_s=round(time.monotonic() - t0, 1))
            log.info("[allsky] %s : vidéo en %.0f s", out, time.monotonic() - t0)
        except Exception as e:
            log.exception("[allsky] vidéo de %s", session_dir)
            _update_info(session_dir, video="error", video_error=str(e)[:300])
        finally:
            if model is not None:
                model.close()
