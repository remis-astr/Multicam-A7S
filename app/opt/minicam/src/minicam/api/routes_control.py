from __future__ import annotations

import asyncio
import glob
import json
import logging
import os
import subprocess
import time
import urllib.request
from pathlib import Path

from fastapi import Request, APIRouter, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Any

from minicam.api.routes_guide import guide_source_host
from minicam.api.routes_preview import start_capture_loop
from minicam.api.routes_timelapse import run_timelapse
from minicam.config import load_config, read_state, write_state

log = logging.getLogger(__name__)
router = APIRouter()



def _health() -> dict[str, Any]:
    """Température du processeur et alarme de sous-tension du Pi (barre
    d'état de l'interface) ; None si le noyau ne les expose pas."""
    out: dict[str, Any] = {"cpu_temp_c": None, "undervoltage": None}
    try:
        out["cpu_temp_c"] = round(int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000, 1)
    except (OSError, ValueError):
        pass
    for hw in Path("/sys/class/hwmon").glob("hwmon*"):
        try:
            if (hw / "name").read_text().strip() == "rpi_volt":
                out["undervoltage"] = (hw / "in0_lcrit_alarm").read_text().strip() == "1"
        except OSError:
            pass
    return out


def _handle(camera: Any, msg: dict[str, Any], app: Any = None) -> dict[str, Any] | None:
    cmd = msg.get("cmd")
    if cmd == "ping":
        return {"cmd": "pong"}
    if cmd == "set_gain":
        camera.set_gain(float(msg["value"]))
        return {"cmd": "ack", "gain": camera.gain}
    if cmd == "set_exposure":
        camera.set_exposure_ms(float(msg["value_ms"]))
        return {"cmd": "ack", "exposure_us": camera.exposure_us, "exposure_ms": camera.exposure_us / 1000}
    if cmd == "set_wb":
        camera.set_wb(float(msg["red"]), float(msg["blue"]))
        return {"cmd": "ack", "wb_red": camera.wb_red, "wb_blue": camera.wb_blue}
    if cmd == "set_wb_auto":
        camera.set_wb_auto(bool(msg["value"]))
        return {"cmd": "ack", "wb_auto": camera.wb_auto, "wb_red": camera.wb_red, "wb_blue": camera.wb_blue}
    if cmd == "set_tone_curve":
        try:
            camera.set_tone_curve(str(msg["value"]))
        except ValueError as e:
            return {"cmd": "error", "detail": str(e)}
        return {"cmd": "ack", "tone_curve": camera.tone_curve}
    if cmd == "set_sky_level":
        camera.set_sky_level(float(msg["value"]))
        return {"cmd": "ack", "sky_level": camera.sky_level}
    if cmd == "set_sky_pct":
        camera.set_sky_pct(float(msg["value"]))
        return {"cmd": "ack", "sky_pct": camera.sky_pct}
    if cmd == "set_isp":
        camera.set_isp_controls(
            float(msg.get("contrast",        camera.contrast)),
            float(msg.get("sharpness",       camera.sharpness)),
            float(msg.get("saturation",      camera.saturation)),
            float(msg.get("brightness",      camera.brightness)),
            int(msg.get("noise_reduction",   camera.noise_reduction)),
        )
        return {
            "cmd": "ack",
            "contrast": camera.contrast,
            "sharpness": camera.sharpness,
            "saturation": camera.saturation,
            "brightness": camera.brightness,
            "noise_reduction": camera.noise_reduction,
        }
    if cmd == "set_mode":
        try:
            camera.set_mode(str(msg["value"]))
        except ValueError as e:
            return {"cmd": "error", "detail": str(e)}
        return {"cmd": "ack", "raw_mode": camera.raw_mode}
    if cmd == "status":
        resp = {"cmd": "status", **camera.status()}
        resp["camera_error"] = getattr(app.state, "camera_error", None) if app is not None else None
        return resp
    if cmd == "start_indi":
        if app is None:
            return {"cmd": "error", "detail": "no app context"}
        if app.state.indi_mode:
            return {"cmd": "error", "detail": "INDI already running"}
        asyncio.create_task(_start_indi(app))
        return {"cmd": "ack", "detail": "INDI starting"}
    if cmd == "stop_indi":
        if app is None:
            return {"cmd": "error", "detail": "no app context"}
        if not app.state.indi_mode:
            return {"cmd": "error", "detail": "INDI not running"}
        asyncio.create_task(_stop_indi(app))
        return {"cmd": "ack", "detail": "INDI stopping"}
    if cmd == "indi_status":
        running = app.state.indi_mode if app else False
        return {"cmd": "indi_status", "running": running}
    if cmd == "start_timelapse":
        if app is None:
            return {"cmd": "error", "detail": "no app context"}
        if getattr(app.state, "tl_running", False):
            return {"cmd": "error", "detail": "timelapse already running"}
        if app.state.indi_mode:
            return {"cmd": "error", "detail": "INDI mode active"}
        app.state.tl_task = asyncio.create_task(run_timelapse(camera, app, msg))
        return {"cmd": "ack", "detail": "timelapse started"}
    if cmd == "stop_timelapse":
        if app:
            app.state.tl_running = False
            if app.state.tl_task:
                app.state.tl_task.cancel()
        return {"cmd": "ack", "detail": "stop requested"}
    if cmd == "timelapse_status":
        running = getattr(app.state, "tl_running", False) if app else False
        session = getattr(app.state, "tl_session", None) if app else None
        return {"cmd": "tl_status", "running": running, "session": session}
    return {"cmd": "error", "detail": f"unknown command: {cmd}"}



async def _start_indi(app: Any) -> None:
    loop = asyncio.get_event_loop()
    try:
        if app.state.capture_task:
            app.state.capture_task.cancel()
            app.state.capture_task = None
        await loop.run_in_executor(None, app.state.camera.close)
        log_file = open("/tmp/indiserver.log", "w")
        proc = await asyncio.create_subprocess_exec(
            "/usr/bin/indiserver", "-v", "/home/admin/.local/bin/indi_pylibcamera",
            stdout=log_file,
            stderr=log_file,
        )
        app.state.indi_proc = proc
        app.state.indi_mode = True
        await _broadcast(app, {"cmd": "indi_started"})
        log.info("INDI server started (pid %d)", proc.pid)
    except Exception as e:
        log.error("INDI start error: %s", e)
        await _broadcast(app, {"cmd": "indi_error", "detail": str(e)})
        try:
            await loop.run_in_executor(None, app.state.camera.open)
            start_capture_loop(app)
        except Exception:
            pass


async def _stop_indi(app: Any) -> None:
    loop = asyncio.get_event_loop()
    try:
        if app.state.indi_proc:
            try:
                app.state.indi_proc.terminate()
                await asyncio.wait_for(app.state.indi_proc.wait(), timeout=5.0)
            except (ProcessLookupError, asyncio.TimeoutError):
                try:
                    app.state.indi_proc.kill()
                    await asyncio.wait_for(app.state.indi_proc.wait(), timeout=3.0)
                except Exception:
                    pass
            app.state.indi_proc = None
        app.state.indi_mode = False

        # Le kernel peut mettre quelques secondes à libérer le device camera
        # après la fin du process indiserver — on attend puis on retente.
        await asyncio.sleep(2.0)
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                await loop.run_in_executor(None, app.state.camera.open)
                last_exc = None
                break
            except Exception as e:
                last_exc = e
                log.warning("Camera reopen attempt %d/4 failed: %s", attempt + 1, e)
                await asyncio.sleep(1.5)
        if last_exc:
            raise last_exc

        start_capture_loop(app)
        await _broadcast(app, {"cmd": "indi_stopped"})
        log.info("INDI server stopped, camera reopened")
    except Exception as e:
        log.error("INDI stop error: %s", e)
        await _broadcast(app, {"cmd": "indi_error", "detail": str(e)})


async def _broadcast(app: Any, event: dict[str, Any]) -> None:
    for q in list(app.state.seq_subscribers):
        await q.put(event)



@router.get("/status")
async def status() -> dict[str, Any]:
    return {"ok": True}


def _zone_busy(app: Any) -> str | None:
    """Une réouverture de la caméra couperait ces travaux."""
    from minicam.api import routes_ser
    rec = routes_ser._rec
    if rec is not None and rec.state in ("recording", "flushing"):
        return "enregistrement SER en cours"
    if getattr(app.state, "tl_running", False):
        return "timelapse en cours"
    return None


@router.get("/api/gain_info")
async def gain_info(request: Request) -> JSONResponse:
    """Plafond du gain et bascule LCG/HCG du capteur (gain_badge.js)."""
    camera = request.app.state.camera
    return JSONResponse({"gain": camera.gain, "gain_max": camera.gain_max,
                         "hcg": camera.hcg_status(),
                         "hdr": camera.hdr if camera.profile.clear_hdr else None})


@router.post("/api/hdr")
async def set_hdr(request: Request) -> JSONResponse:
    """ClearHDR marche/arrêt (IMX585) : caméra rouverte."""
    body = await request.json()
    camera = request.app.state.camera
    busy = _zone_busy(request.app)
    if busy:
        return JSONResponse({"error": busy}, status_code=409)
    try:
        await asyncio.get_event_loop().run_in_executor(None, camera.set_hdr, bool(body.get("enabled")))
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    except Exception as e:  # noqa: BLE001 — caméra qui ne rouvre pas
        log.error("hdr : %s", e)
        return JSONResponse({"error": str(e)}, status_code=500)
    return JSONResponse({"hdr": camera.hdr, "gain": camera.gain, "gain_max": camera.gain_max})


@router.get("/api/sensor_zone")
async def sensor_zone(request: Request) -> JSONResponse:
    """Fenêtre du capteur (sensor_zone.js) ; null si le driver n'en a pas."""
    return JSONResponse(request.app.state.camera.zone_status())


@router.post("/api/sensor_zone/crop")
async def sensor_zone_crop(request: Request) -> JSONResponse:
    """Déplace la fenêtre pendant le flux, sans réouverture."""
    body = await request.json()
    camera = request.app.state.camera
    try:
        await asyncio.get_event_loop().run_in_executor(
            None, camera.set_crop, int(body.get("x", 0)), int(body.get("y", 0)))
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return JSONResponse(camera.zone_status())


@router.post("/api/sensor_zone/roi")
async def sensor_zone_roi(request: Request) -> JSONResponse:
    """Fenêtre libre (mode "zone") ou, avec "mode", retour à un mode fixe :
    caméra rouverte."""
    body = await request.json()
    camera = request.app.state.camera
    busy = _zone_busy(request.app)
    if busy:
        return JSONResponse({"error": busy}, status_code=409)
    loop = asyncio.get_event_loop()
    try:
        if body.get("mode"):
            await loop.run_in_executor(None, camera.set_mode, str(body["mode"]))
        else:
            await loop.run_in_executor(None, camera.set_zone, int(body["width"]), int(body["height"]),
                                       int(body.get("x", 0)), int(body.get("y", 0)))
    except (KeyError, ValueError) as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    except Exception as e:  # noqa: BLE001 — caméra qui ne rouvre pas
        log.error("sensor_zone/roi : %s", e)
        return JSONResponse({"error": str(e)}, status_code=500)
    return JSONResponse(camera.zone_status())


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/system/health")
async def system_health() -> dict[str, Any]:
    """Barre d'état de l'interface : interrogé toutes les ~15 s."""
    return _health()


# Cubie A7S : deux LED, verte "sys" (fixe) et bleue "user" (battement),
# écrites sans sudo grâce à la règle udev de multicam/system (groupe video).
# "off" les éteint toutes les deux (astro) ; "on" rend leur déclencheur
# d'origine. La verte sert aussi à lire l'état.
_A7S_LEDS = {
    "/sys/class/leds/radxa:green:sys": "default-on",
    "/sys/class/leds/radxa:blue:user": "heartbeat",
}
_LED_PATHS = [*_A7S_LEDS, "/sys/class/leds/ACT", "/sys/class/leds/led0"]


def _set_a7s_leds(on: bool) -> None:
    for path, trigger in _A7S_LEDS.items():
        with open(f"{path}/trigger", "w") as f:
            f.write(trigger if on else "none")
        if not on:
            with open(f"{path}/brightness", "w") as f:
                f.write("0")


def _led_sysfs() -> str | None:
    return next((p for p in _LED_PATHS if os.path.isdir(p)), None)


@router.get("/system/led")
async def system_led_status() -> JSONResponse:
    path = _led_sysfs()
    if path is None:
        return JSONResponse({"ok": False, "detail": "LED not found"}, status_code=404)
    try:
        brightness = open(f"{path}/brightness").read().strip()
        return JSONResponse({"ok": True, "on": brightness != "0"})
    except OSError as e:
        return JSONResponse({"ok": False, "detail": str(e)}, status_code=500)


@router.post("/system/led/{state}")
async def system_led_set(state: str) -> JSONResponse:
    if state not in ("on", "off"):
        return JSONResponse({"ok": False, "detail": "use 'on' or 'off'"}, status_code=400)
    path = _led_sysfs()
    if path is None:
        return JSONResponse({"ok": False, "detail": "LED not found"}, status_code=404)
    brightness = "1" if state == "on" else "0"
    if all(os.path.isdir(p) for p in _A7S_LEDS):
        try:
            _set_a7s_leds(state == "on")
        except OSError as e:
            return JSONResponse({"ok": False, "detail": str(e)}, status_code=500)
        log.info("LEDs set to %s", state)
        return JSONResponse({"ok": True, "on": state == "on"})
    try:
        subprocess.run(
            ["sudo", "sh", "-c", f"echo none > {path}/trigger && echo {brightness} > {path}/brightness"],
            check=True, capture_output=True,
        )
    except subprocess.CalledProcessError as e:
        return JSONResponse({"ok": False, "detail": e.stderr.decode().strip()}, status_code=500)
    log.info("LED set to %s", state)
    return JSONResponse({"ok": True, "on": state == "on"})


class _SensorBody(BaseModel):
    sensor: str


_SENSOR_TOOL = "/usr/local/sbin/minicam-select-sensor"
_SENSOR_LABELS = {
    "imx327": "IMX327 (Innomaker)", "imx462": "IMX462",
    "imx477": "IMX477 (caméra HQ)", "imx585": "IMX585 (Soho Enterprise)",
    "imx678": "IMX678", "imx662": "IMX662 (StarlightEye)",
}


def _sensor_overlays() -> tuple[str | None, list[str]]:
    """(capteur de l'overlay actif, capteurs dont l'overlay est installé)."""
    out = subprocess.run([_SENSOR_TOOL, "--list"], capture_output=True, text=True, timeout=10).stdout
    active, available = None, []
    for line in out.splitlines():
        name, _, state = line.partition(" ")
        if name in _SENSOR_LABELS:
            available.append(name)
            if state == "active":
                active = name
    return active, sorted(set(available), key=list(_SENSOR_LABELS).index)


@router.get("/system/sensor")
async def system_sensor_status(request: Request) -> JSONResponse:
    """Cubie A7S : le capteur est choisi par l'overlay du device tree, pris en
    compte au démarrage ; Multicam détecte ensuite le driver chargé."""
    try:
        active, available = _sensor_overlays()
    except (OSError, subprocess.SubprocessError) as e:
        return JSONResponse({"ok": False, "detail": f"{_SENSOR_TOOL} : {e}"}, status_code=500)
    camera = getattr(request.app.state, "camera", None)
    return JSONResponse({"ok": True, "sensor": getattr(camera, "sensor", None), "overlay": active,
                         "sensors": available, "labels": _SENSOR_LABELS,
                         "orientation": camera.orientation if camera else None})


class _OrientationBody(BaseModel):
    orientation: int


_FLIP_TOOL = "/usr/local/sbin/minicam-sensor-flip"


@router.post("/system/orientation")
async def system_orientation_set(request: Request, body: _OrientationBody) -> JSONResponse:
    """Orientation de l'image (0 normale, 1 miroir horizontal, 2 miroir
    vertical, 3 = 180°) faite par le capteur : paramètre flip du driver,
    gardé dans /etc/modprobe.d, puis caméra rouverte."""
    camera = request.app.state.camera
    base = camera.profile.flip_base
    if base is None:
        return JSONResponse({"ok": False, "detail": f"{camera.sensor} : orientation non disponible"},
                            status_code=400)
    if body.orientation not in range(4):
        return JSONResponse({"ok": False, "detail": "orientation 0 à 3"}, status_code=400)
    busy = _zone_busy(request.app)
    if busy:
        return JSONResponse({"ok": False, "detail": busy}, status_code=409)
    flip = body.orientation ^ base
    r = subprocess.run(["sudo", "-n", _FLIP_TOOL, camera.sensor, str(flip)],
                       capture_output=True, text=True, timeout=10)
    if r.returncode != 0:
        return JSONResponse({"ok": False, "detail": (r.stderr or r.stdout).strip()}, status_code=500)
    try:
        await asyncio.get_event_loop().run_in_executor(None, camera.reopen)
    except Exception as e:  # noqa: BLE001 — caméra qui ne rouvre pas
        log.error("orientation : %s", e)
        return JSONResponse({"ok": False, "detail": str(e)}, status_code=500)
    log.info("Orientation %d (flip %d)", body.orientation, flip)
    return JSONResponse({"ok": True, "orientation": camera.orientation})


@router.post("/system/sensor")
async def system_sensor_set(body: _SensorBody) -> JSONResponse:
    """Active l'overlay du capteur choisi puis éteint la carte : on change la
    caméra pendant que l'alimentation est coupée (pas de redémarrage logiciel)."""
    if body.sensor not in _SENSOR_LABELS:
        return JSONResponse({"ok": False, "detail": f"capteur inconnu : {body.sensor}"}, status_code=400)
    r = subprocess.run(["sudo", "-n", _SENSOR_TOOL, body.sensor], capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        return JSONResponse({"ok": False, "detail": (r.stderr or r.stdout).strip()}, status_code=500)
    asyncio.get_event_loop().call_later(2.0, lambda: subprocess.Popen(["sudo", "systemctl", "poweroff"]))
    log.info("Sensor switch to %s: overlay set, powering off", body.sensor)
    return JSONResponse({"ok": True, "sensor": body.sensor, "action": "poweroff"})


_ROLE_TOOL = "/usr/local/sbin/minicam-role"
_ROLES = ("main", "guide")


class _RoleBody(BaseModel):
    role: str


def _guider_port_open() -> bool:
    import socket
    try:
        with socket.create_connection(("127.0.0.1", 8080), timeout=0.5):
            return True
    except OSError:
        return False


@router.get("/system/role")
async def system_role_status() -> JSONResponse:
    """Rôle de la carte : caméra principale (point d'accès MULTICAM, guidage par
    le M8S ou par une Multicam A7S de guidage) ou caméra de guidage (guideur
    minicam-guider sur le port 8080, OnStep en USB, client de MULTICAM)."""
    if not os.path.exists(_ROLE_TOOL):
        return JSONResponse({"ok": True, "role": "main", "available": False,
                             "detail": "minicam-role absent (relancer app/install.sh)"})
    r = await asyncio.get_event_loop().run_in_executor(None, lambda: subprocess.run(
        [_ROLE_TOOL, "--status"], capture_output=True, text=True, timeout=10))
    role = r.stdout.strip() if r.stdout.strip() in _ROLES else "main"
    try:
        import serial  # noqa: F401 — pyserial, nécessaire au guideur
        serial_ok = True
    except ImportError:
        serial_ok = False
    ports = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))
    return JSONResponse({"ok": True, "role": role, "available": serial_ok,
                         "guider_running": role == "guide" and _guider_port_open(),
                         "serial_ports": ports,
                         **({} if serial_ok else {"detail": "pyserial absent (relancer app/install.sh)"})})


@router.post("/system/role")
async def system_role_set(body: _RoleBody) -> JSONResponse:
    """Change de rôle. Le Wi-Fi change aussitôt (le téléphone le perd) : la
    réponse part d'abord, le changement suit 1,5 s plus tard."""
    if body.role not in _ROLES:
        return JSONResponse({"ok": False, "detail": f"rôle inconnu : {body.role}"}, status_code=400)
    if not os.path.exists(_ROLE_TOOL):
        return JSONResponse({"ok": False, "detail": "minicam-role absent (relancer app/install.sh)"},
                            status_code=500)
    if body.role == "guide":
        state = read_state()
        if state.get("guide_source_host"):
            state["guide_source_host"] = ""      # plus de relais : le port 8080 est le guideur local
            write_state(state)
    asyncio.get_event_loop().call_later(1.5, lambda: subprocess.Popen(
        ["sudo", "-n", _ROLE_TOOL, body.role], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    log.info("Rôle %s demandé", body.role)
    wifi = ("point d'accès MULTICAM (192.168.4.1)" if body.role == "main" else
            "client de MULTICAM en 192.168.4.3, sinon point d'accès MULTICAM-GUIDE (192.168.5.1)")
    return JSONResponse({"ok": True, "role": body.role, "wifi": wifi})


@router.post("/system/reboot")
async def system_reboot() -> JSONResponse:
    # Cubie A7S : après un redémarrage logiciel, boot0 ne parle plus à la
    # carte SD (voir NOTES.md du dépôt A7S) — éteindre puis couper l'alimentation.
    return JSONResponse({"ok": False, "detail": "pas de redémarrage logiciel sur la Cubie A7S : "
                         "éteindre puis couper l'alimentation"}, status_code=501)
    asyncio.get_event_loop().call_later(1.0, lambda: subprocess.Popen(["sudo", "systemctl", "reboot"]))
    log.info("Reboot requested via HTTP")
    return JSONResponse({"ok": True, "action": "reboot"})


@router.post("/system/shutdown")
async def system_shutdown() -> JSONResponse:
    asyncio.get_event_loop().call_later(1.0, lambda: subprocess.Popen(["sudo", "systemctl", "poweroff"]))
    log.info("Shutdown requested via HTTP")
    return JSONResponse({"ok": True, "action": "shutdown"})


class _TimeBody(BaseModel):
    epoch_ms: int


# En mode hotspot (le Pi héberge son propre point d'accès Wi-Fi), il n'a
# jamais accès à Internet et ne peut donc jamais faire de synchro NTP — sans
# RTC matérielle, son horloge reste bloquée sur la dernière valeur connue.
# Le navigateur qui s'y connecte a en général l'heure correcte (téléphone en
# 4G, laptop synchronisé plus tôt), donc on la lui emprunte.
_CLOCK_SKEW_TOLERANCE_S = 5.0
# Heure reçue (ou confirmée) d'un navigateur depuis le démarrage : le M8S ne
# met la monture à l'heure que dans ce cas (sinon heure périmée du Pi).
_client_synced = False


@router.get("/system/name")
async def system_name() -> JSONResponse:
    return JSONResponse({"name": load_config()["ui"]["name"]})


@router.get("/system/time")
async def system_time_status() -> JSONResponse:
    synced = subprocess.run(
        ["timedatectl", "show", "-p", "NTPSynchronized", "--value"],
        capture_output=True, text=True,
    ).stdout.strip() == "yes"
    return JSONResponse({"ok": True, "synchronized": synced, "client_synced": _client_synced,
                         "epoch_ms": round(time.time() * 1000)})


def _usb_host_ip() -> str:
    """Hôte du lien USB (.1 du /24 de usb_ip : le M8S quand il y est relié),
    écrit par minicam-net-init ; 192.168.7.1 sur une carte qui ne l'a pas."""
    try:
        for line in Path("/run/minicam/net.env").read_text().splitlines():
            if line.startswith("HOST_IP="):
                return line.split("=", 1)[1].strip()
    except OSError:
        pass
    return "192.168.7.1"


def _notify_m8s(host: str | None = None) -> None:
    """Le M8S se recale sur sa caméra (puis la monture) sans attendre son
    cycle de 15 min : par le lien USB (hôte .1) ou, avec `host`, à l'adresse
    de la source de guidage (M8S joint en réseau, qui relaie sa caméra).
    Silencieux si aucun M8S n'écoute (Multicam reliée au PC)."""
    req = urllib.request.Request(f"http://{host or _usb_host_ip()}:8080/time/sync", method="POST")
    try:
        urllib.request.urlopen(req, timeout=10).read()
    except Exception as e:
        log.debug("M8S non prévenu de la mise à l'heure : %s", e)


def _forward_time(host: str, epoch_ms: int) -> dict:
    req = urllib.request.Request(
        f"http://{host}:8000/system/time", method="POST",
        data=json.dumps({"epoch_ms": epoch_ms}).encode(),
        headers={"Content-Type": "application/json"},
    )
    # 10 s : relayée par le M8S en Wi-Fi, la requête peut traîner ; avec 4 s
    # l'A7S signalait un échec alors que la caméra l'appliquait (19/11/2026).
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read())


@router.post("/system/time")
async def system_time_set(body: _TimeBody) -> JSONResponse:
    global _client_synced
    t_recv = time.monotonic()
    client_s = body.epoch_ms / 1000
    if abs(client_s - time.time()) <= _CLOCK_SKEW_TOLERANCE_S:
        resp = {"ok": True, "action": "unchanged"}
    else:
        try:
            subprocess.run(
                # A7S : script limité autorisé sans mot de passe (multicam/system)
                ["sudo", "/usr/local/sbin/minicam-settime", f"{client_s:.3f}"],
                check=True, capture_output=True,
            )
        except subprocess.CalledProcessError as e:
            return JSONResponse({"ok": False, "detail": e.stderr.decode().strip()}, status_code=500)
        log.info("System clock set from client browser to epoch %.3f", client_s)
        resp = {"ok": True, "action": "set", "epoch_ms": round(time.time() * 1000)}
    _client_synced = True
    host = guide_source_host()
    if not host:
        asyncio.get_event_loop().run_in_executor(None, _notify_m8s)
    # Caméra de guidage distante (routes_guide) : elle n'a pas d'horloge non
    # plus, et le M8S se recale sur elle. On lui passe l'heure du navigateur,
    # corrigée du temps écoulé depuis la réception.
    if host:
        fwd_ms = body.epoch_ms + round((time.monotonic() - t_recv) * 1000)
        try:
            r = await asyncio.get_event_loop().run_in_executor(None, _forward_time, host, fwd_ms)
            resp["guide_camera"] = r.get("action", "?")
        except Exception as e:
            log.warning("heure non transmise à la caméra guide %s : %s", host, e)
            resp["guide_camera"] = f"erreur : {e}"
        # Puis le M8S (même adresse, port 8080) se recale sur la caméra guide.
        asyncio.get_event_loop().run_in_executor(None, _notify_m8s, host)
    return JSONResponse(resp)


@router.websocket("/ws/control")
async def ws_control(websocket: WebSocket) -> None:
    await websocket.accept()
    camera = websocket.app.state.camera
    queue: asyncio.Queue = asyncio.Queue()
    websocket.app.state.seq_subscribers.append(queue)
    log.info("WS client connected")

    async def recv_loop() -> None:
        while True:
            try:
                raw = await websocket.receive_text()
            except WebSocketDisconnect:
                return
            except Exception as e:
                log.error("recv_loop receive error: %s", e)
                return
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send_text(json.dumps({"cmd": "error", "detail": "invalid json"}))
                continue
            try:
                resp = _handle(camera, msg, websocket.app)
            except Exception as e:
                log.error("_handle error for cmd=%r: %s", msg.get("cmd"), e)
                resp = {"cmd": "error", "detail": str(e)}
            if resp is not None:
                try:
                    await websocket.send_text(json.dumps(resp))
                except Exception as e:
                    log.error("recv_loop send error (cmd=%r): %s", msg.get("cmd"), e)
                    return

    async def push_loop() -> None:
        try:
            while True:
                event = await queue.get()
                await websocket.send_text(json.dumps(event))
        except Exception:
            pass

    recv_task = asyncio.create_task(recv_loop())
    push_task = asyncio.create_task(push_loop())
    await asyncio.wait({recv_task, push_task}, return_when=asyncio.FIRST_COMPLETED)
    recv_task.cancel()
    push_task.cancel()
    websocket.app.state.seq_subscribers.remove(queue)
    log.info("WS client disconnected")
