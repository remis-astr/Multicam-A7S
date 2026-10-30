"""Capture RAW V4L2 directe (VIN Allwinner, Cubie A7S), sans libcamera.

Même séquence d'ioctl que tools/rawcap/rawcap.c (et csi_test_mplane.c
d'Allwinner) : S_INPUT -> S_PARM (capturemode VIDEO) -> S_FMT MPLANE Bayer
-> REQBUFS/QBUF -> STREAMON -> DQBUF/QBUF.

Tampons en USERPTR : alloués ici (mémoire ordinaire, donc cachée), le VIN y
écrit par l'IOMMU et vb2 synchronise le cache au DQBUF. Les tampons MMAP du
VIN sont non cachés : copier une image 1080p y prend 5,9 ms contre 0,7 ms
(NOTES.md, 17/10). Repli sur MMAP si le driver refuse USERPTR.

Le VIN livre le RAW 12 bits sur 16 bits, aligné à droite (0..4095). Chaque
image est copiée dans un tableau numpy et le tampon rendu tout de suite au
driver : les appelants peuvent garder l'image aussi longtemps qu'ils veulent.

Pose et gain se règlent sur le subdev du capteur (/dev/v4l-subdevN), pas sur
/dev/video0 : avec l'ISP dans la chaîne, le VIN y renvoie EXPOSURE/GAIN vers
l'ISP, qui les ignore en RAW.

Tailles et numéros d'ioctl : aarch64, mesurés sur la carte (linux/videodev2.h).
"""
from __future__ import annotations

import ctypes
import fcntl
import mmap
import os
import select
import struct
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

VIDIOC_G_FMT = 0xC0D05604
VIDIOC_S_FMT = 0xC0D05605
VIDIOC_REQBUFS = 0xC0145608
VIDIOC_QUERYBUF = 0xC0585609
VIDIOC_QBUF = 0xC058560F
VIDIOC_DQBUF = 0xC0585611
VIDIOC_STREAMON = 0x40045612
VIDIOC_STREAMOFF = 0x40045613
VIDIOC_S_PARM = 0xC0CC5616
VIDIOC_S_INPUT = 0xC0045627
VIDIOC_G_CTRL = 0xC008561B
VIDIOC_S_CTRL = 0xC008561C

V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE = 9
V4L2_MEMORY_MMAP = 1
V4L2_MEMORY_USERPTR = 2
V4L2_FIELD_NONE = 1
V4L2_MODE_VIDEO = 0x0002  # include/uapi/media/sunxi_camera_v2.h

V4L2_CID_EXPOSURE = 0x00980911
V4L2_CID_GAIN = 0x00980913
V4L2_CID_ANALOGUE_GAIN = 0x009E0903

FOURCC = {
    "RGGB": 0x32314752,  # 'RG12'
    "BGGR": 0x32314742,  # 'BG12'
    "GRBG": 0x32314142,  # 'BA12'
    "GBRG": 0x32314247,  # 'GB12'
}
# RAW10 (modes binnés de l'IMX477) : livré lui aussi sur 16 bits, 0..1023
FOURCC10 = {
    "RGGB": 0x30314752,  # 'RG10'
    "BGGR": 0x30314742,  # 'BG10'
    "GRBG": 0x30314142,  # 'BA10'
    "GBRG": 0x30314247,  # 'GB10'
}


def find_sensor(names) -> str | None:
    """Premier capteur de `names` dont le subdev V4L2 existe (le driver de
    l'A7S s'appelle <capteur>_mipi, chargé selon l'overlay actif)."""
    for name in names:
        if find_subdev(name + "_mipi"):
            return name
    return None

_FMT_SIZE = 208
_PARM_SIZE = 204
_BUF_SIZE = 88
_PLANE_SIZE = 64
_PAGE = 4096


def find_subdev(prefix: str) -> str | None:
    """/dev/v4l-subdevN dont le nom commence par `prefix` (ex. "imx327")."""
    for name in sorted(Path("/sys/class/video4linux").glob("v4l-subdev*/name")):
        try:
            if name.read_text().startswith(prefix):
                return "/dev/" + name.parent.name
        except OSError:
            pass
    return None


def _ioctl(fd: int, req: int, buf) -> None:
    while True:
        try:
            fcntl.ioctl(fd, req, buf)
            return
        except InterruptedError:
            continue


def set_subdev_ctrl(subdev: str, cid: int, value: int) -> None:
    """Contrôle du capteur hors flux (taille de la fenêtre libre : le driver
    la refuse pendant le flux, et le VIN la lit au S_FMT qui suit)."""
    fd = os.open(subdev, os.O_RDWR)
    try:
        _ioctl(fd, VIDIOC_S_CTRL, bytearray(struct.pack("<Ii", cid, value)))
    finally:
        os.close(fd)


@dataclass
class Frame:
    array: np.ndarray | None  # (height, width) uint16, 0..2**bits-1 ; None si non copiée
    sequence: int           # compteur du driver (trous = images perdues)
    timestamp: float        # horodatage du driver, secondes (CLOCK_MONOTONIC)
    exposure_us: int        # pose demandée au moment de la capture
    gain: float             # gain demandé au moment de la capture


class V4L2Camera:
    def __init__(self, width: int, height: int, bayer: str = "RGGB",
                 device: str = "/dev/video0", subdev: str | None = None,
                 sensor_prefix: str = "imx327", buffers: int = 8, fps: int = 1000,
                 userptr: bool = True, bits: int = 12) -> None:
        self.width = width
        self.height = height
        self.bayer = bayer
        self.bits = bits
        self.device = device
        self.subdev = subdev or find_subdev(sensor_prefix)
        self.nbuffers = buffers
        self.fps = fps
        self.fd = -1
        self.sfd = -1
        self.stride = 0
        self.userptr = userptr
        self.memory = V4L2_MEMORY_MMAP
        # Mémoire des images : mmap du driver (MMAP) ou mmap anonymes, alignés
        # sur la page, passés au driver par adresse (USERPTR).
        self._maps: list[mmap.mmap] = []
        self._addrs: list[int] = []
        self._plane_bufs: list[ctypes.Array] = []
        self._streaming = False

    # --- ouverture / fermeture -------------------------------------------
    def start(self, ctrls: dict[int, int] | None = None) -> None:
        """ctrls : contrôles du capteur écrits juste avant STREAMON (capteur
        sous tension depuis S_INPUT) : le driver les programme au démarrage,
        la première image est prise avec eux."""
        self.fd = os.open(self.device, os.O_RDWR | os.O_NONBLOCK)
        try:
            if self.subdev:
                self.sfd = os.open(self.subdev, os.O_RDWR)
            _ioctl(self.fd, VIDIOC_S_INPUT, ctypes.c_int(0))

            parm = bytearray(_PARM_SIZE)
            # type, capability, capturemode, timeperframe {num, den}. Le driver
            # IMX327 borne la VMAX au minimum du mode : une demande haute donne
            # la cadence maximale du mode (60, 112, 125 i/s à 891 Mb/s), la pose l'allonge.
            struct.pack_into("<IIIII", parm, 0, V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE,
                             0, V4L2_MODE_VIDEO, 1, self.fps)
            try:
                _ioctl(self.fd, VIDIOC_S_PARM, parm)
            except OSError:
                pass  # rawcap continue aussi

            fmt = bytearray(_FMT_SIZE)
            struct.pack_into("<I", fmt, 0, V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE)
            struct.pack_into("<IIII", fmt, 8, self.width, self.height,
                             (FOURCC10 if self.bits == 10 else FOURCC)[self.bayer],
                             V4L2_FIELD_NONE)
            _ioctl(self.fd, VIDIOC_S_FMT, fmt)
            _ioctl(self.fd, VIDIOC_G_FMT, fmt)
            w, h = struct.unpack_from("<II", fmt, 8)
            sizeimage, self.stride = struct.unpack_from("<II", fmt, 28)
            num_planes = fmt[188]
            if (w, h) != (self.width, self.height) or num_planes != 1:
                raise RuntimeError(f"format négocié {w}x{h}, {num_planes} plan(s) "
                                   f"au lieu de {self.width}x{self.height}")

            count = 0
            if self.userptr:
                try:
                    count = self._reqbufs(self.nbuffers, V4L2_MEMORY_USERPTR)
                    self.memory = V4L2_MEMORY_USERPTR
                except OSError:
                    count = 0
            if not count:
                count = self._reqbufs(self.nbuffers, V4L2_MEMORY_MMAP)
                self.memory = V4L2_MEMORY_MMAP
            if count < 2:
                raise RuntimeError(f"REQBUFS : {count} tampon(s)")
            # Le VIN ne recalcule bytesperline qu'au REQBUFS (queue_setup) :
            # lu avant, c'est le pas de l'ouverture précédente, faux dès que
            # la largeur change (IMX477 : 1916 puis 640...). On le relit ici.
            _ioctl(self.fd, VIDIOC_G_FMT, fmt)
            sizeimage, self.stride = struct.unpack_from("<II", fmt, 28)

            for i in range(count):
                buf, planes = self._buffer(i)
                _ioctl(self.fd, VIDIOC_QUERYBUF, buf)
                length, offset = struct.unpack_from("<II", planes, 4)
                if self.memory == V4L2_MEMORY_USERPTR:
                    # length = taille exigée par le queue_setup du VIN (en
                    # 1080p 4 177 920 octets, plus que sizeimage)
                    length = max(length, sizeimage)
                    m = mmap.mmap(-1, (length + _PAGE - 1) // _PAGE * _PAGE)
                    c = ctypes.c_char.from_buffer(m)
                    self._addrs.append(ctypes.addressof(c))
                    del c  # sinon m.close() refuse (pointeur exporté)
                    self._maps.append(m)
                else:
                    self._maps.append(mmap.mmap(self.fd, length, mmap.MAP_SHARED,
                                                mmap.PROT_READ | mmap.PROT_WRITE,
                                                offset=offset))
                self._qbuf(i)

            for cid, value in (ctrls or {}).items():
                self.set_ctrl(cid, value)
            _ioctl(self.fd, VIDIOC_STREAMON,
                   ctypes.c_int(V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE))
            self._streaming = True
        except Exception:
            self.stop()
            raise

    def stop(self) -> None:
        if self._streaming:
            try:
                _ioctl(self.fd, VIDIOC_STREAMOFF,
                       ctypes.c_int(V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE))
            except OSError:
                pass
            self._streaming = False
        if self.fd >= 0:
            # REQBUFS 0 : le driver lâche les tampons (et les pages USERPTR)
            # avant qu'on démappe leur mémoire
            try:
                self._reqbufs(0, self.memory)
            except OSError:
                pass
        for m in self._maps:
            m.close()
        self._maps.clear()
        self._addrs.clear()
        self._plane_bufs.clear()
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1
        if self.sfd >= 0:
            os.close(self.sfd)
            self.sfd = -1

    def _reqbufs(self, count: int, memory: int) -> int:
        req = bytearray(20)
        struct.pack_into("<III", req, 0, count, V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE, memory)
        _ioctl(self.fd, VIDIOC_REQBUFS, req)
        return struct.unpack_from("<I", req, 0)[0]

    def _qbuf(self, index: int) -> None:
        buf, planes = self._buffer(index)
        if self.memory == V4L2_MEMORY_USERPTR:
            struct.pack_into("<IIQ", planes, 0, 0, len(self._maps[index]),  # bytesused, length,
                             self._addrs[index])                           # m.userptr
        _ioctl(self.fd, VIDIOC_QBUF, buf)

    def _buffer(self, index: int = 0) -> tuple[bytearray, ctypes.Array]:
        """struct v4l2_buffer MPLANE + son unique v4l2_plane (pointeur m.planes)."""
        planes = (ctypes.c_char * _PLANE_SIZE)()
        buf = bytearray(_BUF_SIZE)
        struct.pack_into("<II", buf, 0, index, V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE)
        struct.pack_into("<I", buf, 60, self.memory)             # memory
        struct.pack_into("<Q", buf, 64, ctypes.addressof(planes))  # m.planes
        struct.pack_into("<I", buf, 72, 1)                         # length = nb plans
        self._plane_bufs.append(planes)  # garder vivant pendant l'ioctl
        if len(self._plane_bufs) > 8:
            del self._plane_bufs[0]
        return buf, planes

    # --- images ----------------------------------------------------------
    def read(self, timeout: float, exposure_us: int = 0, gain: float = 0.0,
             copy: bool = True) -> Frame | None:
        """Image suivante ; None si rien avant `timeout` secondes. Avec
        copy=False, le tampon est rendu sans être lu (array = None) : la
        copie de 4 Mo depuis la mémoire DMA non cachée est le gros du coût."""
        r, _, _ = select.select([self.fd], [], [], timeout)
        if not r:
            return None
        buf, planes = self._buffer()
        try:
            _ioctl(self.fd, VIDIOC_DQBUF, buf)
        except BlockingIOError:
            return None
        index = struct.unpack_from("<I", buf, 0)[0]
        sec, usec = struct.unpack_from("<qq", buf, 24)
        sequence = struct.unpack_from("<I", buf, 56)[0]
        arr = None
        try:
            if copy:
                raw = np.frombuffer(self._maps[index], dtype="<u2",
                                    count=self.height * self.stride // 2)
                arr = raw.reshape(self.height, self.stride // 2)[:, :self.width].copy()
        finally:
            self._qbuf(index)
        return Frame(arr, sequence, sec + usec / 1e6, exposure_us, gain)

    # --- contrôles du capteur ----------------------------------------------
    def set_ctrl(self, cid: int, value: int) -> None:
        fd = self.sfd if self.sfd >= 0 else self.fd
        _ioctl(fd, VIDIOC_S_CTRL, bytearray(struct.pack("<Ii", cid, value)))

    def get_ctrl(self, cid: int) -> int:
        fd = self.sfd if self.sfd >= 0 else self.fd
        c = bytearray(struct.pack("<Ii", cid, 0))
        _ioctl(fd, VIDIOC_G_CTRL, c)
        return struct.unpack_from("<i", c, 4)[0]


if __name__ == "__main__":
    # Essai : python3 -m minicam.camera.v4l2cam [n] [exposure_ms] [gain]
    import sys

    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    exp_ms = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
    gain = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    cam = V4L2Camera(1920, 1080)
    cam.start()
    try:
        cam.set_ctrl(V4L2_CID_EXPOSURE, int(exp_ms * 1000 * 16 / 29.6296))
        cam.set_ctrl(V4L2_CID_GAIN, int(round(gain * 16)))
        print(f"subdev {cam.subdev}, stride {cam.stride}, "
              f"{'USERPTR' if cam.memory == V4L2_MEMORY_USERPTR else 'MMAP'}, {len(cam._maps)} tampons")
        t0 = time.monotonic()
        cpu0 = time.process_time()
        last = None
        lost = 0
        for i in range(n):
            f = cam.read(5.0)
            if f is None:
                print("timeout")
                break
            if last is not None and f.sequence != last + 1:
                lost += f.sequence - last - 1
            last = f.sequence
            if i % 15 == 0:
                print(f"#{f.sequence} mean {f.array.mean():.1f} max {f.array.max()}")
        dt = time.monotonic() - t0
        print(f"{n} images en {dt:.2f} s = {n / dt:.1f} i/s, perdues {lost}, "
              f"CPU {100 * (time.process_time() - cpu0) / dt:.0f} %")
    finally:
        cam.stop()
