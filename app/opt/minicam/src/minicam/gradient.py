"""Retrait du gradient (pollution lumineuse, Lune, vignetage) de l'empilement
affiché du Live Stack, sur le CPU.

Modèle appris dans npu/allsky/gradnet.py du dépôt A7S : U-Net sur l'image
entière réduite à 144×256 (médiane de blocs, étoiles rejetées), en unités du
ciel (x / ciel − 1) compressées c(x) = 0,05·asinh(x/0,05) ; il prédit le fond
sans les objets étendus faibles (halos, nébulosités), que la méthode classique
absorbe. Ce fond est projeté sur un polynôme 2D de degré 3 (régularité, bords),
évalué en pleine résolution. Le réseau est minuscule : cv2.dnn le calcule en
≈ 70 ms, le NPU reste libre pour le débruitage et le retrait des étoiles.

    gr = GradientRemover("/opt/minicam/npu/gradnet.onnx")
    sans_gradient = gr.remove(plans)
"""
from __future__ import annotations

import threading
import time

import cv2
import numpy as np

LH, LW = 144, 256
CS = 0.05
DEG = 3


def reduce(p: np.ndarray) -> np.ndarray:
    """(4, H, W) -> (4, LH, LW) par médiane de blocs (mêmes blocs que
    l'apprentissage ; blocs de tailles inégales complétés par NaN)."""
    _, H, W = p.shape
    ys = np.linspace(0, H, LH + 1).astype(int)
    xs = np.linspace(0, W, LW + 1).astype(int)
    bh, bw = np.diff(ys).max(), np.diff(xs).max()
    ri = ys[:-1, None] + np.arange(bh)
    ci = xs[:-1, None] + np.arange(bw)
    rv, cv = ri < ys[1:, None], ci < xs[1:, None]
    g = p[:, np.minimum(ri, H - 1)[:, :, None, None], np.minimum(ci, W - 1)[None, None]]
    g = np.where(rv[:, :, None, None] & cv[None, None], g, np.nan)        # (4, LH, bh, LW, bw)
    g = np.sort(g.transpose(0, 1, 3, 2, 4).reshape(4, LH, LW, bh * bw), -1)
    n = (rv.sum(1)[:, None] * cv.sum(1)[None])[None, :, :, None]          # pixels par bloc
    lo = np.take_along_axis(g, (n - 1) // 2, -1)
    hi = np.take_along_axis(g, n // 2, -1)
    return ((lo + hi) / 2)[..., 0].astype(np.float32)


def _powers(t: np.ndarray) -> np.ndarray:
    return np.stack([t ** i for i in range(DEG + 1)])


class GradientRemover:
    def __init__(self, model: str) -> None:
        self.net = cv2.dnn.readNetFromONNX(model)
        self.lock = threading.Lock()
        # termes u^i v^j (i + j <= DEG) aux centres des blocs réduits
        u = (np.arange(LW) + 0.5) / LW - 0.5
        v = (np.arange(LH) + 0.5) / LH - 0.5
        self.terms = [(i, j) for i in range(DEG + 1) for j in range(DEG + 1 - i)]
        V, U = _powers(v), _powers(u)
        self.A = np.stack([np.outer(V[j], U[i]).ravel() for i, j in self.terms], -1)

    def background(self, planes: np.ndarray) -> tuple[np.ndarray, dict]:
        """Gradient (4, H, W) à soustraire, de moyenne nulle (niveau gardé)."""
        _, H, W = planes.shape
        t0 = time.perf_counter()
        low = reduce(planes)
        s = np.median(low.reshape(4, -1), 1)
        if not np.all(s > 0):
            return np.zeros_like(planes, dtype=np.float32), {"ciel": s.tolist(), "ignore": True}
        x = (CS * np.arcsinh((low / s[:, None, None] - 1) / CS)).astype(np.float32)[None]
        t1 = time.perf_counter()
        with self.lock:
            self.net.setInput(x)
            y = self.net.forward()[0]
        t2 = time.perf_counter()
        # polynôme ajusté sur la sortie réduite, évalué de façon séparable en
        # pleine résolution : sum c_ij · v^j ⊗ u^i
        coef = np.linalg.lstsq(self.A, y.reshape(4, -1).T, rcond=None)[0]      # (termes, 4)
        V = _powers(np.arange(H, dtype=np.float32) / H - 0.5)
        U = _powers(np.arange(W, dtype=np.float32) / W - 0.5)
        out = np.empty((4, H, W), np.float32)
        for k in range(4):
            Cm = np.zeros((DEG + 1, DEG + 1), np.float32)                     # Cm[j, i]
            for (i, j), c in zip(self.terms, coef[:, k]):
                Cm[j, i] = c
            out[k] = (V.T @ Cm @ U) * s[k]
        out -= out.mean((1, 2), keepdims=True)
        t3 = time.perf_counter()
        return out, {"ciel": s.tolist(), "amplitude": float((out.max((1, 2)) - out.min((1, 2))).max() / s.max()),
                     "ms": {"reduction": round(1000 * (t1 - t0)), "reseau": round(1000 * (t2 - t1)),
                            "polynome": round(1000 * (t3 - t2))}}

    def remove(self, planes: np.ndarray) -> tuple[np.ndarray, dict]:
        bg, info = self.background(planes)
        return planes - bg, info
