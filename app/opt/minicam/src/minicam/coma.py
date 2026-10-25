"""Correction de la coma (et des autres déformations des étoiles qui varient
dans le champ) sur la couche d'étoiles seule.

Entrée : couche d'étoiles en plans Bayer (4, H, W) = empilement − image sans
étoiles (minicam/starless.py), σ du bruit par plan. La nébuleuse et les
galaxies ne sont pas dans cette couche : elles ne sont jamais touchées.

1. Étoiles de mesure : maxima de la luminance (somme des plans) lissée, S/B
   > 30, isolées (aucun autre pic à moins de 8 px), non saturées (pas de
   plateau au sommet), loin des bords.
2. PSF par zone : vignettes 21×21 recentrées au sous-pixel sur leur
   cœur (pic), normalisées en flux ; PSF d'une zone = moyenne des vignettes
   pondérée par la distance (gaussienne de l'écart entre zones), sur une
   grille de 6×4 zones.
3. PSF cible : celle de la zone la plus nette (queue et allongement les plus
   faibles, en général près du centre optique), rendue ronde (moyenne de ses
   rotations autour du cœur).
4. Noyau de chaque zone et de chaque plan de couleur : filtre de Wiener qui
   transforme la PSF du plan (nettoyée :
   positive, raccordée à zéro au-delà du halo) en la PSF cible, support rond
   21×21, régularisation relevée tant que le noyau amplifie trop (Σ|K| > 1,25 ;
   à 1,4 le bord du côté de la queue des étoiles brillantes devenait net, M81) (cœurs alignés : les étoiles restent à la place de leur cœur), normalisé en flux,
   mélangé à l'identité selon la force (0–1).
5. Application : chaque plan convolué par le noyau de chaque zone, résultats
   fondus par interpolation bilinéaire entre les centres des zones ; étoiles
   saturées (aigrettes) gardées telles quelles.

0. Avant tout : plans rouge et bleu réalignés sur le vert, zone par zone
   (chromatisme latéral, dispersion atmosphérique : étoiles bleues d'un côté,
   rouges de l'autre), `align_colors`.

Pur numpy + OpenCV (carte et PC).
"""
from __future__ import annotations

import time

import cv2
import numpy as np

HALF = 10                    # vignette 21×21 (pixels de plan)
GRID = (6, 4)                # zones (x, y)


def _detect(L: np.ndarray, sig: float, k: float = 30.0, min_sep: int = 8) -> np.ndarray:
    s = cv2.GaussianBlur(L, (0, 0), 1.0)
    pk = (s > k * sig * 0.28) & (s >= cv2.dilate(s, np.ones((3, 3), np.uint8)))   # 0,28 : bruit après lissage σ 1
    ys, xs = np.nonzero(pk)
    H, W = L.shape
    m = (xs >= HALF + 2) & (xs < W - HALF - 2) & (ys >= HALF + 2) & (ys < H - HALF - 2)
    xs, ys = xs[m], ys[m]
    if not len(xs):
        return np.zeros((0, 2), int)
    # isolées : un seul pic dans le carré ±min_sep
    order = np.argsort(-s[ys, xs])
    xs, ys = xs[order], ys[order]
    mask = np.zeros((H, W), np.uint8)
    np.add.at(mask, (ys, xs), 1)
    integ = cv2.integral(mask)
    y0, y1 = np.clip(ys - min_sep, 0, H), np.clip(ys + min_sep + 1, 0, H)
    x0, x1 = np.clip(xs - min_sep, 0, W), np.clip(xs + min_sep + 1, 0, W)
    count = integ[y1, x1] - integ[y0, x1] - integ[y1, x0] + integ[y0, x0]
    return np.stack([xs[count == 1], ys[count == 1]], 1)


def _stamps(L: np.ndarray, pts: np.ndarray, planes: np.ndarray | None = None, cells=(0, 1, 2, 3)):
    """Vignettes recentrées sur le cœur, flux 1 ; positions ; et, si `planes`,
    vignettes de chaque plan (4, N, n, n), chacune recentrée sur la position
    physique de l'étoile dans son plan : une case de Bayer en (ox, oy) voit
    l'étoile décalée de −((ox, oy) − 0,5)/2 pixel de plan par rapport à la
    luminance (somme des plans) ; sans cela, les noyaux par plan décaleraient
    les couleurs d'autant."""
    n = 2 * HALF + 1
    yy, xx = np.mgrid[-HALF:HALF + 1, -HALF:HALF + 1].astype(np.float32)
    disk = (xx ** 2 + yy ** 2) <= 36
    out, pos, per = [], [], []
    for x, y in pts:
        c = L[y - HALF - 2:y + HALF + 3, x - HALF - 2:x + HALF + 3].astype(np.float32)
        core = c[2:-2, 2:-2]
        # plateau au sommet : étoile saturée, forme perdue
        top = core[HALF - 1:HALF + 2, HALF - 1:HALF + 2]
        if top.min() > 0.97 * top.max():
            continue
        if np.clip(core, 0, None)[disk].sum() <= 0:
            continue
        # recentrage sur le cœur (pic lissé σ 0,7, sommet parabolique) : sur le
        # barycentre, les queues d'orientations voisines se moyennent en flou
        q = cv2.GaussianBlur(core, (0, 0), 0.7)
        py, px = np.unravel_index(np.argmax(q * disk), q.shape)
        if not (1 <= px < n - 1 and 1 <= py < n - 1):
            continue
        para = lambda a, b, d: 0.5 * (a - d) / (a - 2 * b + d) if a - 2 * b + d < 0 else 0.0
        mx = px - HALF + para(q[py, px - 1], q[py, px], q[py, px + 1])
        my = py - HALF + para(q[py - 1, px], q[py, px], q[py + 1, px])
        M = np.float32([[1, 0, -mx], [0, 1, -my]])
        sh = cv2.warpAffine(c, M, (n + 4, n + 4), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT)[2:-2, 2:-2]
        tot = sh.sum()
        if tot <= 0:
            continue
        if planes is not None:
            pc = []
            for k in range(planes.shape[0]):
                dx, dy = (cells[k] % 2 - 0.5) / 2, (cells[k] // 2 - 0.5) / 2
                Mk = np.float32([[1, 0, -mx + dx], [0, 1, -my + dy]])
                pc.append(cv2.warpAffine(planes[k, y - HALF - 2:y + HALF + 3, x - HALF - 2:x + HALF + 3].astype(np.float32),
                                         Mk, (n + 4, n + 4), flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_CONSTANT)[2:-2, 2:-2])
            if min(q.sum() for q in pc) <= 0:
                continue
            per.append([q / q.sum() for q in pc])
        out.append(sh / tot)
        pos.append((x + mx, y + my))
    st = np.array(out, np.float32).reshape(-1, n, n), np.array(pos, np.float32).reshape(-1, 2)
    if planes is None:
        return st
    return st + (np.array(per, np.float32).reshape(-1, planes.shape[0], n, n).transpose(1, 0, 2, 3),)


def _badness(p: np.ndarray) -> float:
    """Queue (décalage barycentre − pic) + allongement + taille d'une PSF normalisée."""
    n = p.shape[0]
    yy, xx = np.mgrid[:n, :n].astype(np.float32) - HALF
    q = np.clip(p, 0, None)
    f = q.sum()
    mx, my = (q * xx).sum() / f, (q * yy).sum() / f
    ixx, iyy, ixy = (q * (xx - mx) ** 2).sum() / f, (q * (yy - my) ** 2).sum() / f, (q * (xx - mx) * (yy - my)).sum() / f
    tr = ixx + iyy
    py, px = np.unravel_index(np.argmax(cv2.GaussianBlur(p, (0, 0), 0.7)), p.shape)
    return float(np.hypot(px - HALF - mx, py - HALF - my) + np.hypot(ixx - iyy, 2 * ixy) / tr + 0.1 * np.sqrt(tr))


def _symmetrize(p: np.ndarray, steps: int = 12) -> np.ndarray:
    """Moyenne de la PSF tournée autour de son cœur : cible ronde, de la même
    taille de cœur que la zone la plus nette, sans queue."""
    n = p.shape[0]
    acc = np.zeros_like(p, dtype=np.float32)
    for k in range(steps):
        M = cv2.getRotationMatrix2D((HALF, HALF), 360.0 * k / steps, 1.0)
        acc += cv2.warpAffine(p.astype(np.float32), M, (n, n), flags=cv2.INTER_LINEAR)
    return acc / acc.sum()


def _wiener(P: np.ndarray, T: np.ndarray, eps: float, size: int = 64, ksize: int = 21) -> np.ndarray:
    """Noyau K tel que P ⊛ K ≈ T (vignettes centrées), support rond (fenêtre de
    Hann de rayon ksize/2), somme 1."""
    def pad(a):
        z = np.zeros((size, size), np.float64)
        n = a.shape[0]
        z[:n, :n] = a
        return np.roll(z, (-(n // 2), -(n // 2)), (0, 1))       # centre en (0, 0)
    Pf, Tf = np.fft.rfft2(pad(P)), np.fft.rfft2(pad(T))
    Kf = np.conj(Pf) * Tf / (np.abs(Pf) ** 2 + eps * np.abs(Pf).max() ** 2)
    k = np.fft.fftshift(np.fft.irfft2(Kf, s=(size, size)))
    c, h = size // 2, ksize // 2
    k = k[c - h:c + h + 1, c - h:c + h + 1]
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    r = np.hypot(xx, yy) / (h + 0.5)
    k *= np.where(r < 1, 0.5 * (1 + np.cos(np.pi * r)), 0)     # pas d'empreinte carrée autour des étoiles
    return (k / k.sum()).astype(np.float32)


def _kernel(P: np.ndarray, T: np.ndarray, eps: float, max_gain: float) -> tuple[np.ndarray, float]:
    """Noyau de correction de la zone : identité + (Wiener P→T − Wiener P→P),
    à la même régularisation : le flou propre au filtre régularisé s'annule
    (zone déjà comme la cible : identité exacte), seule la différence de forme
    est appliquée. ε relevé (×3) tant que le noyau amplifie trop (Σ|K| >
    max_gain : anneaux et motifs autour des étoiles, surtout quand la PSF de
    la zone est mal mesurée, champ dense)."""
    h = 10
    for _ in range(8):
        k = _wiener(P, T, eps) - _wiener(P, P, eps)
        k[h, h] += 1.0
        if np.abs(k).sum() <= max_gain:
            break
        eps *= 3
    return (k / k.sum()).astype(np.float32), eps


def _clean_psf(p: np.ndarray) -> np.ndarray:
    """PSF moyenne d'une zone : pas de valeurs négatives, raccordée à zéro
    au-delà du halo (voisines, résidus de la nébuleuse dans les vignettes)."""
    n = p.shape[0]
    yy, xx = np.mgrid[:n, :n] - HALF
    r = np.hypot(xx, yy)
    w = np.clip((HALF - r) / 3.0, 0, 1)                        # 1 jusqu'à r = 7, 0 à r = 10
    q = np.clip(p, 0, None) * w
    return (q / q.sum()).astype(np.float32)


def _zone_weights(pos: np.ndarray, H: int, W: int, nx: int, ny: int):
    """Poids gaussiens des étoiles pour chaque centre de zone (même lissage que les PSF)."""
    cx = (np.arange(nx) + 0.5) * W / nx
    cy = (np.arange(ny) + 0.5) * H / ny
    for j in range(ny):
        for i in range(nx):
            d2 = ((pos[:, 0] - cx[i]) / (W / nx)) ** 2 + ((pos[:, 1] - cy[j]) / (H / ny)) ** 2
            yield j, i, np.exp(-0.5 * d2 / 0.6 ** 2)


def _upsample(g: np.ndarray, H: int, W: int) -> np.ndarray:
    """Grille de zones (ny, nx) -> carte pleine taille, bilinéaire entre centres."""
    ny, nx = g.shape
    gx = np.clip((np.arange(W) + 0.5) / (W / nx) - 0.5, 0, nx - 1)
    gy = np.clip((np.arange(H) + 0.5) / (H / ny) - 0.5, 0, ny - 1)
    x0, y0 = np.floor(gx).astype(int), np.floor(gy).astype(int)
    x1, y1 = np.minimum(x0 + 1, nx - 1), np.minimum(y0 + 1, ny - 1)
    fx, fy = (gx - x0)[None, :], (gy - y0)[:, None]
    a = g[y0][:, x0] * (1 - fx) + g[y0][:, x1] * fx
    b = g[y1][:, x0] * (1 - fx) + g[y1][:, x1] * fx
    return (a * (1 - fy) + b * fy).astype(np.float32)


def align_colors(stars: np.ndarray, sigma: np.ndarray, cells=(0, 1, 2, 3), grid=GRID, strength: float = 1.0):
    """Chromatisme latéral et dispersion atmosphérique : décalage du rouge et du
    bleu par rapport au vert, mesuré par zone sur les étoiles isolées
    (barycentres par plan en coordonnées physiques du capteur : position dans
    le plan × 2 + place de la case dans la cellule de Bayer, `cells` = case de
    chaque plan R, G1, G2, B), puis plans R et B de la couche d'étoiles
    décalés d'autant (champ lisse, bilinéaire entre zones). -> (couche, info)"""
    L = stars.sum(0).astype(np.float32)
    sig = float(np.sqrt((np.asarray(sigma, np.float64) ** 2).sum()))
    pts = _detect(L, sig)
    H, W = L.shape
    off = np.array([[c % 2, c // 2] for c in cells], np.float32)          # (x, y) dans la cellule
    yy, xx = np.mgrid[-4:5, -4:5].astype(np.float32)
    disk = (xx ** 2 + yy ** 2) <= 16
    pos, dR, dB, wt = [], [], [], []
    for x, y in pts:
        c = stars[:, y - 4:y + 5, x - 4:x + 5].astype(np.float32)
        if c.shape[1:] != (9, 9):
            continue
        top = L[y - 1:y + 2, x - 1:x + 2]
        if top.min() > 0.97 * top.max():                                     # saturée
            continue
        w = np.clip(c, 0, None) * disk
        fl = w.sum((1, 2))
        if np.any(fl <= 0):
            continue
        ph = np.stack([2 * (x + (w[k] * xx).sum() / fl[k]) + off[k, 0] for k in range(4)]), \
            np.stack([2 * (y + (w[k] * yy).sum() / fl[k]) + off[k, 1] for k in range(4)])
        g = np.array([(ph[0][1] + ph[0][2]) / 2, (ph[1][1] + ph[1][2]) / 2])
        r, b = np.array([ph[0][0], ph[1][0]]) - g, np.array([ph[0][3], ph[1][3]]) - g
        if np.hypot(*r) > 3 or np.hypot(*b) > 3:                             # voisine, mesure ratée
            continue
        pos.append((x, y)); dR.append(r); dB.append(b); wt.append(min(fl.sum() / sig, 1000.0))
    if len(pos) < 25:
        return stars, {"applied": False, "stars": len(pos)}
    pos, dR, dB, wt = np.array(pos, np.float32), np.array(dR), np.array(dB), np.array(wt)
    nx, ny = grid
    shift = np.zeros((2, 2, ny, nx), np.float32)                              # (R/B, x/y, zone)
    for j, i, w in _zone_weights(pos, H, W, nx, ny):
        w = w * wt
        if w.sum() ** 2 / max((w ** 2).sum(), 1e-12) >= 4:
            shift[0, :, j, i] = (w[:, None] * dR).sum(0) / w.sum()
            shift[1, :, j, i] = (w[:, None] * dB).sum(0) / w.sum()
    out = stars.astype(np.float32).copy()
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    for k, plane in ((0, 0), (1, 3)):
        # décalage physique d -> d/2 pixels de plan ; on lit l'image décalée de +d/2
        mx = X + strength * _upsample(shift[k, 0], H, W) / 2
        my = Y + strength * _upsample(shift[k, 1], H, W) / 2
        out[plane] = cv2.remap(out[plane], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    med = lambda d: [round(float(v), 2) for v in np.median(d, 0)]
    return out, {"applied": True, "stars": int(len(pos)), "red": med(dR), "blue": med(dB)}


class ComaCorrector:
    def __init__(self, grid=GRID, eps: float = 1e-4, max_gain: float = 1.25, min_stars: int = 25) -> None:
        self.grid, self.eps, self.max_gain, self.min_stars = grid, eps, max_gain, min_stars

    def field(self, stars: np.ndarray, sigma: np.ndarray, cells=(0, 1, 2, 3)) -> dict | None:
        """PSF par zone et PSF cible, mesurées sur la couche d'étoiles."""
        L = stars.sum(0).astype(np.float32)
        sig = float(np.sqrt((np.asarray(sigma, np.float64) ** 2).sum()))
        st, pos, stp = _stamps(L, _detect(L, sig), stars, cells)
        if len(st) < self.min_stars:
            return None
        H, W = L.shape
        nx, ny = self.grid
        cx = (np.arange(nx) + 0.5) * W / nx
        cy = (np.arange(ny) + 0.5) * H / ny
        sx, sy = W / nx, H / ny
        psf = np.zeros((ny, nx) + st.shape[1:], np.float32)
        psfp = np.zeros((stp.shape[0], ny, nx) + st.shape[1:], np.float32)     # par plan
        neff = np.zeros((ny, nx))
        for j in range(ny):
            for i in range(nx):
                d2 = ((pos[:, 0] - cx[i]) / sx) ** 2 + ((pos[:, 1] - cy[j]) / sy) ** 2
                w = np.exp(-0.5 * d2 / 0.6 ** 2)
                neff[j, i] = w.sum() ** 2 / max((w ** 2).sum(), 1e-12)
                psf[j, i] = _clean_psf(np.tensordot(w, st, 1) / max(w.sum(), 1e-12))
                for k in range(stp.shape[0]):
                    psfp[k, j, i] = _clean_psf(np.tensordot(w, stp[k], 1) / max(w.sum(), 1e-12))
        bad = np.array([[_badness(psf[j, i]) if neff[j, i] >= 4 else np.inf for i in range(nx)] for j in range(ny)])
        tj, ti = np.unravel_index(np.argmin(bad), bad.shape)
        return {"psf": psf, "psf_planes": psfp, "neff": neff, "badness": bad, "target": (int(ti), int(tj)), "n": len(st),
                "centers": (cx, cy)}

    def correct(self, stars: np.ndarray, sigma: np.ndarray, strength: float = 1.0,
                cells=(0, 1, 2, 3)) -> tuple[np.ndarray, dict]:
        t0 = time.perf_counter()
        orig = stars
        # couleurs réalignées d'abord (sinon la forme moyenne mélange des plans décalés)
        stars, chroma = align_colors(stars, sigma, cells, self.grid, strength)
        f = self.field(stars, sigma, cells)
        if f is None or strength <= 0:
            return stars, {"applied": False, "reason": "trop peu d'étoiles isolées" if f is None else "force nulle",
                           "chroma": chroma}
        psf, neff = f["psf"], f["neff"]
        ny, nx = neff.shape
        ti, tj = f["target"]
        T = _symmetrize(psf[tj, ti])
        ident = np.zeros((21, 21), np.float32)
        ident[10, 10] = 1
        nc = stars.shape[0]
        # un noyau par plan vers la même cible ronde : les couleurs prennent la
        # même forme (le bleu, plus flou, ne déborde plus d'un côté des étoiles)
        kernels = np.zeros((nc, ny, nx, 21, 21), np.float32)
        eps_used = []
        for c in range(nc):
            for j in range(ny):
                for i in range(nx):
                    if neff[j, i] >= 4:
                        k, e = _kernel(f["psf_planes"][c, j, i], T, self.eps, self.max_gain)
                        eps_used.append(e)
                    else:
                        k = ident
                    # cv2.filter2D corrèle : noyau retourné pour une convolution
                    kernels[c, j, i] = cv2.flip((1 - strength) * ident + strength * k, -1)
        # poids bilinéaires (fonctions chapeau) entre centres de zones
        _, H, W = stars.shape
        cx, cy = f["centers"]
        gx = np.clip((np.arange(W) + 0.5) / (W / nx) - 0.5, 0, nx - 1)
        gy = np.clip((np.arange(H) + 0.5) / (H / ny) - 0.5, 0, ny - 1)
        wx = np.clip(1 - np.abs(gx[None, :] - np.arange(nx)[:, None]), 0, 1)        # (nx, W)
        wy = np.clip(1 - np.abs(gy[None, :] - np.arange(ny)[:, None]), 0, 1)        # (ny, H)
        out = np.zeros_like(stars, dtype=np.float32)
        for j in range(ny):
            for i in range(nx):
                w = wy[j][:, None] * wx[i][None, :]
                if not w.any():
                    continue
                rows = np.nonzero(wy[j])[0]
                cols = np.nonzero(wx[i])[0]
                r0, r1 = max(rows[0] - 11, 0), min(rows[-1] + 12, H)
                c0, c1 = max(cols[0] - 11, 0), min(cols[-1] + 12, W)
                ww = w[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
                for c in range(stars.shape[0]):
                    conv = cv2.filter2D(stars[c, r0:r1, c0:c1].astype(np.float32), -1, kernels[c, j, i],
                                        borderType=cv2.BORDER_REFLECT)
                    out[c, rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1] += \
                        ww * conv[rows[0] - r0:rows[-1] + 1 - r0, cols[0] - c0:cols[-1] + 1 - c0]
        # étoiles saturées : forme inconnue (plateau) et aigrettes, que le noyau
        # d'une zone dédoublerait ; gardées telles quelles, raccord progressif
        L = stars.sum(0).astype(np.float32)
        sat = (L > 0.9 * float(L.max())).astype(np.uint8)      # cœurs écrêtés : tous au même niveau
        if sat.any():
            keep = cv2.GaussianBlur(cv2.dilate(sat, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))).astype(np.float32),
                                    (0, 0), 6)
            out = out * (1 - keep) + orig * keep
        # pas de valeur négative créée (anneaux, croissant sombre du côté de la
        # queue sur les étoiles brillantes, visible à fort étirement : M81)
        out = np.maximum(out, np.minimum(orig, 0))
        return out, {"applied": True, "stars": f["n"], "target_zone": [ti, tj],
                     "eps_max": float(max(eps_used)) if eps_used else None,
                     "chroma": chroma,
                     "ms": round(1000 * (time.perf_counter() - t0))}
