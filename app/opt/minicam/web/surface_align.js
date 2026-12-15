'use strict';
/**
 * Alignement des grandes surfaces (Lune, Soleil en pleine résolution) pour
 * surface_stack_worker.js : points posés sur le relief, recalés par la même
 * méthode que le Direct (live_dewarp.js), sur l'image réduite q fois.
 */
import { lumaHalf, smooth, pickPoints, fitPoints, globalShift, warpGray, halve } from './live_dewarp.js';

export const ALIGN_MAX = 960;      // largeur de l'image de calcul
const ZONE = 48;                   // côté des zones de netteté (px de calcul)
const PICK = { max: 420, sep: 26, R: 9 };

export class SurfaceAligner {
    constructor(W, H) {
        this.W = W; this.H = H;
        this.q = Math.max(1, Math.ceil((W >> 1) / ALIGN_MAX));
        this.w = Math.floor((W >> 1) / this.q); this.h = Math.floor((H >> 1) / this.q);
        this.zx = Math.ceil(this.w / ZONE); this.zy = Math.ceil(this.h / ZONE);
        // netteté toujours mesurée à la même échelle du capteur (pas de 4 px ou
        // plus, lissée à ce pas) : sur une zone recadrée, l'image de calcul n'est
        // pas réduite et son laplacien ne verrait que le bruit. Mesuré sur 300
        // images d'un crop : tri par zone à 97 % de l'idéal (82 % sans ce lissage)
        this.sb = this.q > 1 ? 1 : 2;
        this.pick = { ...PICK, sep: Math.max(11, Math.round(PICK.sep * Math.min(1, this.w / 800))) };
        this.ref = null; this.sum = null; this.n = 0;
        this.last = { x: 0, y: 0 };
        this.pts = null;
    }

    /** Image de calcul lissée (éclat moyen 1), éclat, netteté d'ensemble et par zone. */
    prepare(px, meta) {
        const { w, h } = this, g = smooth(lumaHalf(px, meta, this.q), w, h);
        let s = 0;
        for (let i = 0; i < g.length; i++) s += g[i];
        const lum = Math.max(s / g.length, 1e-6);
        for (let i = 0; i < g.length; i++) g[i] /= lum;
        return { g, lum, ...this._sharpness(g) };
    }

    // Écart-type du laplacien (pas de 2 px : la bande des détails, pas celle du
    // bruit) par zone, divisé par l'éclat de la zone
    _sharpness(g) {
        const { zx, zy, sb } = this, w = Math.floor(this.w / sb), h = Math.floor(this.h / sb), Z = ZONE / sb;
        if (sb > 1) g = smooth(halve(g, this.w, w, h), w, h);
        const n = new Float32Array(zx * zy), sl = new Float32Array(zx * zy), sv = new Float32Array(zx * zy);
        for (let y = 2; y < h - 2; y++) for (let x = 2, k = y * w + 2; x < w - 2; x++, k++) {
            const l = 4 * g[k] - g[k - 2] - g[k + 2] - g[k - 2 * w] - g[k + 2 * w], z = ((y / Z) | 0) * zx + ((x / Z) | 0);
            n[z]++; sl[z] += l * l; sv[z] += g[k];
        }
        let a = 0, m = 0;
        const zones = new Float32Array(zx * zy);
        for (let z = 0; z < n.length; z++) if (n[z]) {
            a += sl[z]; m += n[z];
            zones[z] = Math.sqrt(sl[z] / n[z]) / Math.max(0.05, sv[z] / n[z]);
        }
        return { score: Math.sqrt(a / Math.max(1, m)), zones };
    }

    /** Ajoute une image à la référence (moyenne recalée d'un bloc : la turbulence s'y compense). */
    addReference(p) {
        const { w, h } = this;
        let o = { x: 0, y: 0 };
        if (!this.n) this.sum = new Float32Array(w * h);
        else {
            o = this._locate(p.g);
            if (!o) return false;
        }
        const c = warpGray(p.g, w, h, { cx: o.x, cy: o.y });
        for (let i = 0; i < c.length; i++) this.sum[i] += c[i];
        this.n++;
        this.ref = this.sum.map((v) => v / this.n);
        this.last = o;
        return true;
    }

    /** Référence prête : choix des points. */
    freeze() {
        this.pts = pickPoints(this.ref, this.w, this.h, 0, this.w > 600 ? 3 : 2, this.pick);
        this.last = { x: 0, y: 0 };
        this.sum = null;
        return this.pts.length;
    }

    // Décalage d'ensemble : suite de l'image précédente, sinon recherche large
    // sur l'image réduite ; null si l'image ne se retrouve pas
    _locate(g) {
        const { w, h } = this, ok = (o) => this._corr(g, o) > 0.7;
        let o = globalShift(this.ref, g, w, h, this.last);
        if (ok(o)) return o;
        o = globalShift(this.ref, g, w, h, this._coarse(g));
        return ok(o) ? o : null;
    }

    _corr(g, o) {
        const { w, h, ref } = this, t = w > 400 ? 4 : 2, ox = Math.round(o.x), oy = Math.round(o.y);
        let n = 0, a = 0, b = 0, aa = 0, bb = 0, ab = 0;
        for (let y = Math.max(0, -oy); y < Math.min(h, h - oy); y += t) for (let x = Math.max(0, -ox); x < Math.min(w, w - ox); x += t) {
            const u = ref[y * w + x], v = g[(y + oy) * w + x + ox];
            n++; a += u; b += v; aa += u * u; bb += v * v; ab += u * v;
        }
        if (n < 500) return 0;
        const d = (aa - a * a / n) * (bb - b * b / n);
        return d > 0 ? (ab - a * b / n) / Math.sqrt(d) : 0;
    }

    // Corrélation à ± 1/4 du champ, image réduite f fois (~80 px de large)
    _coarse(g) {
        const { w, h } = this, f = Math.max(4, Math.min(12, Math.round(w / 80))), W = Math.floor(w / f), H = Math.floor(h / f);
        const bin = (s) => {
            const o = new Float32Array(W * H);
            for (let y = 0; y < H * f; y++) for (let x = 0; x < W * f; x++) o[((y / f) | 0) * W + ((x / f) | 0)] += s[y * w + x];
            return o;
        };
        const A = bin(this.ref), B = bin(g);
        let best = -2, bx = 0, by = 0;
        for (let dy = -(H >> 2); dy <= H >> 2; dy++) for (let dx = -(W >> 2); dx <= W >> 2; dx++) {
            let n = 0, a = 0, b = 0, aa = 0, bb = 0, ab = 0;
            for (let y = Math.max(0, -dy); y < Math.min(H, H - dy); y++) for (let x = Math.max(0, -dx); x < Math.min(W, W - dx); x++) {
                const u = A[y * W + x], v = B[(y + dy) * W + x + dx];
                n++; a += u; b += v; aa += u * u; bb += v * v; ab += u * v;
            }
            const d = (aa - a * a / n) * (bb - b * b / n), c = d > 0 ? (ab - a * b / n) / Math.sqrt(d) : -1;
            if (c > best) { best = c; bx = dx; by = dy; }
        }
        return { x: bx * f, y: by * f };
    }

    /**
     * Champ de décalage d'une image : grille { nx, ny, G, off, xy } en px du
     * capteur (image − référence), ou null si elle ne se recale pas.
     */
    field(p) {
        const o = this._locate(p.g);
        if (!o) return null;
        const r = this.pts.length >= 8 ? fitPoints(p.g, this.w, this.h, this.pts, o, 0, 16) : null;
        this.last = { x: o.x, y: o.y };
        const k = 2 * this.q, oo = r ? r.o : o;
        const { rx, ry, nx, ny, G } = r ? r.grid : { rx: new Float32Array(4), ry: new Float32Array(4), nx: 2, ny: 2, G: Math.max(this.w, this.h) };
        const xy = new Float32Array(2 * nx * ny);
        for (let i = 0; i < nx * ny; i++) { xy[2 * i] = k * (oo.x + rx[i]); xy[2 * i + 1] = k * (oo.y + ry[i]); }
        // centre du px de calcul i = px du capteur k·i + (k − 1)/2
        return { nx, ny, G: G * k, off: (k - 1) / 2, xy, valid: r ? r.valid : 0, total: this.pts.length, rms: r ? r.rms * k : 0, o: oo };
    }

    /** Netteté des zones de l'image ramenée sur la grille de la référence (décalage d'ensemble). */
    zonesAt(zones, o) {
        const { zx, zy } = this, dx = o.x / ZONE, dy = o.y / ZONE, out = new Float32Array(zx * zy);
        for (let y = 0; y < zy; y++) for (let x = 0; x < zx; x++) {
            const X = Math.min(Math.max(x + dx, 0), zx - 1), Y = Math.min(Math.max(y + dy, 0), zy - 1);
            const i = Math.min(X | 0, Math.max(0, zx - 2)), j = Math.min(Y | 0, Math.max(0, zy - 2)), a = X - i, b = Y - j, k = j * zx + i;
            const e = zx > 1 ? 1 : 0, f = zy > 1 ? zx : 0;
            out[y * zx + x] = (zones[k] * (1 - a) + zones[k + e] * a) * (1 - b) + (zones[k + f] * (1 - a) + zones[k + f + e] * a) * b;
        }
        return out;
    }

    get zoneSize() { return ZONE * 2 * this.q; }
}
