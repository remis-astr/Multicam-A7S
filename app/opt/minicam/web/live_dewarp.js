'use strict';
/**
 * LiveDewarp — aides à la mise au point dans le Direct de la page Lucky Stack.
 *
 * Vues (image demi-résolution du Direct) :
 *  - brute : l'image telle qu'elle arrive ;
 *  - recentrée : planète fixe au centre (barycentre du disque) ;
 *  - mini-stack : moyenne glissante des N dernières images recentrées ;
 *  - corrigée (expérimental) : redressement par points de contrôle. Les
 *    points sont posés sur les détails de l'image de référence (moyenne des
 *    dernières images recentrées) : limbe, globe et anneaux de Saturne,
 *    bandes, taches. Autour de chacun, l'image est recalée sur la référence
 *    (Lucas-Kanade, gain et fond locaux compensés) ; un bord ne donne que le
 *    décalage en travers, un détail (coin, tache) donne les deux. Un champ
 *    lisse (membrane) relie les points et redresse l'image. Aucune forme de
 *    planète n'est supposée. « Points » : cyan = bord, rose = détail, gris =
 *    écarté ; flèches = décalage grossi VEC_GAIN fois.
 *
 * Surface (Lune, Soleil : l'image n'est pas un disque entier) : pas de
 * barycentre, la référence suit le déplacement d'une image à l'autre. Au-delà
 * de SURF_MAX px de large, points et champ se calculent sur l'image réduite,
 * le redressement et le mini-stack se font par la carte graphique
 * (live_warp_gl.js), la netteté sur la partie centrale.
 *
 * Le seeing est surtout du flou, que ce redressement n'enlève pas : le gain
 * reste modeste, d'où l'étiquette « expérimental ».
 * Netteté : écart-type du laplacien / moyenne sur le disque, de l'image
 * affichée (à comparer d'un réglage de mise au point à l'autre, même vue).
 */

import { LiveWarpGL } from './live_warp_gl.js';

export const STACK_N = 10;    // images du mini-stack (par défaut, réglable : stackN)
const VEC_GAIN = 15;          // grossissement des décalages affichés
const REF_N = 30;             // images (environ) moyennées dans la référence
const REF_MIN = 8;            // images avant de poser les points
const REF_POINTS = 20;        // images entre deux choix des points
const PT_MAX = 160;           // points au plus
const SURF_MAX = 640;         // surface : largeur de l'image de calcul
const SHARP_W = 640, SHARP_H = 400;   // surface : partie centrale où la netteté se mesure
/** Réglages du redressement (modifiables par le banc d'essai). */
export const PT = {
    lambda: 5,                // régularité du champ face aux mesures (1/px²)
    spacing: 5,               // écart entre points : rayon du disque / spacing
    minCorr: 0.6,             // corrélation minimale d'un point avec la référence
    minLevel: 0.012,          // contraste local minimal d'un point (part de l'éclat moyen)
};

export class LiveDewarp {
    constructor() {
        this.mode = 'raw';          // 'raw' | 'recentered' | 'stack' | 'corrected'
        this.vectors = false;       // points de contrôle
        this.stackN = STACK_N;
        this.stats = null;          // dernière mesure (ligne d'état)
        this._w = 0; this._h = 0;
        this._reset();
    }

    get active() { return this.mode !== 'raw' || this.vectors; }

    _reset() {
        this._ref = null;           // image de référence, points choisis
        this._stack = [];           // images recentrées (mini-stack), RGBA
        this._stackSum = null;
        this._stackGray = [];
        this._stackGraySum = null;
        this._surface = null;       // null = pas encore décidé
        this._surfVote = 0;
        this._gl?.resetStack();
    }

    /** Vider référence et mini-stack (mode, ROI ou cible changés). */
    reset() { this._reset(); this.stats = null; }

    /**
     * Après le dessin d'une image du Direct dans ctx (w×h = demi-résolution) :
     * remplace l'image affichée selon la vue et trace les points de contrôle.
     */
    async process(px, meta, ctx) {
        const w = meta.width >> 1, h = meta.height >> 1;
        if (ctx.canvas.width !== w || ctx.canvas.height !== h) return;
        if (w !== this._w || h !== this._h) { this._w = w; this._h = h; this._reset(); }
        // disque entier ou surface : décidé sur l'image réduite, confirmé sur 5 images
        const q = Math.max(1, Math.ceil(Math.max(w, h) / SURF_MAX));
        const small = lumaHalf(px, meta, q);
        const surf = isSurface(small, Math.floor(w / q), Math.floor(h / q));
        if (this._surface === null) this._surface = surf;
        else if (surf === this._surface) this._surfVote = 0;
        else if (++this._surfVote >= 5) { this._reset(); this._surface = surf; }
        if (this._surface) return this._processSurface(px, meta, ctx, small, q);
        const gray = q === 1 ? small : lumaHalf(px, meta);
        const c = discCenter(gray, w, h);
        if (!c) { this.stats = { note: 'pas de disque' }; return; }
        let o = { x: c.x - w / 2, y: c.y - h / 2 };
        let pts = null;
        if (this.mode === 'corrected' || this.vectors) {
            pts = this._pointField(gray, w, h, c);
            if (pts) o = pts.o;
        }
        // champ de l'image affichée : aucun (brute), recentrage seul, ou redressement
        let field = null;
        if (this.mode === 'corrected') field = pts?.dense ?? null;
        else if (this.mode !== 'raw') field = denseFromGrid(new Float32Array(4), new Float32Array(4), 2, 2, Math.max(w, h), w, h, o);
        const shown = ctx.getImageData(0, 0, w, h);
        let sharpGray = gray;
        if (field) {
            const corr = warpRGBA(shown.data, w, h, field), cgray = warpGray(gray, w, h, field);
            if (this.mode === 'stack') {
                this._pushStack(corr, cgray);
                const n = this._stack.length, out = shown.data, s = this._stackSum;
                for (let i = 0; i < out.length; i++) out[i] = s[i] / n;
                sharpGray = this._stackGraySum.map((v) => v / n);
            } else {
                shown.data.set(corr);
                sharpGray = cgray;
            }
            ctx.putImageData(shown, 0, 0);
        }
        // points de contrôle : position dans la référence (vue redressée/recentrée) ou sur l'image brute
        if (this.vectors && pts) drawVectors(ctx, pts, this.mode !== 'raw', o);
        this.stats = {
            points: pts ? { valid: pts.valid, total: pts.total, dev: pts.rms * 2 } : null,   // px natifs
            note: (this.mode === 'corrected' || this.vectors) && !pts ? this._ptMsg : null,
            // lissée comme dans le tri de l'empilement (cpu_analyze_worker.js) : sans
            // cela le laplacien ne suit que le bruit
            sharpness: sharpness(smooth(sharpGray, w, h), w, h),
            stack: this.mode === 'stack' ? this._stack.length : 0,
        };
    }

    /** Image de surface (voir en tête). small : image réduite q fois. */
    _processSurface(px, meta, ctx, small, q) {
        const w = this._w, h = this._h, sw = Math.floor(w / q), sh = Math.floor(h / q);
        let pts = null, o = { x: 0, y: 0 };
        if (this.active) {
            pts = this._pointField(small, sw, sh, surfaceFrame(small, sw, sh), true);
            if (pts) o = { x: pts.o.x * q, y: pts.o.y * q };
        }
        // champ en px de l'image affichée ; nœud i de la grille réduite en q·G·i + (q − 1)/2
        const F = { nx: 2, ny: 2, G: Math.max(w, h), off: 0, o, xy: new Float32Array(8) };
        if (this.mode === 'corrected' && pts) {
            const { rx, ry, nx, ny, G } = pts.grid;
            F.nx = nx; F.ny = ny; F.G = G * q; F.off = (q - 1) / 2;
            F.xy = new Float32Array(2 * nx * ny);
            for (let i = 0; i < nx * ny; i++) { F.xy[2 * i] = rx[i] * q; F.xy[2 * i + 1] = ry[i] * q; }
        }
        // netteté : partie centrale, redressée comme l'image
        const cw = Math.min(w, SHARP_W), ch = Math.min(h, SHARP_H), x0 = (w - cw) >> 1, y0 = (h - ch) >> 1;
        let sharp = warpLuma(px, meta, w, h, x0, y0, cw, ch, this.mode === 'raw' ? null : F), stacked = 0;
        // tant que la référence se construit, rien n'est recalé : l'image reste brute
        if (this.mode !== 'raw' && pts) {
            const n = this.mode === 'stack' ? this.stackN : 0;
            stacked = this._drawWarp(ctx, F, n);
            if (n) {
                this._stackGray.push(sharp);
                while (this._stackGray.length > stacked) this._stackGray.shift();
                const m = new Float32Array(sharp.length), k = 1 / this._stackGray.length;
                for (const g of this._stackGray) for (let i = 0; i < m.length; i++) m[i] += k * g[i];
                sharp = m;
            }
        }
        if (this.vectors && pts) {
            const c = (q - 1) / 2, vecs = pts.vecs.map((v) => ({ ...v, x: v.x * q + c, y: v.y * q + c, rx: v.rx * q, ry: v.ry * q }));
            drawVectors(ctx, { vecs }, this.mode !== 'raw', o, Math.max(1, w / 640));
        }
        this.stats = {
            surface: true,
            points: pts ? { valid: pts.valid, total: pts.total, dev: pts.rms * 2 * q } : null,
            note: !pts && this.active ? this._ptMsg : null,
            sharpness: surfaceSharpness(sharp, cw, ch),
            stack: stacked,
        };
    }

    /** Redressement de l'image affichée : carte graphique, sinon CPU (sans mini-stack long). */
    _drawWarp(ctx, F, stackN) {
        const w = this._w, h = this._h;
        if (this._gl && (this._gl.lost || this._gl.w !== w || this._gl.h !== h)) { this._gl.destroy(); this._gl = null; }
        if (!this._gl && !this._glFailed) {
            try { this._gl = new LiveWarpGL(w, h); }
            catch (e) { this._glFailed = true; console.warn('[Direct] WebGL2 indisponible, redressement CPU :', e); }
        }
        if (this._gl && (!stackN || this._gl.canStack)) return this._gl.draw(ctx, F, stackN);
        const rx = new Float32Array(F.nx * F.ny), ry = new Float32Array(F.nx * F.ny);
        for (let i = 0; i < rx.length; i++) { rx[i] = F.xy[2 * i]; ry[i] = F.xy[2 * i + 1]; }
        const shown = ctx.getImageData(0, 0, w, h);
        const out = warpRGBA(shown.data, w, h, denseFromGrid(rx, ry, F.nx, F.ny, F.G, w, h, F.o, F.off));
        if (stackN) {
            this._pushStack(out, new Float32Array(0), stackN);
            const n = this._stack.length;
            for (let i = 0; i < out.length; i++) shown.data[i] = this._stackSum[i] / n;
        } else shown.data.set(out);
        ctx.putImageData(shown, 0, 0);
        return stackN ? this._stack.length : 0;
    }

    /** Ligne d'état. */
    statusText() {
        const s = this.stats;
        if (!s) return '';
        const what = { raw: 'brute', recentered: 'recentrée', stack: `mini-stack ${s.stack}`, corrected: 'corrigée (expérimental)' }[this.mode];
        let t = ` · ${what}${s.surface ? ' · surface' : ''} · netteté ${s.sharpness?.toFixed(4) ?? '—'}`;
        if (s.points) t += ` · ${s.points.valid}/${s.points.total} points, écart ${s.points.dev.toFixed(1)} px`;
        else if (s.note) t += ` · ${s.note}`;
        return t;
    }

    /**
     * Champ par points de contrôle. Référence : moyenne glissante des images
     * recentrées (lissées, ramenées au même éclat). Chaque image est d'abord
     * superposée à la référence d'un bloc, puis chaque point mesure son
     * décalage ; le champ est la solution la plus lisse qui suit les mesures
     * selon leur fiabilité. Null tant que la référence n'a pas assez d'images.
     */
    _pointField(gray, w, h, c, surface = false) {
        const g = smooth(gray, w, h);
        for (let i = 0, k = 1 / c.lum; i < g.length; i++) g[i] *= k;
        let R = this._ref;
        if (!R || Math.abs(c.r - R.r) > 0.15 * R.r) R = this._ref = { r: c.r, n: 0, img: new Float32Array(w * h), pts: null };
        // surface : départ de l'image précédente ; trop décalée, la référence repart d'ici
        if (surface && R.o && Math.hypot(R.o.x, R.o.y) > 0.25 * w) R = this._ref = { r: c.r, n: 0, img: new Float32Array(w * h), pts: null };
        const o = surface ? { ...(R.o ?? { x: 0, y: 0 }) } : { x: c.x - w / 2, y: c.y - h / 2 };
        const bary = { x: o.x, y: o.y };
        let out = null;
        if (R.n >= REF_MIN) {
            if (!R.pts || (R.n - R.at) >= REF_POINTS) { R.pts = pickPoints(R.img, w, h, c.r, surface ? 4 : 2); R.at = R.n; }
            out = R.pts.length >= 8 ? fitPoints(g, w, h, R.pts, o, c.r) : null;
            // léger rappel vers le barycentre : la référence ne dérive pas
            if (out && !surface) { o.x += 0.02 * (bary.x - o.x); o.y += 0.02 * (bary.y - o.y); }
        }
        if (surface) {
            // saut ou changement de scène : la plupart des points ne se retrouvent plus
            if (R.pts?.length >= 8 && (!out || out.valid < 0.4 * out.total)) {
                if (++R.miss >= 3) { this._ref = null; this._ptMsg = 'nouvelle référence'; return null; }
                return out;
            }
            R.miss = 0;
            if (!out && R.n) {   // pas encore de points : décalage d'ensemble seul
                const p = globalShift(R.img, g, w, h, o);
                o.x = p.x; o.y = p.y;
            }
            R.o = { x: o.x, y: o.y };
        }
        const a = 1 / Math.min(R.n + 1, REF_N), m = { cx: o.x, cy: o.y };
        const cur = warpGray(g, w, h, m);
        // surface décalée : hors du cadre de l'image, la référence garde sa valeur
        const x0 = surface && R.n ? Math.max(0, Math.ceil(-o.x)) : 0, x1 = surface && R.n ? Math.min(w, Math.floor(w - o.x)) : w;
        const y0 = surface && R.n ? Math.max(0, Math.ceil(-o.y)) : 0, y1 = surface && R.n ? Math.min(h, Math.floor(h - o.y)) : h;
        for (let y = y0; y < y1; y++) for (let x = x0, i = y * w + x0; x < x1; x++, i++) R.img[i] += a * (cur[i] - R.img[i]);
        R.n++;
        if (!out) this._ptMsg = R.n <= REF_MIN ? `référence ${R.n} / ${REF_MIN}` : 'pas assez de détails';
        return out;
    }

    _pushStack(rgba, gray, keepGray) {
        if (!this._stackSum) { this._stackSum = new Float32Array(rgba.length); this._stackGraySum = new Float32Array(gray.length); }
        this._stack.push(rgba); if (!keepGray) this._stackGray.push(gray);
        for (let i = 0; i < rgba.length; i++) this._stackSum[i] += rgba[i];
        for (let i = 0; i < gray.length; i++) this._stackGraySum[i] += gray[i];
        while (this._stack.length > this.stackN) {
            const o = this._stack.shift(), og = keepGray ? gray : this._stackGray.shift();
            for (let i = 0; i < o.length; i++) this._stackSum[i] -= o[i];
            for (let i = 0; i < og.length; i++) this._stackGraySum[i] -= og[i];
        }
    }
}

/** Décalage d'ensemble (o, modifié) puis champ local de l'image g par rapport à la référence. */
export function fitPoints(g, w, h, P, o, r, step = 0) {
    for (let it = 0; it < 4; it++) {
        let a = 0, b = 0, c = 0, u = 0, v = 0;
        for (const p of P) {
            measure(g, w, h, p, o.x, o.y);
            if (p.corr < 0.3) continue;
            a += p.a; b += p.b; c += p.c; u += p.u; v += p.v;
        }
        const det = a * b - c * c;
        if (!(det > 1e-6 * a * b)) return null;
        const dx = (b * u - c * v) / det, dy = (a * v - c * u) / det;
        o.x += dx; o.y += dy;
        if (Math.hypot(dx, dy) < 0.02) break;
    }
    const G = step || Math.max(8, Math.min(24, Math.round(r / 6)));   // pas de la grille du champ
    const nx = Math.floor((w - 1) / G) + 2, ny = Math.floor((h - 1) / G) + 2, N = nx * ny;
    const rx = new Float32Array(N), ry = new Float32Array(N);
    const at = (f, p) => {
        const gx = p.x / G, gy = p.y / G, i = gx | 0, j = gy | 0, a = gx - i, b = gy - j, k = j * nx + i;
        return (f[k] * (1 - a) + f[k + 1] * a) * (1 - b) + (f[k + nx] * (1 - a) + f[k + nx + 1] * a) * b;
    };
    for (let it = 0; it < 3; it++) {
        const Aa = new Float32Array(N), Ab = new Float32Array(N), Ac = new Float32Array(N), Bx = new Float32Array(N), By = new Float32Array(N);
        for (const p of P) {
            const mx = at(rx, p), my = at(ry, p);
            measure(g, w, h, p, o.x + mx, o.y + my);
            if (p.corr < PT.minCorr) continue;
            // fiabilité : contraste du point face à ce qui ne s'explique pas par un décalage
            const q = 1 / p.s2, a = q * p.a, b = q * p.b, c = q * p.c;
            const bx = q * p.u + a * mx + c * my, by = q * p.v + c * mx + b * my;
            const gx = p.x / G, gy = p.y / G, i = gx | 0, j = gy | 0, fa = gx - i, fb = gy - j;
            for (const [k, t] of [[j * nx + i, (1 - fa) * (1 - fb)], [j * nx + i + 1, fa * (1 - fb)], [(j + 1) * nx + i, (1 - fa) * fb], [(j + 1) * nx + i + 1, fa * fb]]) {
                Aa[k] += t * a; Ab[k] += t * b; Ac[k] += t * c; Bx[k] += t * bx; By[k] += t * by;
            }
        }
        solveMembrane(nx, ny, Aa, Ab, Ac, Bx, By, rx, ry, PT.lambda, 60);
    }
    const vecs = [];
    let s2 = 0, valid = 0;
    for (const p of P) {
        const bad = p.corr < PT.minCorr, vx = at(rx, p), vy = at(ry, p);
        vecs.push({ x: p.x, y: p.y, rx: vx, ry: vy, bad, dot: p.detail ? '#f7f' : '#4ee' });
        if (!bad) { valid++; s2 += vx * vx + vy * vy; }
    }
    const oo = { x: o.x, y: o.y };
    return { grid: { rx, ry, nx, ny, G }, get dense() { return denseFromGrid(rx, ry, nx, ny, G, w, h, oo); }, vecs, valid, total: P.length,
             rms: valid ? Math.sqrt(s2 / valid) : 0, o: oo };
}

// --- calculs ------------------------------------------------------------------

const BAYER_POS = { RGGB: [0, 1, 2, 3], BGGR: [3, 1, 2, 0], GRBG: [1, 0, 3, 2], GBRG: [2, 0, 3, 1] };

/** Moyenne des deux verts de chaque carré Bayer, noir retiré (0–1) ; q > 1 : réduite q fois (moyenne). */
export function lumaHalf(px, meta, q = 1) {
    const W = meta.width, w = Math.floor((W >> 1) / q), h = Math.floor((meta.height >> 1) / q);
    const pos = BAYER_POS[meta.bayer] ?? BAYER_POS.RGGB;
    const off = (k) => (k >> 1) * W + (k & 1);
    const g1 = off(pos[1]), g2 = off(pos[2]);
    const scale = (meta.bit_depth ?? 16) === 8 ? 1 / 255 : 1 / 65535;
    const black = (meta.black_level ?? 0) / 65535;
    const out = new Float32Array(w * h);
    if (q === 1) {
        for (let y = 0, j = 0; y < h; y++)
            for (let x = 0, s = 2 * y * W; x < w; x++, s += 2, j++)
                out[j] = Math.max(0, 0.5 * (px[s + g1] + px[s + g2]) * scale - black);
        return out;
    }
    const k = scale / (2 * q * q);
    for (let y = 0; y < h * q; y++) for (let x = 0, s = 2 * y * W, j = ((y / q) | 0) * w; x < w; x++, j++) {
        let v = 0;
        for (let i = 0; i < q; i++, s += 2) v += px[s + g1] + px[s + g2];
        out[j] += v;
    }
    for (let j = 0; j < out.length; j++) out[j] = Math.max(0, out[j] * k - black);
    return out;
}

/** Luminance de la fenêtre (x0, y0, cw, ch) de l'image affichée, redressée par F (voir _processSurface) ou brute. */
function warpLuma(px, meta, w, h, x0, y0, cw, ch, F) {
    const W = meta.width, pos = BAYER_POS[meta.bayer] ?? BAYER_POS.RGGB;
    const off = (k) => (k >> 1) * W + (k & 1), g1 = off(pos[1]), g2 = off(pos[2]);
    const k = (meta.bit_depth ?? 16) === 8 ? 0.5 / 255 : 0.5 / 65535, black = (meta.black_level ?? 0) / 65535;
    const at = (i) => px[i + g1] + px[i + g2], out = new Float32Array(cw * ch);
    for (let y = 0, n = 0; y < ch; y++) for (let x = 0; x < cw; x++, n++) {
        let X = x0 + x, Y = y0 + y;
        if (F) {
            const gx = Math.min(Math.max((X - F.off) / F.G, 0), F.nx - 1.001), gy = Math.min(Math.max((Y - F.off) / F.G, 0), F.ny - 1.001);
            const i = gx | 0, j = gy | 0, a = gx - i, b = gy - j, p = 2 * (j * F.nx + i), r = p + 2 * F.nx, f = F.xy;
            X += F.o.x + (f[p] * (1 - a) + f[p + 2] * a) * (1 - b) + (f[r] * (1 - a) + f[r + 2] * a) * b;
            Y += F.o.y + (f[p + 1] * (1 - a) + f[p + 3] * a) * (1 - b) + (f[r + 1] * (1 - a) + f[r + 3] * a) * b;
        }
        X = Math.min(Math.max(X, 0), w - 1.001); Y = Math.min(Math.max(Y, 0), h - 1.001);
        const i = X | 0, j = Y | 0, a = X - i, b = Y - j, s = 2 * (j * W + i);
        const v = a || b ? (at(s) * (1 - a) + at(s + 2) * a) * (1 - b) + (at(s + 2 * W) * (1 - a) + at(s + 2 * W + 2) * a) * b : at(s);
        out[n] = Math.max(0, v * k - black);
    }
    return out;
}

/**
 * Surface (Lune, Soleil) plutôt qu'un disque entier sur fond noir : la zone
 * claire du point le plus brillant longe le bord de l'image, ou ne contient
 * qu'une petite part de ce qui est éclairé.
 */
export function isSurface(g, w, h, strict = false) {
    const c = discCenter(g, w, h);
    if (!c) return false;
    // petite zone : seulement si la zone claire longe au moins 30 % du cadre (une
    // planète serrée dans sa ROI peut toucher un bord)
    if (strict) return c.edge > 0.6 * (w + h);
    let lit = 0;
    for (let i = 0; i < g.length; i++) if (g[i] > c.level / 3) lit++;
    // bruit de fond d'une planète faible : rien à voir avec une surface
    if (c.edge > 0.15 * (w + h)) return true;
    return c.m < 0.35 * lit && c.m > 0.002 * w * h;
}

/** Équivalent du disque pour une surface : toute l'image. */
function surfaceFrame(g, w, h) {
    let s = 0;
    for (let i = 0; i < g.length; i++) s += g[i];
    return { x: w / 2, y: h / 2, r: 0.42 * Math.min(w, h), lum: Math.max(s / g.length, 1e-6) };
}

/** Décalage d'ensemble de g par rapport à ref (Lucas-Kanade sur toute l'image, un px sur 3), départ o. */
export function globalShift(ref, g, w, h, o) {
    const p = { x: o.x, y: o.y }, B = Math.round(0.08 * Math.min(w, h));
    for (let it = 0; it < 6; it++) {
        let a = 0, b = 0, c = 0, u = 0, v = 0;
        for (let y = B; y < h - B; y += 3) for (let x = B; x < w - B; x += 3) {
            const k = y * w + x, gx = 0.5 * (ref[k + 1] - ref[k - 1]), gy = 0.5 * (ref[k + w] - ref[k - w]);
            const e = ref[k] - bil(g, w, h, x + p.x, y + p.y);
            a += gx * gx; b += gy * gy; c += gx * gy; u += gx * e; v += gy * e;
        }
        const det = a * b - c * c;
        if (!(det > 1e-6 * a * b)) return { x: o.x, y: o.y };
        const dx = (b * u - c * v) / det, dy = (a * v - c * u) / det;
        p.x += dx; p.y += dy;
        if (Math.hypot(dx, dy) < 0.02) break;
    }
    return Math.hypot(p.x - o.x, p.y - o.y) < 0.08 * w ? p : { x: o.x, y: o.y };
}

/**
 * Disque de la planète : la composante connexe > 30 % du maximum qui contient
 * le point le plus brillant (après un lissage 5×5) ; les autres zones claires
 * (bord d'écran, reflets, texte) ne déplacent plus le barycentre.
 * null sans disque net.
 */
function discCenter(g, w, h) {
    // maximum lissé (moyenne 5×5, sur une maille de 2 px)
    let mx = 0, mi = -1;
    for (let y = 2; y < h - 2; y += 2) for (let x = 2; x < w - 2; x += 2) {
        let s = 0;
        for (let j = -2; j <= 2; j++) for (let i = -2; i <= 2; i++) s += g[(y + j) * w + x + i];
        if (s > mx) { mx = s; mi = y * w + x; }
    }
    if (mi < 0 || mx <= 0) return null;
    const t = 0.3 * mx / 25;
    const seen = new Uint8Array(w * h), stack = [mi];
    seen[mi] = 1;
    let m = 0, sx = 0, sy = 0, edge = 0;
    while (stack.length) {
        const k = stack.pop(), x = k % w, y = (k - x) / w;
        m++; sx += x; sy += y;
        if (x === 0 || y === 0 || x === w - 1 || y === h - 1) edge++;
        if (x > 0 && !seen[k - 1] && g[k - 1] > t) { seen[k - 1] = 1; stack.push(k - 1); }
        if (x < w - 1 && !seen[k + 1] && g[k + 1] > t) { seen[k + 1] = 1; stack.push(k + 1); }
        if (y > 0 && !seen[k - w] && g[k - w] > t) { seen[k - w] = 1; stack.push(k - w); }
        if (y < h - 1 && !seen[k + w] && g[k + w] > t) { seen[k + w] = 1; stack.push(k + w); }
    }
    if (m < 50) return null;
    // éclat moyen du disque
    let lum = 0;
    for (let k = 0; k < seen.length; k++) if (seen[k]) lum += g[k];
    return { x: sx / m, y: sy / m, r: Math.sqrt(m / Math.PI), lum: lum / m, m, edge, level: t };
}

/** Échantillonnage bilinéaire d'un plan (bords prolongés). */
function bil(g, w, h, x, y) {
    x = Math.min(Math.max(x, 0), w - 1.001); y = Math.min(Math.max(y, 0), h - 1.001);
    const i = x | 0, j = y | 0, a = x - i, b = y - j, k = j * w + i;
    return (g[k] * (1 - a) + g[k + 1] * a) * (1 - b) + (g[k + w] * (1 - a) + g[k + w + 1] * a) * b;
}

/** out(x) = g(x + d(x)) ; field : constant {cx, cy} ou dense {fx, fy}. */
export function warpGray(g, w, h, field) {
    const out = new Float32Array(w * h);
    for (let y = 0, k = 0; y < h; y++) for (let x = 0; x < w; x++, k++) {
        const dx = field.fx ? field.fx[k] : field.cx, dy = field.fy ? field.fy[k] : field.cy;
        out[k] = bil(g, w, h, x + dx, y + dy);
    }
    return out;
}

function warpRGBA(src, w, h, field) {
    const out = new Uint8ClampedArray(w * h * 4);
    for (let y = 0, k = 0; y < h; y++) for (let x = 0; x < w; x++, k++) {
        let sx = x + field.fx[k], sy = y + field.fy[k];
        sx = Math.min(Math.max(sx, 0), w - 1.001); sy = Math.min(Math.max(sy, 0), h - 1.001);
        const i = sx | 0, j = sy | 0, a = sx - i, b = sy - j;
        const p00 = (j * w + i) * 4, p10 = p00 + 4, p01 = p00 + w * 4, p11 = p01 + 4, o = k * 4;
        for (let c = 0; c < 3; c++)
            out[o + c] = (src[p00 + c] * (1 - a) + src[p10 + c] * a) * (1 - b) + (src[p01 + c] * (1 - a) + src[p11 + c] * a) * b;
        out[o + 3] = 255;
    }
    return out;
}

/** Lissage 5×5 binomial (séparable). */
export function smooth(g, w, h) {
    const t = new Float32Array(w * h), out = new Float32Array(w * h);
    for (let y = 0, k = 0; y < h; y++) for (let x = 0; x < w; x++, k++)
        t[k] = x < 2 || x >= w - 2 ? g[k] : (g[k - 2] + g[k + 2] + 4 * (g[k - 1] + g[k + 1]) + 6 * g[k]) / 16;
    for (let y = 0, k = 0; y < h; y++) for (let x = 0; x < w; x++, k++)
        out[k] = y < 2 || y >= h - 2 ? t[k] : (t[k - 2 * w] + t[k + 2 * w] + 4 * (t[k - w] + t[k + w]) + 6 * t[k]) / 16;
    return out;
}

/**
 * Points de contrôle sur l'image de référence (éclat moyen 1) : là où elle
 * varie assez pour qu'un décalage se mesure. Les détails (variation dans les
 * deux sens : tache, coin, jonction globe/anneau) passent avant les bords.
 * Chaque point garde son imagette de référence et ses gradients.
 */
export function pickPoints(ref, w, h, r, step = 2, o = null) {
    const R = o?.R ?? Math.max(4, Math.min(10, Math.round(r / 8))), S = 2 * R + 1, M = R + 4;
    const sep = o?.sep ?? Math.max(5, r / PT.spacing), max = o?.max ?? PT_MAX, cand = [];
    const wt = new Float32Array(S * S);
    let sw = 0;
    for (let j = -R, n = 0; j <= R; j++) for (let i = -R; i <= R; i++, n++) sw += wt[n] = Math.exp(-(i * i + j * j) / (0.5 * R * R));
    for (let n = 0; n < wt.length; n++) wt[n] /= sw;
    for (let y = M; y < h - M; y += step) for (let x = M; x < w - M; x += step) {
        let a = 0, b = 0, c = 0;
        for (let j = -R, n = 0; j <= R; j++) for (let i = -R, k = (y + j) * w + x - R; i <= R; i++, n++, k++) {
            const gx = 0.5 * (ref[k + 1] - ref[k - 1]), gy = 0.5 * (ref[k + w] - ref[k - w]);
            a += wt[n] * gx * gx; b += wt[n] * gy * gy; c += wt[n] * gx * gy;
        }
        const m = 0.5 * (a + b), d = Math.sqrt(0.25 * (a - b) ** 2 + c * c), hi = m + d, lo = Math.max(0, m - d);
        if (hi < PT.minLevel ** 2) continue;
        // racines : un limbe très contrasté n'éclipse pas les bandes
        cand.push({ x, y, detail: lo > 0.2 * hi && lo > PT.minLevel ** 2, score: Math.sqrt(hi) + 4 * Math.sqrt(lo) });
    }
    cand.sort((p, q) => q.score - p.score);
    const pts = [];
    for (const p of cand) {
        if (pts.length >= max) break;
        if (pts.some((q) => (q.x - p.x) ** 2 + (q.y - p.y) ** 2 < sep * sep)) continue;
        const t = new Float32Array(S * S), gx = new Float32Array(S * S), gy = new Float32Array(S * S);
        let mt = 0, mx = 0, my = 0;
        for (let j = -R, n = 0; j <= R; j++) for (let i = -R, k = (p.y + j) * w + p.x - R; i <= R; i++, n++, k++) {
            t[n] = ref[k]; gx[n] = 0.5 * (ref[k + 1] - ref[k - 1]); gy[n] = 0.5 * (ref[k + w] - ref[k - w]);
            mt += wt[n] * t[n]; mx += wt[n] * gx[n]; my += wt[n] * gy[n];
        }
        // gradients débarrassés de ce qu'un fond ou un gain local expliquerait
        let tt = 0, tx = 0, ty = 0;
        for (let n = 0; n < t.length; n++) { t[n] -= mt; gx[n] -= mx; gy[n] -= my; tt += wt[n] * t[n] * t[n]; tx += wt[n] * t[n] * gx[n]; ty += wt[n] * t[n] * gy[n]; }
        let a = 0, b = 0, c = 0;
        for (let n = 0; n < t.length; n++) {
            gx[n] -= t[n] * tx / tt; gy[n] -= t[n] * ty / tt;
            a += wt[n] * gx[n] * gx[n]; b += wt[n] * gy[n] * gy[n]; c += wt[n] * gx[n] * gy[n];
        }
        pts.push({ x: p.x, y: p.y, detail: p.detail, R, wt, t, gx, gy, tt, a, b, c, v: 0, u: 0, corr: 0, s2: 1 });
    }
    return pts;
}

/**
 * Mesure d'un point : imagette de g en (p + d) comparée à la référence. Donne
 * le second membre (u, v) des équations du décalage [a c; c b]·δ = (u, v),
 * la corrélation, et s2 = variance inexpliquée (bruit, flou) de l'imagette.
 */
function measure(g, w, h, p, dx, dy) {
    const { R, wt, t, gx, gy, tt } = p, n2 = wt.length;
    const v = measure.buf?.length === n2 ? measure.buf : (measure.buf = new Float32Array(n2));
    let mv = 0;
    for (let j = -R, n = 0; j <= R; j++) for (let i = -R; i <= R; i++, n++) mv += wt[n] * (v[n] = bil(g, w, h, p.x + i + dx, p.y + j + dy));
    let vt = 0, vv = 0;
    for (let n = 0; n < n2; n++) { const q = v[n] - mv; vt += wt[n] * q * t[n]; vv += wt[n] * q * q; }
    p.corr = vv > 0 ? vt / Math.sqrt(vv * tt) : 0;
    const gain = Math.max(0.3, vt / tt);
    let u = 0, z = 0, s = 0;
    for (let n = 0; n < n2; n++) {
        const e = t[n] - (v[n] - mv) / gain;
        u += wt[n] * e * gx[n]; z += wt[n] * e * gy[n]; s += wt[n] * e * e;
    }
    p.u = u; p.v = z;
    // au moins 0,5 % de l'éclat ; ~ une douzaine de mesures indépendantes par imagette
    p.s2 = Math.max(s, 2.5e-5) / 12;
}

/**
 * Champ le plus lisse respectant les données : (A + λ·nb + ε) r = B + λ Σ r_voisins,
 * Gauss-Seidel sur-relaxé, départ du champ précédent (rx, ry modifiés en place).
 */
function solveMembrane(nx, ny, Aa, Ab, Ac, Bx, By, rx, ry, lam, iters) {
    const eps = 0.002 * lam;
    for (let it = 0; it < iters; it++) {
        for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
            const i = y * nx + x;
            let sx = 0, sy = 0, n = 0;
            if (x > 0) { sx += rx[i - 1]; sy += ry[i - 1]; n++; }
            if (x < nx - 1) { sx += rx[i + 1]; sy += ry[i + 1]; n++; }
            if (y > 0) { sx += rx[i - nx]; sy += ry[i - nx]; n++; }
            if (y < ny - 1) { sx += rx[i + nx]; sy += ry[i + nx]; n++; }
            const dd = lam * n + eps, A = Aa[i] + dd, B = Ab[i] + dd, C = Ac[i];
            const bx = Bx[i] + lam * sx, by = By[i] + lam * sy, det = A * B - C * C;
            rx[i] += 1.8 * ((B * bx - C * by) / det - rx[i]);
            ry[i] += 1.8 * ((A * by - C * bx) / det - ry[i]);
        }
    }
}

/** Champ dense (o + interpolation bilinéaire de la grille). */
function denseFromGrid(rx, ry, nx, ny, G, w, h, o, off = 0) {
    const fx = new Float32Array(w * h), fy = new Float32Array(w * h);
    for (let y = 0, k = 0; y < h; y++) {
        const gy = Math.min(Math.max((y - off) / G, 0), ny - 1.001), j = gy | 0, b = gy - j;
        for (let x = 0; x < w; x++, k++) {
            const gx = Math.min(Math.max((x - off) / G, 0), nx - 1.001), i = gx | 0, a = gx - i, n = j * nx + i;
            fx[k] = o.x + (rx[n] * (1 - a) + rx[n + 1] * a) * (1 - b) + (rx[n + nx] * (1 - a) + rx[n + nx + 1] * a) * b;
            fy[k] = o.y + (ry[n] * (1 - a) + ry[n + 1] * a) * (1 - b) + (ry[n + nx] * (1 - a) + ry[n + nx + 1] * a) * b;
        }
    }
    return { fx, fy };
}

/** Points et flèches (décalage local grossi) ; vue brute : placés sur l'image (point + o). */
function drawVectors(ctx, field, refCoords, o, z = 1) {
    ctx.save();
    ctx.lineCap = 'round';
    for (const v of field.vecs) {
        const x = v.x + (refCoords ? 0 : o.x), y = v.y + (refCoords ? 0 : o.y);
        const len = Math.hypot(v.rx, v.ry), L = Math.min(len * VEC_GAIN, 30 * z);
        if (!v.bad && L > 1.5) {
            const ux = v.rx / len, uy = v.ry / len, ex = x + ux * L, ey = y + uy * L, t = Math.min(4 * z, 0.6 * L);
            // couleur : vert < 0,4 px, jaune < 1 px, rouge au-delà (px demi-résolution)
            const color = len < 0.4 ? '#3f6' : len < 1 ? '#fd3' : '#f53';
            // liseré sombre puis trait : lisible sur le disque clair comme sur le ciel
            for (const [style, lw] of [['rgba(0,0,0,.65)', 2.6], [color, 1.3]]) {
                ctx.strokeStyle = style; ctx.lineWidth = lw * z;
                ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(ex, ey);
                ctx.moveTo(ex - t * (0.85 * ux - 0.5 * uy), ey - t * (0.85 * uy + 0.5 * ux));
                ctx.lineTo(ex, ey);
                ctx.lineTo(ex - t * (0.85 * ux + 0.5 * uy), ey - t * (0.85 * uy - 0.5 * ux));
                ctx.stroke();
            }
        }
        ctx.fillStyle = v.bad ? 'rgba(160,160,160,.8)' : v.dot;
        ctx.beginPath(); ctx.arc(x, y, 1.4 * z, 0, 2 * Math.PI); ctx.fill();
    }
    ctx.restore();
}

/** Image réduite 2×2 (moyenne) ; W : largeur de g, w×h : taille réduite. */
export function halve(g, W, w, h) {
    const o = new Float32Array(w * h);
    for (let y = 0, i = 0; y < h; y++) for (let x = 0, k = 2 * y * W; x < w; x++, i++, k += 2) o[i] = 0.25 * (g[k] + g[k + 1] + g[k + W] + g[k + W + 1]);
    return o;
}

/**
 * Netteté d'une surface : laplacien à 8 px du capteur, image lissée à 4 px,
 * la même échelle que le tri de l'empilement (surface_align.js). Le laplacien
 * plus fin utilisé pour une planète ne voit que le bruit sur le relief doux de
 * la Lune.
 */
function surfaceSharpness(g, W, H) {
    const w = W >> 1, h = H >> 1, a = smooth(halve(g, W, w, h), w, h);
    let s = 0, l2 = 0, n = 0;
    for (let y = 2; y < h - 2; y++) for (let x = 2, k = y * w + 2; x < w - 2; x++, k++) {
        const l = 4 * a[k] - a[k - 2] - a[k + 2] - a[k - 2 * w] - a[k + 2 * w];
        l2 += l * l; s += a[k]; n++;
    }
    return s > 0 ? Math.sqrt(l2 / n) / (s / n) : 0;
}

/** Écart-type du laplacien / moyenne, sur le disque (> 30 % du max). */
function sharpness(g, w, h) {
    let mx = 0;
    for (let i = 0; i < g.length; i += 3) if (g[i] > mx) mx = g[i];
    const t = 0.3 * mx;
    let n = 0, s = 0, ls = 0, lss = 0;
    for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
        const k = y * w + x, v = g[k];
        if (v <= t) continue;
        const l = 4 * v - g[k - 1] - g[k + 1] - g[k - w] - g[k + w];
        n++; s += v; ls += l; lss += l * l;
    }
    if (!n || s <= 0) return 0;
    return Math.sqrt(Math.max(lss / n - (ls / n) ** 2, 0)) / (s / n);
}
