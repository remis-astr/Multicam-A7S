'use strict';
/**
 * LiveDewarp — aides à la mise au point dans le Direct de la page Lucky Stack.
 *
 * Vues (image demi-résolution du Direct) :
 *  - brute : l'image telle qu'elle arrive ;
 *  - recentrée : planète fixe au centre (barycentre du disque) ;
 *  - mini-stack : moyenne glissante des N dernières images recentrées ;
 *  - corrigée (expérimental) : redressement par gabarit du limbe — le bord du
 *    disque est mesuré le long de K rayons, comparé à sa position moyenne sur
 *    les dernières images (moyenne de positions : rien ne se floute), lissée
 *    en ovale ; les écarts, filtrés le long du limbe (harmoniques 2…8),
 *    pilotent un champ lisse (membrane) qui redresse l'image. Points de
 *    contrôle affichés avec « Vecteurs » (cyan, écarts grossis ×5).
 *
 * Mesures sur une vraie vidéo de Jupiter (banc hors-ligne) : le redressement
 * n'y gagne rien — le seeing y est surtout du flou, la déformation reste sous
 * le bruit de mesure du bord ; d'où l'étiquette « expérimental ».
 * Netteté : écart-type du laplacien / moyenne sur le disque, de l'image
 * affichée (à comparer d'un réglage de mise au point à l'autre, même vue).
 */

export const STACK_N = 10;    // images du mini-stack (par défaut, réglable : stackN)
const VEC_GAIN = 5;           // grossissement des écarts affichés
const LIMB_N = 30;            // images moyennées dans le gabarit du limbe
const LIMB_GRID = 8;          // pas de la grille du champ (px demi-résolution)
let LIMB_LAMBDA = 0.05;       // régularité du champ face aux points du limbe
let LIMB_KMAX = 8;            // harmonique la plus haute gardée dans les écarts au gabarit

/** Réglages du redressement (banc d'essai). */
export function setLimbParams({ lambda, kmax } = {}) {
    if (lambda != null) LIMB_LAMBDA = lambda;
    if (kmax != null) LIMB_KMAX = kmax;
}

export class LiveDewarp {
    constructor() {
        this.mode = 'raw';          // 'raw' | 'recentered' | 'stack' | 'corrected'
        this.vectors = false;       // points de contrôle du limbe
        this.stackN = STACK_N;
        this.stats = null;          // dernière mesure (ligne d'état)
        this._w = 0; this._h = 0;
        this._reset();
    }

    get active() { return this.mode !== 'raw' || this.vectors; }

    _reset() {
        this._limb = null;          // gabarit du limbe (profils récents, champ précédent)
        this._stack = [];           // images recentrées (mini-stack), RGBA
        this._stackSum = null;
        this._stackGray = [];
        this._stackGraySum = null;
    }

    /** Vider gabarit et mini-stack (mode, ROI ou cible changés). */
    reset() { this._reset(); this.stats = null; }

    /**
     * Après le dessin d'une image du Direct dans ctx (w×h = demi-résolution) :
     * remplace l'image affichée selon la vue et trace les points de contrôle.
     */
    async process(px, meta, ctx) {
        const w = meta.width >> 1, h = meta.height >> 1;
        if (ctx.canvas.width !== w || ctx.canvas.height !== h) return;
        if (w !== this._w || h !== this._h) { this._w = w; this._h = h; this._reset(); }
        const gray = lumaHalf(px, meta);
        const c = discCenter(gray, w, h);
        if (!c) { this.stats = { note: 'pas de disque' }; return; }
        let o = { x: c.x - w / 2, y: c.y - h / 2 };
        let limb = null;
        if (this.mode === 'corrected' || this.vectors) {
            limb = this._limbField(gray, w, h, c);
            if (limb) o = limb.o;
        }
        // champ de l'image affichée : aucun (brute), recentrage seul, ou redressement
        let field = null;
        if (this.mode === 'corrected') field = limb?.dense ?? null;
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
        // points de contrôle : position du gabarit (vue redressée/recentrée) ou sur l'image brute
        if (this.vectors && limb) drawVectors(ctx, limb, this.mode !== 'raw', o);
        this.stats = {
            limb: limb ? { points: limb.valid, total: limb.total, dev: limb.rms * 2 } : null,   // px natifs
            note: (this.mode === 'corrected' || this.vectors) && !limb ? this._limbMsg : null,
            sharpness: sharpness(sharpGray, w, h),
            stack: this.mode === 'stack' ? this._stack.length : 0,
        };
    }

    /** Ligne d'état. */
    statusText() {
        const s = this.stats;
        if (!s) return '';
        const what = { raw: 'brute', recentered: 'recentrée', stack: `mini-stack ${s.stack}`, corrected: 'corrigée (expérimental)' }[this.mode];
        let t = ` · ${what} · netteté ${s.sharpness?.toFixed(4) ?? '—'}`;
        if (s.limb) t += ` · limbe ${s.limb.points}/${s.limb.total} points, écart ${s.limb.dev.toFixed(1)} px`;
        else if (s.note) t += ` · ${s.note}`;
        return t;
    }

    /**
     * Champ par gabarit du limbe : bord mesuré le long de K rayons, centre
     * affiné (harmonique 1 du profil), gabarit = moyenne des positions du bord
     * sur les dernières images (des positions, pas des pixels : rien ne se
     * floute), lissée en ovale (harmoniques ≤ 4). L'écart de chaque point au
     * gabarit, le long de la normale, est la déformation locale ; le champ
     * entre les points est la solution la plus lisse (membrane) qui les
     * respecte. Null tant que le gabarit n'a pas assez d'images.
     */
    _limbField(gray, w, h, c) {
        if (!this._limb || Math.abs(c.r - this._limb.r0) > 0.15 * this._limb.r0) {
            const K = Math.max(48, Math.min(180, Math.round(2 * Math.PI * c.r / 5)));
            this._limb = { r0: c.r, K, profiles: [], rx: null, ry: null };
        }
        const L = this._limb, K = L.K, r0 = L.r0;
        let cx = c.x, cy = c.y, e = null;
        for (let it = 0; it < 3; it++) {
            e = limbEdges(gray, w, h, cx, cy, r0, K);
            const f = harmFit(e.rho, e.ok, K, 2);
            if (!f) return this._limbNote('limbe introuvable');
            cx += f[1]; cy += f[2];
        }
        e = limbEdges(gray, w, h, cx, cy, r0, K);
        L.profiles.push(e);
        if (L.profiles.length > LIMB_N) L.profiles.shift();
        if (L.profiles.length < 5) return this._limbNote(`gabarit ${L.profiles.length} / 5`);
        // gabarit : moyenne par angle des bords valides, puis ovale lisse
        const mean = new Float32Array(K), mok = new Uint8Array(K);
        for (let i = 0; i < K; i++) {
            let s = 0, n = 0;
            for (const p of L.profiles) if (p.ok[i]) { s += p.rho[i]; n++; }
            if (n >= 3) { mean[i] = s / n; mok[i] = 1; }
        }
        const hf = harmFit(mean, mok, K, 4);
        if (!hf) return this._limbNote('gabarit incomplet');
        const tpl = harmEval(hf, K);
        // écarts au gabarit, aberrants écartés (médiane des voisins)
        const dev = new Float32Array(K), use = new Uint8Array(K);
        for (let i = 0; i < K; i++) if (e.ok[i]) { dev[i] = e.rho[i] - tpl[i]; use[i] = 1; }
        const med = (a) => { const v = a.slice().sort((p, q) => p - q); return v[v.length >> 1] ?? 0; };
        const ad = [];
        for (let i = 0; i < K; i++) if (use[i]) {
            const nb = [];
            for (let j = -3; j <= 3; j++) { const k = (i + j + K) % K; if (j && use[k]) nb.push(dev[k]); }
            ad.push({ i, d: nb.length >= 2 ? Math.abs(dev[i] - med(nb)) : 0 });
        }
        const typ = med(ad.map((a) => a.d)), rej = { edge: 0, ncc: 0, flat: K - ad.length, outlier: 0 };
        for (const a of ad) if (a.d > Math.max(1.5, 4 * typ)) { use[a.i] = 0; rej.outlier++; }
        // filtrage le long du limbe : la déformation réelle est lisse (corrélée
        // sur des dizaines de px), le bruit de mesure de chaque point ne l'est
        // pas ; on ne garde que les harmoniques 2…LIMB_KMAX (0 = « respiration »
        // du rayon due au flou, 1 = décalage, déjà compensé par le recentrage)
        if (LIMB_KMAX >= 2) {
            const df = harmFit(dev, use, K, LIMB_KMAX);
            if (df) {
                df[0] = df[1] = df[2] = 0;
                const sm = harmEval(df, K);
                for (let i = 0; i < K; i++) dev[i] = sm[i];
            }
        }
        // données aux nœuds (répartition bilinéaire) : H = n nᵀ, H·m = Δ·n
        const G = LIMB_GRID, nx = Math.floor((w - 1) / G) + 1, ny = Math.floor((h - 1) / G) + 1, N = nx * ny;
        const Aa = new Float32Array(N), Ab = new Float32Array(N), Ac = new Float32Array(N), Bx = new Float32Array(N), By = new Float32Array(N);
        const vecs = [];
        let s2 = 0, valid = 0;
        for (let i = 0; i < K; i++) {
            const th = 2 * Math.PI * i / K, ux = Math.cos(th), uy = Math.sin(th);
            const qx = w / 2 + tpl[i] * ux, qy = h / 2 + tpl[i] * uy;
            if (!use[i]) { vecs.push({ x: qx, y: qy, rx: 0, ry: 0, bad: true, dot: '#4ee' }); continue; }
            const d = dev[i];
            valid++; s2 += d * d;
            vecs.push({ x: qx, y: qy, rx: d * ux, ry: d * uy, dot: '#4ee' });
            const gx = qx / G, gy = qy / G, i0 = Math.floor(gx), j0 = Math.floor(gy), fa = gx - i0, fb = gy - j0;
            for (const [di, dj, wt] of [[0, 0, (1 - fa) * (1 - fb)], [1, 0, fa * (1 - fb)], [0, 1, (1 - fa) * fb], [1, 1, fa * fb]]) {
                const x = i0 + di, y = j0 + dj;
                if (x < 0 || y < 0 || x >= nx || y >= ny) continue;
                const k = y * nx + x;
                Aa[k] += wt * ux * ux; Ab[k] += wt * uy * uy; Ac[k] += wt * ux * uy;
                Bx[k] += wt * d * ux; By[k] += wt * d * uy;
            }
        }
        if (!L.rx || L.rx.length !== N) { L.rx = new Float32Array(N); L.ry = new Float32Array(N); }
        solveMembrane(nx, ny, Aa, Ab, Ac, Bx, By, L.rx, L.ry, LIMB_LAMBDA, 120);
        const o = { x: cx - w / 2, y: cy - h / 2 };
        const dense = denseFromGrid(L.rx, L.ry, nx, ny, G, w, h, o);
        const out = { rej, dense, valid, total: K, rms: valid ? Math.sqrt(s2 / valid) : 0, vecs, o, tpl, dev, use };
        return out;
    }

    _limbNote(note) { this._limbMsg = note; return null; }

    _pushStack(rgba, gray) {
        if (!this._stackSum) { this._stackSum = new Float32Array(rgba.length); this._stackGraySum = new Float32Array(gray.length); }
        this._stack.push(rgba); this._stackGray.push(gray);
        for (let i = 0; i < rgba.length; i++) this._stackSum[i] += rgba[i];
        for (let i = 0; i < gray.length; i++) this._stackGraySum[i] += gray[i];
        while (this._stack.length > this.stackN) {
            const o = this._stack.shift(), og = this._stackGray.shift();
            for (let i = 0; i < o.length; i++) this._stackSum[i] -= o[i];
            for (let i = 0; i < og.length; i++) this._stackGraySum[i] -= og[i];
        }
    }
}

// --- calculs ------------------------------------------------------------------

const BAYER_POS = { RGGB: [0, 1, 2, 3], BGGR: [3, 1, 2, 0], GRBG: [1, 0, 3, 2], GBRG: [2, 0, 3, 1] };

/** Moyenne des deux verts de chaque carré Bayer, noir retiré (0–1). */
function lumaHalf(px, meta) {
    const W = meta.width, w = W >> 1, h = meta.height >> 1;
    const pos = BAYER_POS[meta.bayer] ?? BAYER_POS.RGGB;
    const off = (k) => (k >> 1) * W + (k & 1);
    const g1 = off(pos[1]), g2 = off(pos[2]);
    const scale = (meta.bit_depth ?? 16) === 8 ? 1 / 255 : 1 / 65535;
    const black = (meta.black_level ?? 0) / 65535;
    const out = new Float32Array(w * h);
    for (let y = 0, j = 0; y < h; y++)
        for (let x = 0, s = 2 * y * W; x < w; x++, s += 2, j++)
            out[j] = Math.max(0, 0.5 * (px[s + g1] + px[s + g2]) * scale - black);
    return out;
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
    let m = 0, sx = 0, sy = 0;
    while (stack.length) {
        const k = stack.pop(), x = k % w, y = (k - x) / w;
        m++; sx += x; sy += y;
        if (x > 0 && !seen[k - 1] && g[k - 1] > t) { seen[k - 1] = 1; stack.push(k - 1); }
        if (x < w - 1 && !seen[k + 1] && g[k + 1] > t) { seen[k + 1] = 1; stack.push(k + 1); }
        if (y > 0 && !seen[k - w] && g[k - w] > t) { seen[k - w] = 1; stack.push(k - w); }
        if (y < h - 1 && !seen[k + w] && g[k + w] > t) { seen[k + w] = 1; stack.push(k + w); }
    }
    return m >= 50 ? { x: sx / m, y: sy / m, r: Math.sqrt(m / Math.PI) } : null;
}

/** Échantillonnage bilinéaire d'un plan (bords prolongés). */
function bil(g, w, h, x, y) {
    x = Math.min(Math.max(x, 0), w - 1.001); y = Math.min(Math.max(y, 0), h - 1.001);
    const i = x | 0, j = y | 0, a = x - i, b = y - j, k = j * w + i;
    return (g[k] * (1 - a) + g[k + 1] * a) * (1 - b) + (g[k + w] * (1 - a) + g[k + w + 1] * a) * b;
}

/** out(x) = g(x + d(x)) ; field : constant {cx, cy} ou dense {fx, fy}. */
function warpGray(g, w, h, field) {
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

/**
 * Bord du disque le long de K rayons depuis (cx, cy) : position (sub-pixel)
 * de la plus forte pente descendante entre 0,7 et 1,3 r, profil moyenné sur
 * trois rayons parallèles ; ok = pente nette (> 25 % de la médiane).
 */
function limbEdges(g, w, h, cx, cy, r, K) {
    const t0 = 0.7 * r, step = 0.5, M = Math.ceil(0.6 * r / step) + 1;
    const rho = new Float32Array(K), str = new Float32Array(K), ok = new Uint8Array(K);
    const v = new Float32Array(M), d = new Float32Array(M);
    for (let i = 0; i < K; i++) {
        const th = 2 * Math.PI * i / K, ux = Math.cos(th), uy = Math.sin(th);
        for (let j = 0; j < M; j++) {
            const t = t0 + j * step;
            let s = 0;
            for (const o of [-3, -1.5, 0, 1.5, 3]) s += bil(g, w, h, cx + ux * t - uy * o, cy + uy * t + ux * o);
            v[j] = s / 5;
        }
        for (let j = 1; j < M - 1; j++) d[j] = v[j + 1] - v[j - 1];
        let jm = 2;
        for (let j = 2; j < M - 2; j++) if (d[j] < d[jm]) jm = j;
        const l = d[jm - 1], c = d[jm], rr = d[jm + 1], den = l - 2 * c + rr;
        const dl = den > 0 ? Math.max(-0.5, Math.min(0.5, 0.5 * (l - rr) / den)) : 0;
        rho[i] = t0 + step * (jm + dl); str[i] = -c;
        ok[i] = jm > 2 && jm < M - 3 ? 1 : 0;
    }
    const sorted = Array.from(str).sort((a, b) => a - b), m = sorted[K >> 1];
    for (let i = 0; i < K; i++) if (str[i] < 0.25 * m || str[i] <= 0) ok[i] = 0;
    return { rho, str, ok };
}

/** Moindres carrés ρ(θ) = a0 + Σ_{k≤kmax} (a_k cos kθ + b_k sin kθ) ; [a0, a1, b1, a2, b2, …] ou null. */
function harmFit(rho, ok, K, kmax) {
    const P = 1 + 2 * kmax, A = new Float64Array(P * P), B = new Float64Array(P), row = new Float64Array(P);
    let n = 0;
    for (let i = 0; i < K; i++) {
        if (!ok[i]) continue;
        const th = 2 * Math.PI * i / K;
        row[0] = 1;
        for (let k = 1; k <= kmax; k++) { row[2 * k - 1] = Math.cos(k * th); row[2 * k] = Math.sin(k * th); }
        for (let a = 0; a < P; a++) { B[a] += row[a] * rho[i]; for (let b = 0; b < P; b++) A[a * P + b] += row[a] * row[b]; }
        n++;
    }
    if (n < 2 * P + 4) return null;
    // Gauss avec pivot partiel
    for (let c = 0; c < P; c++) {
        let p = c;
        for (let r = c + 1; r < P; r++) if (Math.abs(A[r * P + c]) > Math.abs(A[p * P + c])) p = r;
        if (Math.abs(A[p * P + c]) < 1e-9) return null;
        if (p !== c) { for (let k = 0; k < P; k++) { const t = A[c * P + k]; A[c * P + k] = A[p * P + k]; A[p * P + k] = t; } const t = B[c]; B[c] = B[p]; B[p] = t; }
        for (let r = 0; r < P; r++) {
            if (r === c) continue;
            const f = A[r * P + c] / A[c * P + c];
            if (!f) continue;
            for (let k = c; k < P; k++) A[r * P + k] -= f * A[c * P + k];
            B[r] -= f * B[c];
        }
    }
    return Array.from({ length: P }, (_, c) => B[c] / A[c * P + c]);
}

function harmEval(f, K) {
    const out = new Float32Array(K), kmax = (f.length - 1) / 2;
    for (let i = 0; i < K; i++) {
        const th = 2 * Math.PI * i / K;
        let v = f[0];
        for (let k = 1; k <= kmax; k++) v += f[2 * k - 1] * Math.cos(k * th) + f[2 * k] * Math.sin(k * th);
        out[i] = v;
    }
    return out;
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
function denseFromGrid(rx, ry, nx, ny, G, w, h, o) {
    const fx = new Float32Array(w * h), fy = new Float32Array(w * h);
    for (let y = 0, k = 0; y < h; y++) {
        const gy = Math.min(y / G, ny - 1.001), j = gy | 0, b = gy - j;
        for (let x = 0; x < w; x++, k++) {
            const gx = Math.min(x / G, nx - 1.001), i = gx | 0, a = gx - i, n = j * nx + i;
            fx[k] = o.x + (rx[n] * (1 - a) + rx[n + 1] * a) * (1 - b) + (rx[n + nx] * (1 - a) + rx[n + nx + 1] * a) * b;
            fy[k] = o.y + (ry[n] * (1 - a) + ry[n + 1] * a) * (1 - b) + (ry[n + nx] * (1 - a) + ry[n + nx + 1] * a) * b;
        }
    }
    return { fx, fy };
}

/** Flèches (déplacement local grossi) ; vue brute : placées sur l'image (nœud + o). */
function drawVectors(ctx, field, refCoords, o) {
    ctx.save();
    ctx.lineWidth = 1;
    for (const v of field.vecs) {
        const x = v.x + (refCoords ? 0 : o.x), y = v.y + (refCoords ? 0 : o.y);
        if (v.dot) {   // point de contrôle (limbe : cyan, comme chez mala05)
            ctx.globalAlpha = 1; ctx.fillStyle = v.bad ? 'rgba(160,160,160,.8)' : v.dot;
            ctx.beginPath(); ctx.arc(x, y, 1.6, 0, 2 * Math.PI); ctx.fill();
            if (v.bad) continue;
        }
        if (v.bad) {
            ctx.strokeStyle = 'rgba(160,160,160,.8)';
            ctx.strokeRect(x - 1.5, y - 1.5, 3, 3);
            continue;
        }
        const ex = x + v.rx * VEC_GAIN, ey = y + v.ry * VEC_GAIN, len = Math.hypot(v.rx, v.ry);
        // couleur : vert < 1 px, jaune < 2,5 px, rouge au-delà (px demi-résolution)
        ctx.strokeStyle = ctx.fillStyle = len < 1 ? '#3f6' : len < 2.5 ? '#fd3' : '#f53';
        // mesure dans une seule direction (crête), l'autre interpolée : trait plus clair
        ctx.globalAlpha = v.partial ? 0.55 : 1;
        ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(ex, ey); ctx.stroke();
        const ang = Math.atan2(ey - y, ex - x);
        if (len * VEC_GAIN > 3) {
            ctx.beginPath();
            ctx.moveTo(ex, ey);
            ctx.lineTo(ex - 3 * Math.cos(ang - 0.5), ey - 3 * Math.sin(ang - 0.5));
            ctx.lineTo(ex - 3 * Math.cos(ang + 0.5), ey - 3 * Math.sin(ang + 0.5));
            ctx.fill();
        } else {
            ctx.fillRect(x - 0.5, y - 0.5, 1, 1);
        }
    }
    ctx.restore();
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
