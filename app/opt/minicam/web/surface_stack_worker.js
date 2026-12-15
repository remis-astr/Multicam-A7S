'use strict';
/**
 * Empilement Lucky des surfaces (Lune, Soleil, image RAW, pleine résolution
 * ou zone recadrée), à la place du couple cpu_analyze_worker / webgpu_stacking_worker
 * conçu pour les planètes (petites images) :
 *  - l'image brute part telle quelle au GPU (8 Mo en 4K 8 bits au lieu de
 *    133 Mo débayérisés en flottants) ;
 *  - alignement : surface_align.js (relief, image réduite, champ lisse) ;
 *  - empilement : chaque pixel de sortie prend les photosites voisins de sa
 *    position redressée, chacun dans sa couleur ; la turbulence les décale
 *    d'une image à l'autre, aucune interpolation de couleur ;
 *  - sélection par zone : chaque zone du terrain pèse selon sa propre
 *    netteté, une image peut être bonne à gauche et mauvaise à droite.
 *
 * Messages : init, surface-init, surface-frame, get-stack-snapshot, cleanup.
 */
import { SurfaceAligner } from './surface_align.js';

const SHADER = `
struct P { w: u32, h: u32, nx: u32, ny: u32, G: f32, off: f32, zx: u32, zy: u32,
           Z: f32, gain: f32, weight: f32, bits: u32, r: vec2<u32>, b: vec2<u32>, black: f32, pad: f32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> raw: array<u32>;
@group(0) @binding(2) var<storage, read> field: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> zones: array<f32>;
@group(0) @binding(4) var<storage, read_write> num: array<f32>;
@group(0) @binding(5) var<storage, read_write> den: array<f32>;
fn px(x: u32, y: u32) -> f32 {
  let i = y * p.w + x;
  if (p.bits == 8u) { return f32((raw[i >> 2u] >> ((i & 3u) * 8u)) & 255u) / 255.0; }
  return f32((raw[i >> 1u] >> ((i & 1u) * 16u)) & 65535u) / 65535.0;
}
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.w || g.y >= p.h) { return; }
  let q = vec2<f32>(g.xy);
  let a = clamp((q - p.off) / p.G, vec2(0.0), vec2(f32(p.nx), f32(p.ny)) - 1.001);
  let i = vec2<u32>(a); let f = fract(a); let k = i.y * p.nx + i.x;
  let s = q + mix(mix(field[k], field[k + 1u], f.x), mix(field[k + p.nx], field[k + p.nx + 1u], f.x), f.y);
  if (s.x < 1.0 || s.y < 1.0 || s.x > f32(p.w) - 2.0 || s.y > f32(p.h) - 2.0) { return; }
  // poids de la zone (centres de zone, interpolé)
  let za = clamp(q / p.Z - 0.5, vec2(0.0), vec2(f32(p.zx), f32(p.zy)) - 1.0);
  let z0 = vec2<u32>(za); let zf = fract(za);
  let z1 = min(z0 + vec2(1u), vec2(p.zx, p.zy) - vec2(1u));
  let W = p.weight * mix(mix(zones[z0.y * p.zx + z0.x], zones[z0.y * p.zx + z1.x], zf.x),
                         mix(zones[z1.y * p.zx + z0.x], zones[z1.y * p.zx + z1.x], zf.x), zf.y);
  if (W == 0.0) { return; }
  let c = vec2<i32>(round(s));
  var n = vec3<f32>(0.0); var d = vec3<f32>(0.0);
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let e = c + vec2(x, y); let u = vec2<u32>(e);
    let v = vec2<f32>(e) - s;
    let w = exp(-dot(v, v) / 0.72);   // σ = 0,6 px
    let m = u & vec2(1u);
    var ch = 1u;
    if (all(m == p.r)) { ch = 0u; } else if (all(m == p.b)) { ch = 2u; }
    n[ch] += w * ((px(u.x, u.y) - p.black) * p.gain + p.black); d[ch] += w;
  } }
  let o = (g.y * p.w + g.x) * 3u;
  for (var j = 0u; j < 3u; j++) { num[o + j] += W * n[j]; den[o + j] += W * d[j]; }
}`;
// Relecture : moyenne, réduite S fois (aperçu pendant l'empilement)
const READ = `
struct P { w: u32, h: u32, S: u32, W: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> num: array<f32>;
@group(0) @binding(2) var<storage, read> den: array<f32>;
@group(0) @binding(3) var<storage, read_write> res: array<vec4<f32>>;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.W || g.y >= p.h / p.S) { return; }
  var n = vec3<f32>(0.0); var d = vec3<f32>(0.0);
  for (var y = 0u; y < p.S; y++) { for (var x = 0u; x < p.S; x++) {
    let o = ((g.y * p.S + y) * p.w + g.x * p.S + x) * 3u;
    n += vec3(num[o], num[o + 1u], num[o + 2u]); d += vec3(den[o], den[o + 1u], den[o + 2u]);
  } }
  res[g.y * p.W + g.x] = vec4(select(vec3(0.0), n / max(d, vec3(1e-6)), d > vec3(1e-4)), 1.0);
}`;
const POS = { RGGB: [0, 0, 1, 1], BGGR: [1, 1, 0, 0], GRBG: [1, 0, 0, 1], GBRG: [0, 1, 1, 0] };   // R (x, y), B (x, y)

// Images auxquelles une nouvelle se compare. Bien plus que les 50 du chemin
// planètes : sur une fenêtre courte, une mauvaise période ferait entrer ses
// « moins mauvaises » images, qui diluent les bonnes.
// À haute cadence (petite zone), une image sur HISTORY_MS y entre : ~1 min.
const HISTORY = 300, HISTORY_MS = 200;

let dev = null, accP, readP, S = null;

async function initGpu() {
    const ad = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!ad) throw new Error('WebGPU indisponible');
    dev = await ad.requestDevice({ requiredLimits: {
        maxBufferSize: ad.limits.maxBufferSize, maxStorageBufferBindingSize: ad.limits.maxStorageBufferBindingSize } });
    dev.lost.then(() => { dev = null; S = null; });
    const pipe = (code) => dev.createComputePipeline({ layout: 'auto', compute: { module: dev.createShaderModule({ code }), entryPoint: 'main' } });
    accP = pipe(SHADER); readP = pipe(READ);
}

function cleanup() {
    for (const b of S?.buffers ?? []) b.destroy();
    S = null;
}

function setup(o) {
    cleanup();
    const { width: w, height: h } = o, U = GPUBufferUsage;
    const mk = (size, usage) => dev.createBuffer({ size, usage });
    const storage = U.STORAGE | U.COPY_DST;
    const al = new SurfaceAligner(w, h);
    S = { w, h, o, al, boot: [], pool: [], refLum: 0, recent: [], zoneHist: [], count: 0, built: 0, info: null,
          par: mk(80, U.UNIFORM | U.COPY_DST), rpar: mk(16, U.UNIFORM | U.COPY_DST),
          raw: mk(Math.ceil(w * h * (o.bitDepth === 8 ? 1 : 2) / 4) * 4, storage),
          field: mk(64 * 1024 * 8, storage), zones: mk(4 * al.zx * al.zy, storage),
          num: mk(12 * w * h, storage), den: mk(12 * w * h, storage) };
    S.buffers = [S.par, S.rpar, S.raw, S.field, S.zones, S.num, S.den];
    S.bind = dev.createBindGroup({ layout: accP.getBindGroupLayout(0),
        entries: [S.par, S.raw, S.field, S.zones, S.num, S.den].map((buffer, binding) => ({ binding, resource: { buffer } })) });
}

function clearStack() {
    const e = dev.createCommandEncoder();
    e.clearBuffer(S.num); e.clearBuffer(S.den);
    dev.queue.submit([e.finish()]);
    S.count = 0;
}

function accumulate(px, F, zones, lum, weight) {
    const b = new ArrayBuffer(80), u = new Uint32Array(b), f = new Float32Array(b), [rx, ry, bx, by] = POS[S.o.bayer] ?? POS.RGGB;
    u.set([S.w, S.h, F.nx, F.ny]); f[4] = F.G; f[5] = F.off; u[6] = S.al.zx; u[7] = S.al.zy;
    f[8] = S.al.zoneSize; f[9] = S.refLum / lum; f[10] = weight; u[11] = S.o.bitDepth === 8 ? 8 : 16;
    u.set([rx, ry, bx, by], 12); f[16] = S.o.black;
    const q = dev.queue;
    q.writeBuffer(S.par, 0, b);
    q.writeBuffer(S.raw, 0, px.buffer, px.byteOffset, px.byteLength & ~3);
    q.writeBuffer(S.field, 0, F.xy); q.writeBuffer(S.zones, 0, zones);
    const e = dev.createCommandEncoder(), c = e.beginComputePass();
    c.setPipeline(accP); c.setBindGroup(0, S.bind);
    c.dispatchWorkgroups(Math.ceil(S.w / 16), Math.ceil(S.h / 16));
    c.end();
    q.submit([e.finish()]);
}

const pct = (a, k) => { const s = [...a].sort((p, q) => p - q); return s[Math.max(0, Math.min(s.length - 1, Math.floor(k * s.length)))]; };

// Poids par zone : netteté de la zone comparée à ses dernières valeurs. Au
// seuil de sélection la zone entre à moitié, bien au-dessus en entier.
function zoneWeights(zones, keep) {
    const H = S.zoneHist, out = new Float32Array(zones.length);
    if (H.length < 5) return out.fill(1);
    const v = new Array(H.length);
    for (let z = 0; z < zones.length; z++) {
        for (let i = 0; i < H.length; i++) v[i] = H[i][z];
        v.sort((a, b) => a - b);
        const at = (k) => v[Math.max(0, Math.min(v.length - 1, Math.floor(k * v.length)))];
        // plancher de 2 % : aucune zone ne reste vide ; le rapport évite les trous
        const t = at(1 - keep), lo = at(Math.max(0, 1 - 2 * keep)), hi = at(1 - 0.5 * keep);
        const s = zones[z] >= t ? 0.5 + 0.5 * Math.min(1, (zones[z] - t) / Math.max(1e-6, hi - t))
                                : 0.5 * Math.max(0, (zones[z] - lo) / Math.max(1e-6, t - lo));
        // une zone nette pèse plus qu'une zone molle acceptée plus tôt
        const r = Math.min(4, zones[z] / S.zoneRef[z]);
        out[z] = Math.max(0.02, s * s * (3 - 2 * s)) * r * r;
    }
    return out;
}

// Recale et empile une image préparée ; e : { px, p (prepare), score }
function stackOne(e) {
    const F = S.al.field(e.p);
    if (!F || (F.total >= 8 && F.valid < 0.3 * F.total)) return null;
    const keep = Math.min(0.5, S.o.keep), z = S.al.zonesAt(e.p.zones, F.o);
    const w = S.o.elite ? new Float32Array(z.length).fill(1) : zoneWeights(z, keep);
    accumulate(e.px, F, w, e.p.lum, 1);
    S.count++;
    S.info = { valid: F.valid, total: F.total, rms: F.rms };
    if (S.o.elite) S.pool.push({ px: e.px, F, w, lum: e.p.lum, score: e.p.score, exposure_ms: e.exposure_ms, gain: e.gain });
    return F;
}

function frame(px, d) {
    const o = S.o, al = S.al, p = al.prepare(px, { width: S.w, height: S.h, bayer: o.bayer, bit_depth: o.bitDepth, black_level: o.black * 65535 });
    const now = performance.now(), keepHist = S.recent.length < 50 || now - S.histAt >= HISTORY_MS;
    if (keepHist) {
        S.histAt = now;
        S.recent.push(p.score);
        if (S.recent.length > HISTORY) S.recent.shift();
    }
    const e = { px, p, exposure_ms: d.exposure_ms ?? 0, gain: d.gain ?? 0 };
    let accepted = false, reason = null, used = [];
    const clearUsed = () => ({ dExp: used.reduce((a, b) => a + b.exposure_ms, 0), dGain: used.reduce((a, b) => a + b.gain, 0) });
    if (al.pts === null) {
        // collecte de la référence : toutes les images comptent, nettes ou non
        if (!S.refLum) S.refLum = p.lum;
        if (al.addReference(p)) { S.boot.push(e); accepted = true; }
        else if (++S.miss >= 5) { al.n = 0; S.boot = []; S.miss = 0; reason = 'nouvelle référence'; }
        if (al.n && S.boot.length < Math.max(1, o.refFrames)) {
            if (accepted) {   // aperçu pendant la collecte : moyenne recalée d'un bloc
                const k = 2 * al.q, xy = new Float32Array(8);
                for (let i = 0; i < 4; i++) { xy[2 * i] = k * al.last.x; xy[2 * i + 1] = k * al.last.y; }
                accumulate(px, { nx: 2, ny: 2, G: 4 * S.w, off: 0, xy }, new Float32Array(al.zx * al.zy).fill(1), p.lum, 1);
                S.count++;
            }
            return { score: p.score, accepted, reason, count: S.count, collecting: S.boot.length, ...e, dExp: accepted ? e.exposure_ms : 0, dGain: accepted ? e.gain : 0 };
        }
        if (!al.n) return { score: p.score, accepted, reason, count: 0, reset: true, dExp: 0, dGain: 0 };
        // référence prête : le stack est refait contre elle
        al.freeze();
        S.built = al.n;
        clearStack();
        const all = S.boot;
        S.boot = [];
        // zones : les images de la collecte servent d'historique
        for (const b of all) S.zoneHist.push(b.p.zones);
        S.zoneRef = all[0].p.zones.map((_, z) => Math.max(1e-6, all.reduce((a, b) => a + b.p.zones[z], 0) / all.length));
        for (const b of all) {
            if (!o.elite && S.recent.length >= 5 && b.p.score < pct(S.recent, 1 - Math.min(1, 2 * o.keep))) continue;
            if (stackOne(b)) used.push(b);
        }
        if (o.elite) trim();
        return { score: p.score, accepted: true, count: S.count, reset: true, built: S.built, info: S.info, ...poolTotals(used) };
    }
    if (keepHist) {
        S.zoneHist.push(p.zones);
        if (S.zoneHist.length > HISTORY) S.zoneHist.shift();
    }
    // Image retenue : seuil deux fois plus large que le réglage, car c'est
    // ensuite le poids de chaque zone qui trie
    if (o.elite) accepted = S.pool.length < o.poolSize || p.score > S.pool.reduce((m, x) => Math.min(m, x.score), Infinity);
    else accepted = S.recent.length < 5 || p.score >= pct(S.recent, 1 - Math.min(1, 2 * o.keep));
    if (accepted && !stackOne(e)) { accepted = false; reason = 'image non recalée'; }
    if (accepted) used = [e];
    let t = clearUsed();
    if (accepted && o.elite && trim()) t = { ...poolTotals(), reset: true };
    return { score: p.score, accepted, reason, count: S.count, info: S.info, ...t };
}

function poolTotals(used = []) {
    const a = S.o.elite ? S.pool : used;
    return { dExp: a.reduce((x, b) => x + b.exposure_ms, 0), dGain: a.reduce((x, b) => x + b.gain, 0) };
}

// Pool élite : la moins nette est retirée avec son champ et un poids −1 (retrait exact)
function trim() {
    let n = 0;
    while (S.pool.length > S.o.poolSize) {
        let k = 0;
        for (let i = 1; i < S.pool.length; i++) if (S.pool[i].score < S.pool[k].score) k = i;
        const [x] = S.pool.splice(k, 1);
        accumulate(x.px, x.F, x.w, x.lum, -1);
        S.count--; n++;
    }
    S.replaced = (S.replaced ?? 0) + n;
    return n;
}

async function snapshot(scale) {
    const s = Math.max(1, scale | 0), W = Math.floor(S.w / s), H = Math.floor(S.h / s), size = 16 * W * H;
    const out = dev.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const rb = dev.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    try {
        dev.queue.writeBuffer(S.rpar, 0, new Uint32Array([S.w, S.h, s, W]));
        const e = dev.createCommandEncoder(), c = e.beginComputePass();
        c.setPipeline(readP);
        c.setBindGroup(0, dev.createBindGroup({ layout: readP.getBindGroupLayout(0),
            entries: [S.rpar, S.num, S.den, out].map((buffer, binding) => ({ binding, resource: { buffer } })) }));
        c.dispatchWorkgroups(Math.ceil(W / 16), Math.ceil(H / 16));
        c.end();
        e.copyBufferToBuffer(out, 0, rb, 0, size);
        dev.queue.submit([e.finish()]);
        await rb.mapAsync(GPUMapMode.READ);
        return { width: W, height: H, float32Buffer: rb.getMappedRange().slice(0) };
    } finally { out.destroy(); rb.destroy(); }
}

self.onmessage = async ({ data: d }) => {
    try {
        if (d.type === 'init') { await initGpu(); self.postMessage({ type: 'ready' }); }
        else if (d.type === 'surface-init') {
            dev.pushErrorScope('out-of-memory'); dev.pushErrorScope('validation');
            setup(d); S.miss = 0;
            const err = (await dev.popErrorScope()) ?? (await dev.popErrorScope());
            if (err) throw new Error(err.message);
            self.postMessage({ type: 'init-stacking-done' });
        } else if (d.type === 'surface-frame') {
            if (!S) throw new Error('Empilement de surface non initialisé');
            const r = frame(d.pixels, d);
            await dev.queue.onSubmittedWorkDone();
            const pool = S.o.elite ? { size: S.pool.length, capacity: S.o.poolSize, replaced: S.replaced ?? 0,
                minScore: S.pool.length ? S.pool.reduce((m, x) => Math.min(m, x.score), Infinity) : 0,
                bytes: S.pool.reduce((a, x) => a + x.px.byteLength, 0) } : null;
            self.postMessage({ type: 'surface-frame-done', requestId: d.requestId, report: {
                score: r.score, accepted: r.accepted, reason: r.reason, count: r.count, collecting: r.collecting ?? 0,
                reset: !!r.reset, built: S.built, info: r.info ?? null, dExp: r.dExp, dGain: r.dGain, pool } });
        } else if (d.type === 'get-stack-snapshot') {
            if (!S) throw new Error('Empilement de surface non initialisé');
            const r = await snapshot(d.scale ?? 1);
            self.postMessage({ type: 'stack-snapshot-complete', scale: d.scale ?? 1, ...r }, [r.float32Buffer]);
        } else if (d.type === 'cleanup') { cleanup(); self.postMessage({ type: 'cleanup-done' }); }
    } catch (e) {
        const type = { init: 'init-error', 'surface-init': 'init-stacking-error', 'get-stack-snapshot': 'snapshot-error' }[d.type] ?? 'stack-frame-error';
        self.postMessage({ type, requestId: d.requestId, error: e.message });
    }
};
