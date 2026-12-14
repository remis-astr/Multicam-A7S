// Plate solving de la page Live Stack : résout la trame en cours sur la carte
// (POST /platesolve, service minicam-platesolve), affiche centre, rotation,
// échelle et champ, les objets du catalogue (catalog/catalog.json) présents
// dans le champ, et la direction d'une cible choisie. Les objets et la cible
// sont aussi tracés sur le direct.
//
// La solution est en pixels de l'image réduite 2×2 du mode capteur entier ;
// le direct montre la même réduction (un pixel par carré de Bayer), recadrée
// au centre quand une ROI est choisie : décalage = (entier − ROI) / 2.

const RAD = Math.PI / 180;
const PREF_KEY = 'live.platesolve';

let els = {};
let opts = {};
let objects = null;
let last = null;          // dernière réponse résolue
let busy = false;
let autoTimer = null;
let prefs = { auto: false, target: '' };

// ------------------------------------------------------------ géométrie --
// Projection gnomonique (TAN) sans SIP : écart < 1 px sur les champs ≤ 5°.
function skyToPixel(wcs, raDeg, decDeg) {
  const a = raDeg * RAD, d = decDeg * RAD, a0 = wcs.ra * RAD, d0 = wcs.dec * RAD;
  const cosc = Math.sin(d0) * Math.sin(d) + Math.cos(d0) * Math.cos(d) * Math.cos(a - a0);
  if (cosc <= 0) return null;                      // hémisphère opposé
  const xi = Math.cos(d) * Math.sin(a - a0) / cosc / RAD;
  const eta = (Math.cos(d0) * Math.sin(d) - Math.sin(d0) * Math.cos(d) * Math.cos(a - a0)) / cosc / RAD;
  const [[c11, c12], [c21, c22]] = wcs.cd;
  const det = c11 * c22 - c12 * c21;
  return { x: wcs.crpix[0] + (c22 * xi - c12 * eta) / det,
           y: wcs.crpix[1] + (-c21 * xi + c11 * eta) / det };
}

function sepDeg(ra1, dec1, ra2, dec2) {
  const c = Math.sin(dec1 * RAD) * Math.sin(dec2 * RAD)
          + Math.cos(dec1 * RAD) * Math.cos(dec2 * RAD) * Math.cos((ra1 - ra2) * RAD);
  return Math.acos(Math.max(-1, Math.min(1, c))) / RAD;
}

// ------------------------------------------------------------ formatage --
const fr = (v, n = 1) => v.toLocaleString('fr-FR', { minimumFractionDigits: n, maximumFractionDigits: n });
function hms(raDeg) {
  let s = Math.round(((raDeg % 360) + 360) % 360 / 15 * 36000) / 10;
  const h = Math.floor(s / 3600); s -= h * 3600;
  const m = Math.floor(s / 60); s -= m * 60;
  return `${String(h % 24).padStart(2, '0')} h ${String(m).padStart(2, '0')} min ${fr(s, 1).padStart(4, '0')} s`;
}
function dms(decDeg) {
  const sg = decDeg < 0 ? '−' : '+';
  let s = Math.round(Math.abs(decDeg) * 3600);
  const d = Math.floor(s / 3600); s -= d * 3600;
  const m = Math.floor(s / 60); s -= m * 60;
  return `${sg}${String(d).padStart(2, '0')}° ${String(m).padStart(2, '0')}′ ${String(s).padStart(2, '0')}″`;
}
const angle = (deg) => deg >= 1 ? `${fr(deg, 2)}°` : `${fr(deg * 60, 1)}′`;
// direction dans l'image (haut = haut de l'aperçu)
function direction(dx, dy) {
  const a = Math.atan2(-dy, dx) / RAD;                       // 0 = droite, 90 = haut
  const names = ['à droite', 'en haut à droite', 'en haut', 'en haut à gauche',
                 'à gauche', 'en bas à gauche', 'en bas', 'en bas à droite'];
  return names[((Math.round(a / 45) % 8) + 8) % 8];
}
const label = (o) => o.desig ? `${o.desig.split(' · ')[0]}${o.name ? ` (${o.name})` : ''}` : o.name;

// ------------------------------------------------------------ catalogue --
async function loadCatalog() {
  if (objects) return objects;
  const r = await fetch('/static/catalog/catalog.json');
  const c = await r.json();
  objects = c.objects.filter(o => Number.isFinite(o.ra) && Number.isFinite(o.dec));
  els.targets.innerHTML = objects
    .slice().sort((a, b) => label(a).localeCompare(label(b), 'fr'))
    .map(o => `<option value="${label(o).replace(/"/g, '&quot;')}"></option>`).join('');
  return objects;
}
const findTarget = (txt) => objects?.find(o => label(o) === txt)
  ?? objects?.find(o => (o.desig || '').toLowerCase().replace(/\s/g, '').split('·').includes(txt.toLowerCase().replace(/\s/g, '')))
  ?? objects?.find(o => (o.name || '').toLowerCase() === txt.toLowerCase());

function inField(sol) {
  if (!objects || !sol?.wcs) return [];
  const radius = Math.hypot(sol.fov_width_deg, sol.fov_height_deg) / 2;
  const out = [];
  for (const o of objects) {
    if (sepDeg(o.ra, o.dec, sol.ra, sol.dec) > radius + 1) continue;
    const p = skyToPixel(sol.wcs, o.ra, o.dec);
    if (p && p.x >= 0 && p.y >= 0 && p.x < sol.width && p.y < sol.height) out.push({ o, p });
  }
  return out.sort((a, b) => (a.o.mag ?? 99) - (b.o.mag ?? 99));
}

// ------------------------------------------------------------ affichage --
function showResult() {
  const s = last;
  if (!s) { els.result.textContent = '—'; draw(); return; }
  const lines = [
    `AD       ${hms(s.ra)}`,
    `Déc      ${dms(s.dec)}`,
    `Rotation ${fr(((s.rotation_deg % 360) + 360) % 360, 1)}°${s.parity < 0 ? ' (miroir)' : ''}`,
    `Échelle  ${fr(s.native_scale_arcsec, 2)}″/px`,
    `Champ    ${angle(s.fov_width_deg)} × ${angle(s.fov_height_deg)}`,
    `J2000 · ${s.n_matches} étoiles · ${s.frames > 1 ? `${s.frames} trames moyennées · ` : ''}${fr((s.total_ms ?? 0) / 1000, 2)} s`,
  ];
  els.result.textContent = lines.join('\n');
  const found = inField(s);
  els.objects.textContent = found.length
    ? found.slice(0, 8).map(({ o }) => `• ${label(o)}`).join('\n')
    : 'Aucun objet du catalogue dans le champ.';
  showTargetInfo();
  draw();
}

function showTargetInfo() {
  const t = findTarget(els.target.value.trim());
  if (!els.target.value.trim()) { els.targetInfo.textContent = ''; return; }
  if (!t) { els.targetInfo.textContent = 'Objet inconnu du catalogue.'; return; }
  if (!last?.wcs) { els.targetInfo.textContent = 'Résoudre d’abord le champ.'; return; }
  const d = sepDeg(t.ra, t.dec, last.ra, last.dec);
  const p = skyToPixel(last.wcs, t.ra, t.dec);
  const inside = p && p.x >= 0 && p.y >= 0 && p.x < last.width && p.y < last.height;
  if (inside && d < 0.02 * Math.max(last.fov_width_deg, 1e-3)) { els.targetInfo.textContent = `${label(t)} : centré.`; return; }
  const dir = p ? direction(p.x - last.width / 2, p.y - last.height / 2) : 'hors de l’hémisphère visible';
  els.targetInfo.textContent = `${label(t)} : à ${angle(d)} du centre, ${dir}${inside ? ' (dans le champ)' : ''}.`;
}

function draw() {
  const target = opts.liveShown() ? opts.liveCanvas : opts.stackCanvas;
  const c = els.overlay;
  const show = els.overlayOn.checked && !!last?.wcs && !target.hidden && target.clientWidth > 0
    && opts.liveShown();                   // le stack peut être recadré/aligné : direct seulement
  c.hidden = !show;
  if (!show) return;
  Object.assign(c.style, { left: `${target.offsetLeft}px`, top: `${target.offsetTop}px`,
                           width: `${target.clientWidth}px`, height: `${target.clientHeight}px` });
  c.width = target.width; c.height = target.height;
  const ox = (last.width - target.width) / 2, oy = (last.height - target.height) / 2;
  const g = c.getContext('2d');
  g.clearRect(0, 0, c.width, c.height);
  const col = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim() || '#6cf';
  const k = Math.max(1, c.width / Math.max(1, target.clientWidth));   // traits lisibles une fois réduits
  g.strokeStyle = col; g.fillStyle = col; g.lineWidth = 1.5 * k;
  g.font = `${Math.round(13 * k)}px system-ui, sans-serif`;
  const pxPerDeg = 3600 / last.scale_arcsec;
  for (const { o, p } of inField(last)) {
    const x = p.x - ox, y = p.y - oy;
    // taille du catalogue en minutes d'arc (grand × petit axe, sans angle) : disque de même surface
    const [a = 0, b = a] = o.size ?? [];
    const r = Math.max(8 * k, (Math.sqrt(a * b) / 60) * pxPerDeg / 2);
    g.beginPath(); g.arc(x, y, r, 0, 2 * Math.PI); g.stroke();
    g.beginPath(); g.moveTo(x - 5 * k, y); g.lineTo(x + 5 * k, y);
    g.moveTo(x, y - 5 * k); g.lineTo(x, y + 5 * k); g.stroke();
    // étiquette près du centre de l'objet, gardée dans l'image
    const tw = g.measureText(label(o)).width;
    const lx = Math.min(Math.max(x + 8 * k, 4 * k), c.width - tw - 4 * k);
    const ly = Math.min(Math.max(y - 8 * k, 16 * k), c.height - 6 * k);
    g.fillText(label(o), lx, ly);
  }
  const t = findTarget(els.target.value.trim());
  if (t) {
    const p = skyToPixel(last.wcs, t.ra, t.dec);
    const cx = c.width / 2, cy = c.height / 2;
    if (p) {
      const x = p.x - ox, y = p.y - oy;
      const inside = x >= 0 && y >= 0 && x < c.width && y < c.height;
      g.setLineDash([6 * k, 4 * k]);
      if (inside) {
        g.beginPath(); g.moveTo(cx, cy); g.lineTo(x, y); g.stroke();
      } else {                                   // flèche depuis le centre vers la cible
        const a = Math.atan2(y - cy, x - cx), L = 0.3 * Math.min(c.width, c.height);
        const ex = cx + L * Math.cos(a), ey = cy + L * Math.sin(a);
        g.beginPath(); g.moveTo(cx, cy); g.lineTo(ex, ey); g.stroke();
        g.setLineDash([]);
        g.beginPath(); g.moveTo(ex, ey);
        g.lineTo(ex - 14 * k * Math.cos(a - 0.4), ey - 14 * k * Math.sin(a - 0.4));
        g.lineTo(ex - 14 * k * Math.cos(a + 0.4), ey - 14 * k * Math.sin(a + 0.4));
        g.closePath(); g.fill();
        g.fillText(label(t), ex + 8 * k, ey);
      }
      g.setLineDash([]);
    }
    // réticule au centre de l'aperçu
    g.beginPath(); g.moveTo(cx - 10 * k, cy); g.lineTo(cx + 10 * k, cy);
    g.moveTo(cx, cy - 10 * k); g.lineTo(cx, cy + 10 * k); g.stroke();
  }
}

// ------------------------------------------------------------ solving --
async function solve({ blind = false } = {}) {
  if (busy) return;
  busy = true;
  els.btn.disabled = true;
  els.status.textContent = blind ? 'Résolution sans indication…' : 'Résolution…';
  try {
    await loadCatalog().catch(() => null);
    const r = await fetch('/platesolve', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(blind ? { blind: true } : {}),
    });
    const s = await r.json();
    if (!s.ok) {
      els.status.textContent = `Échec : ${s.error ?? r.status}`;
    } else if (s.status === 'solved') {
      last = s;
      els.status.textContent = `Résolu à ${new Date(s.time * 1000).toLocaleTimeString('fr-FR')}`
        + (s.scale_hint_arcsec ? '' : ' (sans indication)');
      showResult();
    } else {
      els.status.textContent = `Non résolu (${s.n_stars ?? 0} étoiles détectées, `
        + `${fr((s.total_ms ?? 0) / 1000, 1)} s) : ciel, mise au point ou pose à vérifier.`;
    }
  } catch (e) {
    els.status.textContent = `Échec : ${e.message}`;
  } finally {
    busy = false;
    els.btn.disabled = false;
  }
}

function syncAuto() {
  clearInterval(autoTimer);
  autoTimer = null;
  // répétition pendant le cadrage seulement : pendant un empilement la carte a mieux à faire
  if (els.auto.checked && !opts.isStacking()) {
    autoTimer = setInterval(() => { if (!opts.isStacking()) solve(); }, 5000);
    // différé : au lancement d'un empilement, le direct s'arrête avant que le stack existe
    setTimeout(() => { if (!opts.isStacking()) solve(); }, 0);
  }
}

function savePrefs() {
  prefs = { auto: els.auto.checked, target: els.target.value };
  try { localStorage.setItem(PREF_KEY, JSON.stringify(prefs)); } catch {}
}

/** opts : { liveCanvas, stackCanvas, liveShown(): bool, isStacking(): bool } */
// -------------------------------------------- coordonnées dans les FITS --
// Luminance de l'empilement (RGBA float, ligne 0 = haut) réduite bin×bin et
// ramenée en uint16 : même échelle de pixels que la résolution du cadrage.
function stackLuminance(result, bin) {
  const { float32Data: d, width: W, height: H } = result;
  const w = Math.floor(W / bin), h = Math.floor(H / bin);
  const lum = new Float32Array(w * h);
  for (let y = 0; y < h * bin; y++) {
    const row = Math.floor(y / bin) * w;
    for (let x = 0; x < w * bin; x++) {
      const i = (y * W + x) * 4;
      lum[row + Math.floor(x / bin)] += d[i] + d[i + 1] + d[i + 2];
    }
  }
  // haut de l'échelle : 99,99e centile d'un échantillon (pixels chauds écartés)
  const n = Math.min(lum.length, 50000), step = lum.length / n, s = new Float32Array(n);
  for (let k = 0; k < n; k++) s[k] = lum[Math.floor(k * step)];
  s.sort();
  const hi = s[Math.min(n - 1, Math.floor(n * 0.9999))];
  if (!(hi > 0)) return null;
  const out = new Uint16Array(w * h), k = 60000 / hi;
  for (let i = 0; i < lum.length; i++) out[i] = Math.max(0, Math.min(65535, Math.round(lum[i] * k)));
  return { data: out, w, h };
}

/** Cartes FITS des coordonnées de l'empilement : WCS de l'image résolue sur la
 *  carte, sinon centre du dernier cadrage résolu ; [] si rien (jamais d'exception).
 *  framing : false pour un empilement de fichiers (le cadrage caméra n'y est pour rien). */
export async function stackFitsCards(result, { framing = true } = {}) {
  try {
    if (!result?.float32Data || !result.width || !result.height) return { cards: [], note: '' };
    const bin = Math.min(result.width, result.height) >= 800 ? 2 : 1;
    const lum = stackLuminance(result, bin);
    if (!lum) return { cards: [], note: 'image vide : pas de coordonnées' };
    const t = els.target?.value?.trim() ? findTarget(els.target.value.trim()) : null;
    const q = new URLSearchParams({ width: lum.w, height: lum.h, bin, full_height: result.height,
                                   framing: framing ? 1 : 0 });
    if (t) q.set('target', t.desig ? t.desig.split(' · ')[0] : t.name);
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), 15000);
    let s;
    try {
      const r = await fetch(`/platesolve/image?${q}`, {
        method: 'POST', body: lum.data.buffer, signal: ctl.signal,
        headers: { 'Content-Type': 'application/octet-stream' },
      });
      s = await r.json();
    } finally {
      clearTimeout(timer);
    }
    const note = s.source === 'stack' ? `coordonnées résolues (${hms(s.ra)} ${dms(s.dec)})`
      : s.source === 'framing' ? 'image non résolue : centre du cadrage seulement'
      : 'sans coordonnées (image non résolue, pas de cadrage résolu)';
    return { cards: s.cards ?? [], note };
  } catch (e) {
    return { cards: [], note: `sans coordonnées (${e.name === 'AbortError' ? 'délai dépassé' : e.message})` };
  }
}

export function initPlateSolve(o) {
  opts = o;
  const $ = (id) => document.getElementById(id);
  els = {
    btn: $('ps-solve'), blind: $('ps-blind'), auto: $('ps-auto'), status: $('ps-status'),
    result: $('ps-result'), objects: $('ps-objects'), target: $('ps-target'),
    targets: $('ps-targets'), targetInfo: $('ps-target-info'), overlayOn: $('ps-overlay'),
    overlay: $('ps-canvas'),
  };
  try { prefs = { ...prefs, ...JSON.parse(localStorage.getItem(PREF_KEY) || '{}') }; } catch {}
  els.target.value = prefs.target || '';
  els.btn.addEventListener('click', () => solve());
  els.blind.addEventListener('click', () => solve({ blind: true }));
  els.auto.addEventListener('change', () => { savePrefs(); syncAuto(); });
  els.target.addEventListener('input', () => { savePrefs(); showTargetInfo(); draw(); });
  els.overlayOn.addEventListener('change', draw);
  new ResizeObserver(draw).observe(opts.liveCanvas);
  loadCatalog().then(showTargetInfo).catch(() => {});
  fetch('/platesolve/last').then(r => r.ok ? r.json() : null).then(s => {
    if (s && !last) { last = s; showResult(); }
  }).catch(() => {});
  return {
    /** à appeler quand l'empilement démarre ou s'arrête, et quand le direct change */
    refresh() { syncAuto(); draw(); },
  };
}
