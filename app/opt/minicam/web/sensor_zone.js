// Fenêtre lue par le capteur (A7S, driver imx477_mipi) : à la différence du
// menu « ROI » (recadrage logiciel centré, le capteur lit tout le mode), la
// fenêtre se place sur le capteur lui-même.
//  - clic sur l'aperçu : la fenêtre du mode courant est recentrée sur ce
//    point, pendant le flux (pas de réouverture, effet en 2 images) ;
//    flèches du clavier : pas de 16 px natifs (Maj : 128) ;
//  - rectangle tracé : fenêtre libre de cette taille (mode « zone »), d'où
//    la cadence (moins de lignes et de pixels par ligne) ; caméra rouverte ;
//  - « Plein champ » : mode binné le plus léger lisant tout le capteur, pour
//    choisir une zone ; « Recentrer » : fenêtre au centre.
// Image : instantanés /api/sensor_zone/snapshot.jpg (l'aperçu MJPEG est en
// pause tant qu'un direct Lucky/Live lit /ws/raw).
// Adapté de mc_sensor_zone.js de Rpicamera3 (IMX585). Rien n'apparaît si le
// driver n'a pas de fenêtre déplaçable (/api/sensor_zone renvoie null).
(() => {
  const post = (path, body) => fetch(path, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  }).then((r) => r.json()).catch((e) => ({ error: String(e) }));
  const getZone = () => fetch('/api/sensor_zone').then((r) => r.json()).catch(() => null);

  // Taille alignée comme le fera le serveur, et cadence estimée (formule du driver)
  function zonePreview(z, w, h) {
    const al = (v, lo, s, hi) => Math.min(lo + Math.round((Math.max(lo, Math.min(hi, v)) - lo) / s) * s, hi - (hi - lo) % s);
    const rw = al(w, z.roi_min[0], z.roi_step[0], z.roi_max[0]);
    const rh = al(h, z.roi_min[1], z.roi_step[1], z.roi_max[1]);
    const t = z.timing;
    const line = Math.max(rw * t.bits * t.line_clk_per_bit + t.line_extra, t.line_min);
    return { w: rw, h: rh, fps: t.clock_hz / (line * (rh + t.vblank)) };
  }
  const offText = (z) => (z.crop_offset[0] || z.crop_offset[1] ? ` · décalage ${z.crop_offset[0]}, ${z.crop_offset[1]}` : ' · centré');
  const zoneText = (z) => `${z.mode} ${z.size[0]}×${z.size[1]}${z.binned ? ' (binning)' : ''}${offText(z)}`;

  // Rectangle où l'image est dessinée dans l'<img> ; dimensions de la
  // dernière image chargée (naturalWidth vaut 0 pendant le rechargement)
  function imageBox(img, wrap) {
    const r = img.getBoundingClientRect(), w = wrap.getBoundingClientRect();
    const nw = img.dataset.nw | 0, nh = img.dataset.nh | 0;
    if (!nw || !nh) return null;
    const k = Math.min(r.width / nw, r.height / nh);
    return { x: r.left - w.left + (r.width - nw * k) / 2, y: r.top - w.top + (r.height - nh * k) / 2, k, nw, nh };
  }

  function openDialog(z, onChange) {
    const ov = document.createElement('div');
    ov.style.cssText = 'position:fixed;inset:0;z-index:10000;background:rgba(0,0,0,.88);display:flex;'
      + 'flex-direction:column;align-items:center;justify-content:center;gap:8px;padding:12px;font:14px system-ui,sans-serif;color:#ddd';
    ov.innerHTML = `
      <div style="max-width:900px;text-align:center">Clic : recentrer la fenêtre du capteur sur ce point (flèches : ajuster).
        Tracer un rectangle : le capteur ne lira plus que cette zone.</div>
      <div class="sz-wrap" style="position:relative;touch-action:none;cursor:crosshair;max-width:min(900px,100%)">
        <img style="display:block;max-width:100%;max-height:62vh;min-width:200px;min-height:120px">
        <div class="sz-rect" style="position:absolute;display:none;border:2px solid #fc3;pointer-events:none"></div>
      </div>
      <div class="sz-info" style="min-height:1.2em;text-align:center"></div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;justify-content:center">
        <button type="button" class="sz-center">Recentrer</button>
        <button type="button" class="sz-full">Plein champ</button>
        <button type="button" class="sz-close">Fermer</button>
      </div>`;
    document.body.appendChild(ov);
    const $ = (s) => ov.querySelector(s);
    const wrap = $('.sz-wrap'), img = $('img'), rect = $('.sz-rect'), info = $('.sz-info');
    let busy = false, open = true;
    const show = () => { info.textContent = zoneText(z); };
    show();
    // instantanés en boucle (l'aperçu MJPEG est en pause pendant un direct
    // Lucky/Live) ; une erreur (réouverture) fait réessayer un peu plus tard
    const next = (ms) => setTimeout(() => { if (open) img.src = `/api/sensor_zone/snapshot.jpg?t=${Date.now()}`; }, ms);
    img.onload = () => { img.dataset.nw = img.naturalWidth; img.dataset.nh = img.naturalHeight; next(150); };
    img.onerror = () => next(1000);
    next(0);

    const onKey = (e) => {
      const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
      if (e.key === 'Escape') close();
      if (!d) return;
      e.preventDefault();
      const step = e.shiftKey ? 128 : 16;
      move(z.crop_offset[0] + d[0] * step, z.crop_offset[1] + d[1] * step);
    };
    const close = () => { open = false; img.onload = img.onerror = null; ov.remove(); removeEventListener('keydown', onKey); onChange(z); };
    addEventListener('keydown', onKey);
    $('.sz-close').onclick = close;

    async function move(x, y) {
      if (busy) return;
      busy = true;
      const r = await post('/api/sensor_zone/crop', { x, y });
      busy = false;
      if (r.error) { info.textContent = '⚠ ' + r.error; return; }
      z = r;
      show();
    }
    async function reopen(body) {
      if (busy) return;
      busy = true;
      info.textContent = 'Réouverture de la caméra…';
      const r = await post('/api/sensor_zone/roi', body);
      busy = false;
      if (r.error) { info.textContent = '⚠ ' + r.error; return; }
      location.reload();   // mode, dimensions et menus de la page à jour
    }
    $('.sz-center').onclick = () => move(0, 0);
    $('.sz-full').onclick = () => reopen({ mode: z.full_mode });

    // pixels de l'image reçue (réduite) → pixels natifs ; décalage du point
    // depuis le centre du capteur = décalage de la fenêtre + écart au centre
    const scale = (box) => z.analog[0] / box.nw;
    const local = (e) => { const w = wrap.getBoundingClientRect(); return { x: e.clientX - w.left, y: e.clientY - w.top }; };
    let start = null;
    wrap.addEventListener('pointerdown', (e) => { e.preventDefault(); wrap.setPointerCapture(e.pointerId); start = local(e); });
    wrap.addEventListener('pointermove', (e) => {
      if (!start) return;
      const p = local(e), box = imageBox(img, wrap);
      Object.assign(rect.style, { display: 'block', left: Math.min(p.x, start.x) + 'px', top: Math.min(p.y, start.y) + 'px',
        width: Math.abs(p.x - start.x) + 'px', height: Math.abs(p.y - start.y) + 'px' });
      if (box) {
        const s = scale(box) / box.k;
        const r = zonePreview(z, Math.abs(p.x - start.x) * s, Math.abs(p.y - start.y) * s);
        info.textContent = `Zone ${r.w}×${r.h} · ≈ ${Math.round(r.fps)} i/s`;
      }
    });
    wrap.addEventListener('pointerup', (e) => {
      if (!start) return;
      const a = start, b = local(e), box = imageBox(img, wrap);
      start = null;
      rect.style.display = 'none';
      if (!box) return;
      const s = scale(box);
      const ia = { x: (a.x - box.x) / box.k, y: (a.y - box.y) / box.k };
      const ib = { x: (b.x - box.x) / box.k, y: (b.y - box.y) / box.k };
      const cx = (ia.x + ib.x) / 2, cy = (ia.y + ib.y) / 2;
      const off = { x: Math.round(z.crop_offset[0] + (cx - box.nw / 2) * s),
                    y: Math.round(z.crop_offset[1] + (cy - box.nh / 2) * s) };
      if (Math.abs(b.x - a.x) < 8 && Math.abs(b.y - a.y) < 8) {
        move(off.x, off.y);
        return;
      }
      reopen({ x: off.x, y: off.y, width: Math.round(Math.abs(ib.x - ia.x) * s),
               height: Math.round(Math.abs(ib.y - ia.y) * s) });
    });
  }

  addEventListener('DOMContentLoaded', async () => {
    const z0 = await getZone();
    if (!z0) return;
    // sous le menu « ROI » (Lucky / Live Stack) ou « Mode » (page principale)
    const anchor = (document.getElementById('roi-select') || document.getElementById('res-select'))?.closest('.field');
    if (!anchor) return;
    const f = document.createElement('div');
    f.className = 'field';
    f.innerHTML = `<label title="Fenêtre lue par le capteur : placée sur le capteur lui-même (le menu ROI ne fait que recadrer après lecture) ; une petite zone lit plus vite">Zone capteur</label>
      <button type="button" class="btn-ghost" style="white-space:normal;text-align:left"></button>`;
    anchor.insertAdjacentElement('afterend', f);
    const btn = f.querySelector('button');
    const label = (z) => { btn.textContent = '✛ ' + zoneText(z); };
    label(z0);
    btn.onclick = async () => {
      // une réouverture ou un déplacement pendant un empilement le gâcherait
      const stop = document.getElementById('btn-stop');
      if (stop && !stop.classList.contains('hidden')) {
        alert("Arrêter l'empilement avant de déplacer la zone capteur.");
        return;
      }
      const z = await getZone();
      if (z) openDialog(z, label);
    };
  });
})();
