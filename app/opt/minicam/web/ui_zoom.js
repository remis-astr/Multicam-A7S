'use strict';
/**
 * Zoom numérique de l'aperçu (#preview-box), en fenêtre et en plein écran :
 * molette ou deux doigts (autour du point visé), glisser pour se déplacer,
 * double-clic / double-tap (×3 sur le point ↔ image entière), boutons − / + /
 * ajuster / 1:1, touches + − 0. Affichage seulement : transformation CSS,
 * l'image, le stack et les exports ne changent pas, et les clics sur l'image
 * restent justes (getBoundingClientRect suit la transformation).
 *
 * L'état est la largeur de l'image à l'écran et le point de l'image au centre
 * de la fenêtre, pas une échelle : la vue ne bouge pas quand le canevas change
 * de définition (direct en demi-résolution, aperçu réduit puis stack entier).
 */
const MAX_PX = 16;      // px écran par px d'image, au plus
const STEP = 1.5;       // boutons et touches

export function initZoom() {
    const box = document.getElementById('preview-box');
    if (!box) return;
    const $ = (id) => document.getElementById(id);
    box.classList.add('zoomable');
    const btnOne = $('btn-zoom'), btnIn = $('btn-zoom-in'), btnOut = $('btn-zoom-out'), btnFit = $('btn-zoom-fit');
    const images = [...box.querySelectorAll(':scope > canvas')];
    const image = () => images.find((c) => !c.hidden && c.offsetWidth > 0 && c.width > 0) ?? null;
    let W = null;               // largeur à l'écran, null = ajustée
    let u = 0.5, v = 0.5;       // point de l'image au centre de la fenêtre
    let one = false;            // 1:1 demandé : suit la définition du canevas

    const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
    const oneWidth = (c) => c.width / (window.devicePixelRatio || 1);
    const maxWidth = (c) => Math.max(8 * c.offsetWidth, MAX_PX * c.width);

    function apply() {
        const c = image();
        for (const o of images) if (o !== c) o.style.transform = '';
        if (!c) return;
        if (one) W = oneWidth(c);
        const w0 = c.offsetWidth, h0 = c.offsetHeight;
        if (W !== null && !one && W <= w0 * 1.01) W = null;
        const s = W === null ? 1 : W / w0;
        if (W === null) { c.style.transform = ''; u = v = 0.5; }
        else {
            // jamais de vide d'un côté tant que l'image dépasse de l'autre
            const bw = box.clientWidth, bh = box.clientHeight, w = w0 * s, h = h0 * s;
            u = w > bw ? clamp(u, bw / 2 / w, 1 - bw / 2 / w) : 0.5;
            v = h > bh ? clamp(v, bh / 2 / h, 1 - bh / 2 / h) : 0.5;
            c.style.transformOrigin = '0 0';
            c.style.transform = `translate(${bw / 2 - c.offsetLeft - u * w}px, ${bh / 2 - c.offsetTop - v * h}px) scale(${s})`;
        }
        const zoomed = W !== null;
        box.classList.toggle('zoomed', zoomed);
        if (btnFit) {
            btnFit.textContent = zoomed ? `×${s.toFixed(s < 9.95 ? 1 : 0).replace('.', ',')}` : 'Ajusté';
            btnFit.setAttribute('aria-pressed', zoomed ? 'true' : 'false');
        }
        btnOne?.setAttribute('aria-pressed', one ? 'true' : 'false');
    }
    const fit = () => { W = null; one = false; apply(); };

    // largeur nw en gardant fixe le point de l'image sous (mx, my) (écran) ;
    // to : où ce point doit arriver (milieu des doigts pendant un pincement)
    function zoomTo(nw, mx, my, to = null) {
        const c = image();
        if (!c) return;
        const r = c.getBoundingClientRect(), b = box.getBoundingClientRect();
        const px = (mx - r.left) / r.width, py = (my - r.top) / r.height;
        place(c, nw, px, py, (to?.x ?? mx) - b.left - box.clientLeft, (to?.y ?? my) - b.top - box.clientTop);
    }
    // point (px, py) de l'image placé en (X, Y) de la fenêtre
    function place(c, nw, px, py, X, Y) {
        one = false;
        W = clamp(nw, c.offsetWidth, maxWidth(c));
        const h = W * c.offsetHeight / c.offsetWidth;
        u = px + (box.clientWidth / 2 - X) / W;
        v = py + (box.clientHeight / 2 - Y) / h;
        apply();
    }
    const width = () => image()?.getBoundingClientRect().width ?? 0;
    const centre = () => { const b = box.getBoundingClientRect(); return [b.left + b.width / 2, b.top + b.height / 2]; };
    const step = (k) => { if (image()) zoomTo(width() * k, ...centre()); };

    btnIn?.addEventListener('click', () => step(STEP));
    btnOut?.addEventListener('click', () => step(1 / STEP));
    btnFit?.addEventListener('click', fit);
    btnOne?.addEventListener('click', () => { if (one) fit(); else { one = true; apply(); } });
    addEventListener('keydown', (e) => {
        if (e.ctrlKey || e.metaKey || e.altKey || e.target.closest?.('input, select, textarea')) return;
        if (e.key === '+' || e.key === '=') step(STEP);
        else if (e.key === '-') step(1 / STEP);
        else if (e.key === '0') fit();
        else return;
        e.preventDefault();
    });

    const onTools = (e) => !!e.target.closest?.('.view-tools');
    box.addEventListener('wheel', (e) => {
        if (onTools(e) || !image() || (W === null && e.deltaY > 0)) return;
        e.preventDefault();
        const d = e.deltaY * (e.deltaMode === 1 ? 33 : 1);      // molette en lignes (Firefox)
        zoomTo(width() * Math.exp(-clamp(d, -300, 300) * 0.0015), e.clientX, e.clientY);
    }, { passive: false });

    // Glisser et pincer
    const pts = new Map();
    let g = null, moved = false, lastTap = 0;
    const start = () => {
        const p = [...pts.values()], c = image();
        g = null;
        if (!c || !p.length) return;
        if (p.length === 1) { g = { x: p[0].x, y: p[0].y, u, v }; return; }
        const [a, b] = p, r = c.getBoundingClientRect(), mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2;
        g = { d: Math.hypot(a.x - b.x, a.y - b.y) || 1, w: r.width, px: (mx - r.left) / r.width, py: (my - r.top) / r.height };
    };
    box.addEventListener('pointerdown', (e) => {
        if (!pts.size) moved = false;
        if (onTools(e) || (e.pointerType === 'mouse' && e.button !== 0)) return;
        pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
        start();
    });
    box.addEventListener('pointermove', (e) => {
        if (!pts.has(e.pointerId) || !g) return;
        pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
        const p = [...pts.values()], c = image();
        if (!c) return;
        if (p.length >= 2 && g.d) {
            const [a, b] = p, r = box.getBoundingClientRect();
            moved = true;
            place(c, g.w * Math.hypot(a.x - b.x, a.y - b.y) / g.d, g.px, g.py, (a.x + b.x) / 2 - r.left, (a.y + b.y) / 2 - r.top);
        } else if (W !== null && !g.d) {
            const dx = e.clientX - g.x, dy = e.clientY - g.y;
            if (!moved && Math.abs(dx) + Math.abs(dy) <= 4) return;
            if (!moved) { moved = true; box.classList.add('grabbing'); try { box.setPointerCapture(e.pointerId); } catch {} }
            const r = c.getBoundingClientRect();
            u = g.u - dx / r.width; v = g.v - dy / r.height;
            apply();
        }
    });
    const end = (e) => {
        if (!pts.delete(e.pointerId)) return;
        box.classList.remove('grabbing');
        start();    // un doigt levé : le geste continue avec celui qui reste
        if (e.type === 'pointerup' && !pts.size && !moved && e.pointerType === 'touch') {
            const now = performance.now();
            if (now - lastTap < 300) { toggle(e); lastTap = 0; } else lastTap = now;
        }
    };
    // pointerup suivi même hors de la fenêtre (bouton relâché à côté)
    addEventListener('pointerup', end);
    addEventListener('pointercancel', end);
    const toggle = (e) => { if (W !== null) fit(); else zoomTo(width() * 3, e.clientX, e.clientY); };
    let lastType = 'mouse';
    box.addEventListener('pointerdown', (e) => { lastType = e.pointerType; }, true);
    box.addEventListener('dblclick', (e) => { if (!onTools(e) && lastType !== 'touch' && image()) toggle(e); });
    // un déplacement ne doit pas finir en clic
    box.addEventListener('click', (e) => { if (moved && !onTools(e)) { e.stopPropagation(); e.preventDefault(); moved = false; } }, true);

    // fenêtre redimensionnée, canevas d'une autre définition, direct ↔ stack
    const ro = new ResizeObserver(() => apply());
    ro.observe(box);
    for (const c of images) ro.observe(c);
    document.addEventListener('fullscreenchange', () => { pts.clear(); apply(); });
    apply();
}
