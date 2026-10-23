// Pastille LCG/HCG à côté des champs gain (A7S, driver starvis2 : IMX585).
// Le gain saisi reste le gain effectif (équivalent LCG) ; à partir du seuil
// (×19 sur l'IMX585) le driver passe seul en gain de conversion haut (HCG :
// sensibilité ×5,85, bruit de lecture plus faible) avec un gain analogique
// réduit d'autant. La pastille suit la valeur du champ (même règle que le
// driver), y compris quand la page la met à jour. Plafond des champs et des
// indications « 1 – 64 » corrigé (×374 sur l'IMX585). Pas de pastille si le
// capteur n'a pas de bascule (/api/gain_info renvoie hcg: null), ni en
// ClearHDR (toujours LCG).
// Case « ClearHDR » à côté du premier champ gain (IMX585 : hdr non null) :
// fusion HG/LG sur le capteur, RAW linéarisé en 16 bits par Multicam ;
// cadence moitié, gain ≤ ×15,85. Caméra rouverte, page rechargée.
(() => {
  const IDS = ['gain-input', 'cam-gain', 'seq-gain'];

  function badge(input, hcg) {
    const b = document.createElement('span');
    b.style.cssText = 'display:inline-block;margin-left:6px;padding:1px 6px;border-radius:8px;'
      + 'font-size:0.75em;font-weight:600;vertical-align:middle;cursor:help;';
    b.title = `Gain de conversion : LCG en dessous de ×${hcg.threshold}, HCG au-dessus `
      + '(choisi par le driver ; même gain effectif, bruit de lecture plus faible en HCG)';
    input.insertAdjacentElement('afterend', b);
    let last = null;
    const update = () => {
      const v = parseFloat(input.value);
      const on = Number.isFinite(v) ? v >= hcg.threshold : hcg.active;
      if (on === last) return;
      last = on;
      b.textContent = on ? 'HCG' : 'LCG';
      b.style.background = on ? '#2e7d32' : '#555';
      b.style.color = '#fff';
    };
    input.addEventListener('input', update);
    input.addEventListener('change', update);
    setInterval(update, 500);   // valeurs posées par la page sans événement
    update();
  }

  function hdrToggle(input, on) {
    const l = document.createElement('label');
    l.style.cssText = 'display:inline-flex;align-items:center;gap:4px;margin-left:8px;font-size:0.85em;cursor:pointer;';
    l.title = 'ClearHDR : le capteur fusionne deux lectures (gain haut et bas) ; '
      + 'dynamique ~14 IL au lieu de ~12, cadence divisée par 2, gain ≤ ×15,85, HCG coupé. '
      + 'RAW linéaire 16 bits (FITS, SER). La caméra est rouverte.';
    const cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.checked = on;
    l.append(cb, 'ClearHDR');
    cb.addEventListener('change', () => {
      cb.disabled = true;
      fetch('/api/hdr', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ enabled: cb.checked }),
      }).then((r) => r.json()).then((res) => {
        if (res.error) { alert('ClearHDR : ' + res.error); cb.checked = !cb.checked; cb.disabled = false; return; }
        location.reload();
      }).catch(() => { cb.checked = !cb.checked; cb.disabled = false; });
    });
    (input.nextElementSibling && input.nextElementSibling.tagName === 'SPAN' ? input.nextElementSibling : input)
      .insertAdjacentElement('afterend', l);
  }

  fetch('/api/gain_info').then((r) => r.json()).then((info) => {
    let hdrDone = false;
    IDS.forEach((id) => {
      const input = document.getElementById(id);
      if (!input) return;
      if (info.gain_max) {
        input.max = info.gain_max;
        const hint = document.querySelector(`label[for="${id}"] .hint`);
        if (hint) hint.textContent = hint.textContent.replace(/\d+(\.\d+)?(?=\)?\s*$)/, info.gain_max);
      }
      if (info.hcg) badge(input, info.hcg);
      if (info.hdr != null && !hdrDone && id !== 'seq-gain') {
        hdrToggle(input, info.hdr);
        hdrDone = true;
      }
    });
  }).catch(() => {});
})();
