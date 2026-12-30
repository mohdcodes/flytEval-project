import { createAnalyst } from './agent.js';
const $ = i => document.getElementById(i), get = async f => { const r = await fetch(f); if (!r.ok) throw Error(f); return r.json() };
const el = (t, c, x) => { const e = document.createElement(t); if (c) e.className = c; if (x != null) e.textContent = x; return e };
const btn = (text, fn, c) => { const b = el('button', c, text); b.type = 'button'; b.onclick = fn; return b };
const D = await get('data.json'), ZN = Object.fromEntries(D.site.zones.map(z => [z.id, z.name])), v = $('v'), o = $('o');
const COL = { person: '#ffd23f', vehicle: '#58c4ff', bicycle: '#7dff9b' }, WHY = {
  after_hours_presence: 'This area closes at 22:00.', loitering: 'Stayed in one small area for 20 seconds or more.', altitude_limit: 'The drone flew at 130 m. The limit is 120 m.',
  repeat_visit: 'Also seen at 09:14. Matched by looks, not by number plate.', static_heat_source: 'Warm but never moved. Probably lamps or equipment.' };
const TITLE = { after_hours_presence: 'People here after closing time', loitering: 'Person loitering', altitude_limit: 'Drone flying too high', repeat_visit: 'Same teal car came back', static_heat_source: 'Warm spots to check' };
// The 'came back' alert fires when the car leaves, so play from the middle of its visit instead.
for (const a of D.alerts) { a.at = a.t; if (a.rule === 'repeat_visit') for (const e of D.entities) for (const x of e.visits) if (a.tracks.includes(x.track)) a.at = (x.t0 + x.t1) / 2 }
const of = id => D.alerts.filter(a => a.flight === id), real = a => a.severity !== 'low';
let F = null, want = null, cur = null;

// ---- ask
// With api/ask set up (hosted on Vercel, or `python -m skywarden serve` with a key) an AI model answers.
// Anywhere else, or if the AI fails, the built-in analyst answers, and the page says which one it was.
let analyst = null; const ai = fetch('api/ask').then(r => r.ok ? r.json() : {}).then(d => d.ai === true).catch(() => false);
function say(text, me) { const m = el('div', me ? 'msg me' : 'msg', text); $('log').append(m); $('log').scrollTop = $('log').scrollHeight; return m }
function reply(m, r, by) {
  m.textContent = r.answer; const seen = r.evidence.filter((e, i, L) => L.findIndex(x => x.flight === e.flight && x.why === e.why) === i).slice(0, 4), note = [by, r.note].filter(Boolean).join(' ');
  if (seen.length) { const c = el('div', 'chips'); c.append(...seen.map(e => btn(`Watch ${e.ts.slice(11, 19)}`, () => watch(e.flight, e.t))).map((b, i) => { b.title = seen[i].why; return b })); m.append(c) }
  if (note) { const d = el('details'); d.append(el('summary', '', 'What this is based on'), el('span', '', note)); m.append(d) }
  m.scrollIntoView({ block: 'nearest' });
}
async function ask(q) {
  say(q, true); $('q').value = ''; const m = say('Checking the day\'s video'); let r = null, by = '';
  if (await ai) try {
    const x = await fetch('api/ask', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ question: q }) }), d = await x.json();
    if (x.ok) { r = d; by = 'Answered by an AI model from the day\'s records.' } else by = `${d.error} This is the built-in answer.`;
  } catch { by = 'The AI could not be reached. This is the built-in answer.' }
  try { r ??= (analyst ??= createAnalyst(await get('index.json'), D.site))(q); reply(m, r, by) }
  catch (e) { console.error(e); analyst = null; m.textContent = 'The day\'s records did not load. Check your connection and ask again.' }
}
const submit = () => { const q = $('q').value.trim(); if (q) ask(q); else { say('Type a question first, or tap one of the examples below.'); $('q').focus() } };
$('go').onclick = submit; $('f').onsubmit = e => { e.preventDefault(); submit() }; $('q').onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); submit() } };
say('Hello. I watched six drone patrols on 29 December. What would you like to know?');
ai.then(on => { if (on) $('who').textContent = 'An AI model looks things up in the day\'s records and writes the answer. If it is unavailable, a built-in analyst answers.' });
$('chips').append(...['Which cars came back today?', 'Any alerts after 10pm?', 'How many people were on the field at midnight?', 'Was anyone at the courts at 3pm?', 'Summarise the day'].map(q => btn(q, () => ask(q))));

// ---- patrols and video. Clips load whole, so jumping to a moment works on any host.
for (const f of D.flights) {
  const n = of(f.id).filter(real), b = btn('', () => open(f.id, 0, true)); b.id = 'b' + f.id;
  b.append(el('b', '', f.start.slice(11, 16)), el('span', '', ZN[f.zone]), el('i', n.some(a => a.severity === 'high') ? 'hot' : '', n.length ? `${n.length} alert${n.length > 1 ? 's' : ''}` : 'No alerts')); $('flights').append(b);
}
const blobs = {}, clip = f => blobs[f.id] ??= fetch('video/' + f.video).then(r => { if (!r.ok) throw Error(r.status); return r.blob() }).then(b => URL.createObjectURL(new Blob([b], { type: 'video/mp4' })));
async function open(id, t = 0, play = false) {
  const f = D.flights.find(f => f.id === id); want = id;
  if (F?.id !== id) {
    v.pause(); $('load').hidden = false; $('load').textContent = 'Loading video'; let u;
    for (const x of D.flights) $('b' + x.id).setAttribute('aria-pressed', x.id === id);
    try { u = await clip(f) } catch { delete blobs[id]; F = null; if (want === id) $('load').textContent = 'This video did not load. Pick the patrol again to retry.'; return }
    if (want !== id) return; F = f; cur = null; v.src = u;
    await new Promise(r => { v.onloadeddata = r; v.onerror = r }); if (want !== id) return; $('load').hidden = true; alerts();
  } else $('load').hidden = true;
  v.currentTime = Math.min(t, F.seconds - .15); if (play) v.play().catch(() => {}); else v.pause();
}
const watch = (id, t) => { document.querySelector('.stage').scrollIntoView({ block: 'nearest', behavior: matchMedia('(prefers-reduced-motion:reduce)').matches ? 'auto' : 'smooth' }); return open(id, Math.max(0, t), false) };
$('play').onclick = () => { if (F) v.paused ? v.play() : v.pause() }; v.onplay = () => $('play').textContent = 'Pause'; v.onpause = () => $('play').textContent = 'Play';
$('seek').oninput = e => { if (F) { v.pause(); v.currentTime = e.target.value / 1000 * (F.seconds - .15) } };

// ---- alerts for the open patrol, one card per kind, one button per moment
function alerts() {
  const A = of(F.id), g = {}; for (const a of A) (g[a.rule] ??= []).push(a);
  $('ah').textContent = `Alerts on this patrol`; $('ticks').replaceChildren(...A.filter(real).map(a => { const i = el('i'); i.style.left = a.t / F.seconds * 100 + '%'; return i }));
  $('alerts').replaceChildren(...(A.length ? Object.entries(g).sort((x, y) => real(y[1][0]) - real(x[1][0])).map(([rule, L]) => {
    const li = el('li', L[0].severity), d = L.filter(a => a.verdict === 'doubtful').length, c = el('div', 'chips');
    const w = el('div'); li.append(w); w.append(el('strong', '', TITLE[rule] || L[0].title), el('p', '', (WHY[rule] || L[0].reason) + (d && rule === 'loitering' ? ` ${d} of these may be false alarms.` : '')));
    c.append(...L.map(a => { const b = btn(a.ts.slice(11, 19), () => open(F.id, a.at)); b.dataset.t = a.at; b.setAttribute('aria-label', `Watch ${a.ts.slice(11, 19)}`); return b })); li.append(c); return li
  }) : [el('li', '', 'Nothing needed attention on this patrol.')]));
}

// ---- drawing
function frame(t) { const i = t * F.fps; let lo = 0, hi = F.frames.length - 1; while (lo < hi) { const m = lo + hi + 1 >> 1; F.frames[m].i <= i + .5 ? lo = m : hi = m - 1 } return F.frames[lo] }
function draw() {
  requestAnimationFrame(draw); if (!F || !v.videoWidth || !$('load').hidden || $('watch').hidden) return;
  const t = v.currentTime, fr = frame(t), r = v.getBoundingClientRect(), k = devicePixelRatio || 1, key = r.width + '|' + r.height + '|' + $('more').open; if (fr === cur && o.dataset.k === key) return; cur = fr; o.dataset.k = key;
  o.width = r.width * k; o.height = r.height * k; o.style.width = r.width + 'px'; o.style.height = r.height + 'px';
  const s = Math.min(r.width / F.width, r.height / F.height), ox = (r.width - F.width * s) / 2, oy = (r.height - F.height * s) / 2, g = o.getContext('2d'); g.scale(k, k); g.font = '600 13px Archivo'; g.lineWidth = 2;
  for (const [id, l, x1, y1, x2, y2] of fr.d) {
    g.strokeStyle = COL[l]; g.strokeRect(ox + x1 * s, oy + y1 * s, (x2 - x1) * s, (y2 - y1) * s); const n = F.sensor === 'rgb' ? (F.names[id] || l).replace('suv', 'SUV') : '';
    if (n) { const w = g.measureText(n).width + 10, y = oy + y1 * s < 20 ? oy + y2 * s : oy + y1 * s - 19; g.fillStyle = COL[l]; g.fillRect(ox + x1 * s - 1, y, w, 19); g.fillStyle = '#101713'; g.fillText(n, ox + x1 * s + 4, y + 14) }
  }
  const p = fr.p; $('clock').textContent = new Date(Date.parse(F.start + 'Z') + t * 1000).toISOString().slice(11, 19); if (!(document.activeElement === $('seek') && v.paused)) $('seek').value = t / (F.seconds - .15) * 1000;
  $('tel').textContent = `Drone: ${p[2].toFixed(0)} m high, battery ${p[4].toFixed(0)}%, at ${p[0].toFixed(5)}, ${p[1].toFixed(5)}. ${F.sensor === 'thermal' ? 'Night camera: warm things look bright.' : 'Day camera.'}`;
  for (const b of $('alerts').querySelectorAll('button')) b.classList.toggle('on', Math.abs(b.dataset.t - t) < 2); if ($('more').open) map(fr);
}
function map(fr) {
  const c = $('map'), r = c.getBoundingClientRect(), k = devicePixelRatio || 1; c.width = r.width * k; c.height = r.height * k; const g = c.getContext('2d'); g.scale(k, k);
  const [x0, y0, x1, y1] = F.bounds, s = Math.min(r.width / (x1 - x0), r.height / (y1 - y0)) * .9, X = e => r.width / 2 + (e - (x0 + x1) / 2) * s, Y = n => r.height / 2 - (n - (y0 + y1) / 2) * s;
  for (const z of D.site.zones) { g.beginPath(); z.polygon.forEach(([e, n], i) => i ? g.lineTo(X(e), Y(n)) : g.moveTo(X(e), Y(n))); g.closePath(); g.fillStyle = z.access === 'open' ? '#f3f3f0' : '#fbe3d8'; g.fill() }
  for (const d of fr.d) { g.beginPath(); g.arc(X(d[6]), Y(d[7]), 5, 0, 7); g.fillStyle = { person: '#8a6200', vehicle: '#1c6fa3', bicycle: '#2b8748' }[d[1]]; g.fill() }
  g.save(); g.translate(X(fr.p[5]), Y(fr.p[6])); g.rotate((fr.p[3] - 90) * Math.PI / 180); g.beginPath(); g.moveTo(12, 0); g.lineTo(-8, 7); g.lineTo(-8, -7); g.closePath(); g.fillStyle = '#16211c'; g.fill(); g.restore();
  g.fillStyle = '#16211c'; g.font = '600 14px Archivo'; g.fillText('Drone', X(fr.p[5]) + 14, Y(fr.p[6]) + 5); const u = [5, 10, 20, 50, 100, 200].find(m => m * s > 50) || 200; g.fillRect(12, r.height - 14, u * s, 2); g.fillText(u + ' m', 12, r.height - 20);
}

// ---- vehicles
const head = el('tr'); head.append(el('th', '', 'Vehicle'), el('th', '', 'Seen at'));
$('cars').append(head, ...D.entities.map(e => { const r = el('tr'), a = el('td', '', e.label[0].toUpperCase() + e.label.slice(1)), b = el('td'); if (e.attrs.make_model_guess) a.append(el('small', '', 'maybe a' + ('AEIOU'.includes(e.attrs.make_model_guess[0]) ? 'n ' : ' ') + e.attrs.make_model_guess)); b.append(...e.visits.map(x => btn(x.ts.slice(11, 16), () => watch(x.flight, (x.t0 + x.t1) / 2)))); r.append(a, b); return r }));

// ---- tabs
function tab() { const id = ['how', 'results'].includes(location.hash.slice(1)) ? location.hash.slice(1) : 'watch'; for (const t of ['watch', 'how', 'results']) { $(t).hidden = t !== id; $('t-' + t).setAttribute('aria-selected', t === id) } if (id !== 'watch') v.pause(); cur = null }
for (const a of document.querySelectorAll('header a[href^="#"]')) a.addEventListener('click', e => { e.preventDefault(); history.replaceState(null, '', a.hash); tab(); scrollTo(0, 0) });
addEventListener('hashchange', tab); tab();
open('F2', 46.5); draw();
