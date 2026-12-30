// The analyst for the demo page: the same rules as skywarden/agent.py, on the same index rows.
// tests/test_web_agent.py asks both the same questions and fails if their answers differ.
const COLOURS = ['white', 'black', 'red', 'blue', 'teal', 'green', 'grey', 'gray', 'silver', 'yellow', 'orange', 'brown'];
const TYPES = ['sedan', 'hatchback', 'suv', 'pickup', 'truck', 'van'], MAKES = ['ford', 'f150', 'f-150', 'toyota', 'prius', 'porsche', 'audi'];
const SYN = { guy: 'person', man: 'person', woman: 'person', pedestrian: 'person', bike: 'bicycle', cyclist: 'bicycle', carpark: 'car park' };
const STOP = new Set('a an the is are was were did do does any anyone anything there what when where which who how many much show me find list tell about of in on at to near by with and or for from today day all see saw seen please have has been it its this that i we us you your happened happen footage frame frames video drone camera'.split(' '));
const PLACE_TIME = new Set('visit visited north car park courts court sports field ring road main gate lot zone midnight noon night tonight morning afternoon evening after before between at pm am hours closing'.split(' '));
const hhmm = ts => ts.slice(11, 16), nOf = (n, one, many) => `${n} ${n === 1 ? one : many || one + 's'}`, words = q => q.match(/[a-z]+/g) || [];
const an = x => ('AEIOU'.includes(x[0]) ? 'an ' : 'a ') + x, about = (n, one, many) => (n > 1 ? 'about ' : '') + nOf(n, one, many) + (n > 1 ? ' at once' : '');
const count = a => { const m = new Map; for (const x of a) m.set(x, (m.get(x) || 0) + 1); return [...m] }, by = (...k) => (a, b) => { for (const f of k) { const x = f(a), y = f(b); if (x < y) return -1; if (x > y) return 1 } return 0 };

export function createAnalyst(rows, site) {
  const T = { flights: [], frames: [], tracks: [], entities: [], alerts: [], scenes: [] }; for (const r of rows) T[r.table].push(r);
  const zones = Object.fromEntries(site.zones.map(z => [z.id, z.name])), Z = z => zones[z] || 'unmapped area', day = T.flights.map(f => f.start).sort()[0].slice(0, 10);
  const plus = (ts, s) => new Date(Date.parse(ts + 'Z') + s * 1000).toISOString().slice(0, 19), next = plus(day + 'T00:00:00', 86400).slice(0, 10);
  const inside = (p, ts, zone) => (!p.start || ts >= p.start) && (!p.end || ts < p.end) && (!p.zone || zone === p.zone);
  const tools = {
    coverage: p => T.flights.filter(f => (!p.start || plus(f.start, f.seconds) >= p.start) && (!p.end || f.start < p.end) && (!p.zone || f.zone === p.zone)).sort(by(f => f.start)),
    vehicles: p => T.entities.map(e => ({ ...e, attrs: JSON.parse(e.attrs), visits: JSON.parse(e.visits).filter(v => inside(p, v.ts, v.zone)) })).filter(e => e.visits.length && (!p.colour || e.attrs.colour.replace('gray', 'grey') === p.colour.replace('gray', 'grey')) && (!p.type || e.attrs.type === p.type)),
    busiest: (c, p) => { const m = {}; for (const f of T.frames) if (f[c] > 0 && inside(p, f.ts, f.zone) && !(m[f.flight]?.n >= f[c])) m[f.flight] = { ...f, n: f[c] }; return Object.values(m).sort(by(f => f.ts)) },
    alerts: p => T.alerts.filter(a => inside(p, a.ts, a.zone) && (!p.rule || (p.rule === 'safety' ? ['vehicle_near_person', 'altitude_limit', 'low_battery', 'telemetry_lost'].includes(a.rule) : a.rule === p.rule))).sort(by(a => a.ts)),
    search: (text, p) => {                                     // word search over frame captions, rarer words count for more
      const stem = w => w.replace(/(ing|ed|es|s)$/, ''), want = [...new Set(words(text).filter(w => !STOP.has(w)).map(stem))]; if (!want.length) return [];
      const F = T.frames.filter(f => inside(p, f.ts, f.zone)).map(f => ({ f, w: words(f.caption.toLowerCase()).map(stem) })), df = want.map(w => F.filter(x => x.w.includes(w)).length);
      let hits = F.map(x => ({ f: x.f, has: want.map(w => x.w.includes(w)), len: x.w.length })); const all = hits.filter(h => h.has.every(Boolean)); hits = all.length ? all : hits.filter(h => h.has.some(Boolean));
      const score = h => h.has.reduce((s, y, i) => s + (y ? Math.log(1 + F.length / df[i]) : 0), 0) / (1 + h.len / 60), out = [];
      for (const { f } of hits.sort((a, b) => score(b) - score(a))) if (out.every(m => m.flight !== f.flight || Math.abs(m.t - f.t) > 5)) { out.push(f); if (out.length === 6) break }
      return out },
  };

  function period(q) {
    const at = (h, m = 0) => `${h >= 6 ? day : next}T${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:00`;
    const clock = (h, m, ap) => { h = +h; m = +(m || 0); if (ap === 'pm' && h < 12) h += 12; if (ap === 'am' && h === 12) h = 0; return h < 24 && m < 60 ? at(h, m) : null };
    if (/between|after|since|before/.test(q)) q = q.replaceAll('midnight', '12am').replace(/\bnoon\b/g, '12pm');
    const X = '(\\d{1,2})(?::(\\d\\d))?\\s*(am|pm)?'; let m;
    if (m = q.match(new RegExp(`between ${X} and ${X}`))) return [clock(m[1], m[2], m[3] || m[6]), clock(m[4], m[5], m[6])];
    if (m = q.match(new RegExp(`\\b(?:after|since) ${X}(?![\\d%])`))) return [clock(m[1], m[2], m[3]), null];
    if (m = q.match(new RegExp(`\\bbefore ${X}(?![\\d%])`))) return [null, clock(m[1], m[2], m[3])];
    if ((m = q.match(new RegExp(`\\b(?:at|around|about) ${X}(?!\\d)`))) && (m[2] || m[3])) { const c = clock(m[1], m[2], m[3]); if (c) return [plus(c, -1800), plus(c, 1800)] }
    if (/after hours|after closing/.test(q)) return [at(22), at(5, 59)];
    if (q.includes('midnight')) return [at(23, 45), at(1)]; if (q.includes('morning')) return [at(6), at(12)]; if (q.includes('afternoon')) return [at(12), at(17)];
    if (/tonight|night|evening/.test(q)) return [q.includes('evening') ? at(17) : at(21), at(5, 59)];
    return [null, null] }
  function zone(q) {
    q = q.replace('carpark', 'car park'); for (const [z, n] of Object.entries(zones)) if (q.includes(n.toLowerCase())) return z;
    for (const [w, z] of [['gate', 'main_gate_lot'], ['court', 'courts'], ['field', 'sports_field'], ['track', 'sports_field'], ['ring', 'ring_road'], ['road', 'ring_road'], ['car park', 'north_car_park'], ['lot', 'main_gate_lot']]) if (new RegExp(`\\b${w}s?\\b`).test(q)) return z;
    return null }
  function plan(question) {
    let q = question.toLowerCase(); const [start, end] = period(q), z = zone(q), p = {}; if (start) p.start = start; if (end) p.end = end; if (z) p.zone = z; q = q.replace(/\bcar ?park\b/g, 'zone');
    const colour = COLOURS.find(c => new RegExp(`\\b${c}\\b`).test(q)), type = TYPES.find(t => new RegExp(`\\b${t}s?\\b`).test(q));
    if (/\balerts?\b|\bwarnings?\b|\bincidents?\b|suspicious|too high|attention|loiter|trespass|unsafe|safety|\bclose to\b/.test(q)) { const rule = q.includes('loiter') ? 'loitering' : /unsafe|safety|close to|too high/.test(q) ? 'safety' : null; return ['alerts', rule ? { ...p, rule } : p, {}] }
    if (/summar|overview|report|brief|what happened|anything happen/.test(q)) return ['summary', p, {}];
    if (/\b(coverage|flights?|patrols?|flew|fly|battery|altitude)\b/.test(q)) return ['coverage', p, {}];
    if (colour || type || /\b(vehicles?|cars?|ford|f-?150|toyota|prius|porsche|audi|plate)\b/.test(q)) {
      if (q.includes('plate')) return ['unsupported', {}, { what: 'number plates' }];
      return ['vehicles', { ...p, ...(colour && { colour }), ...(type && { type }) }, { make: MAKES.find(m => q.includes(m)), repeat: /twice|again|return|repeat|more than once|came back/.test(q) }] }
    if (/face|identify|who (is|was|are|were)\b|\bname\b/.test(q)) return ['unsupported', {}, { what: "a person's identity" }];
    if (/how many|count|number of|busiest|crowd/.test(q) && /people|person|pedestrian|visitors?|anyone|bicycl|bike|cyclist/.test(q)) return ['count', p, { label: /bicycl|bike|cyclist/.test(q) ? 'bicycle' : 'person' }];
    const rest = words(q).filter(w => !STOP.has(w) && !PLACE_TIME.has(w)), m = q.match(/\b(anyone|anybody|people|person|pedestrians?|someone|bicycles?|bikes?|cyclists?)\b/);
    if (m && Object.keys(p).length && rest.length <= 1) return ['count', p, { label: /^(bi|cy)/.test(m[1]) ? 'bicycle' : 'person' }];
    return ['search', p, { text: words(q).map(w => SYN[w] || w).join(' ') }] }

  const ev = (flight, t, ts, why) => ({ flight, t: Math.round(t * 100) / 100, ts, why }), titles = al => count(al.map(x => x.title)).map(([k, n]) => n === 1 ? k : `${k} x${n}`).join('; ');
  const seen = p => { const f = tools.coverage(p); return f.length ? [`Based on ${nOf(f.length, 'patrol')}, ${(f.reduce((s, x) => s + x.seconds, 0) / 60).toFixed(1)} minutes of video. I can't speak for the time in between.`, f] : ["The drone was not flying then, so I can't say either way.", f] };
  const order = by(x => x.severity !== 'high', x => x.ts);
  const DO = {
    vehicles(p, a) { let r = tools.vehicles(p), [note, f] = seen(p); if (!f.length) return [note, '', []];
      if (a.make) r = r.filter(e => (e.attrs.make_model_guess || '').toLowerCase().replaceAll('-', '').includes(a.make.replaceAll('-', ''))); if (a.repeat) r = r.filter(e => e.visits.length > 1);
      if (f.some(x => x.sensor === 'thermal')) note += ' Night video is thermal and shows no colour or model, so night vehicles are not listed.';
      if (!r.length) return [`No ${[p.colour, a.make, p.type || 'vehicle'].filter(Boolean).join(' ')} ${a.repeat ? 'came back more than once' : 'was seen'}.`, note, []];
      const L = r.map(e => { const n = e.visits.length, g = e.attrs.make_model_guess; return `${e.label[0].toUpperCase() + e.label.slice(1)}${g ? ` (maybe ${an(g)})` : ''}: seen ${n === 1 ? 'once' : n === 2 ? 'twice' : n + ' times'}, at ${e.visits.map(v => hhmm(v.ts)).join(' and ')}, ${Z(e.visits[0].zone)}.` });
      if (r.some(e => e.visits.length > 1)) note = 'Matched by looks (colour, type, model), not by number plate. ' + note;
      return [(r.length === 1 ? L : [`${r.length} different vehicles.`, ...L]).join('\n'), note, r.flatMap(e => e.visits.map(v => ev(v.flight, (v.t0 + v.t1) / 2, v.ts, e.label)))] },
    count(p, a) { const col = a.label === 'person' ? 'people' : 'bicycles', many = a.label === 'person' ? col : undefined, b = tools.busiest(col, p), [note, f] = seen(p); if (!f.length) return [note, '', []]; if (!b.length) return [`No ${col} were seen.`, note, []];
      return [b.map(r => `${Z(r.zone)}: ${about(r.n, a.label, many)}, at ${hhmm(r.ts)}.`).join('\n'), 'This is the busiest moment of each patrol, and an estimate. ' + note, b.map(r => ev(r.flight, r.t, r.ts, `${nOf(r.n, a.label, many)} in view`))] },
    alerts(p) { let r = tools.alerts(p), [note, f] = seen(p); if (!f.length) return [note, '', []]; const main = r.filter(x => x.severity !== 'low'), low = r.length - main.length; if (!main.length) return ['No alerts.', note, []];
      const g = new Map; for (const x of main) { const k = x.flight + x.title; g.set(k, [...(g.get(k) || []), x]) }
      const L = [...g.values()].map(a => { const d = a.filter(x => x.verdict === 'doubtful').length; return `${hhmm(a[0].ts)}  ${a[0].title}${a.length > 1 ? `, ${a.length} times` : ''}${d ? ` (${d} possibly false)` : ''}.` });
      if (low) note = `${nOf(low, 'more spot')} gave off heat but never moved, so probably lamps or equipment. ` + note;
      return [`${nOf(main.length, 'alert')}.\n${L.join('\n')}`, note, main.sort(order).map(x => ev(x.flight, x.t, x.ts, x.title))] },
    coverage(p) { const r = tools.coverage(p); return r.length ? [`${nOf(r.length, 'patrol')}.\n` + r.map(x => `${hhmm(x.start)}  ${Z(x.zone)}, ${x.seconds.toFixed(0)} seconds.`).join('\n'), '', r.map(x => ev(x.id, 0, x.start, Z(x.zone)))] : ['No patrols in that period.', '', []] },
    summary(p) { const [note, fl] = seen(p); if (!fl.length) return [note, '', []]; const al = tools.alerts(p).filter(x => x.severity !== 'low'), cars = tools.vehicles(p), b = Object.fromEntries(tools.busiest('people', p).map(x => [x.flight, x]));
      const L = fl.map(f => { const bits = count(cars.flatMap(e => e.visits.filter(v => v.flight === f.id).map(() => e.label))).map(([k, n]) => n === 1 ? k : `${k} x${n}`); if (b[f.id]) bits.push(about(b[f.id].n, 'person', 'people')); const x = titles(al.filter(q => q.flight === f.id)); return `${hhmm(f.start)}  ${Z(f.zone)}: ${bits.join(', ') || 'quiet'}.${x ? ` Alert: ${x}.` : ''}` });
      return [L.join('\n'), note, al.sort(order).map(x => ev(x.flight, x.t, x.ts, x.title))] },
    unsupported: (p, a) => [`I can't answer that. This system does not record ${a.what}.`, 'The video is too coarse for it, and people are never identified on purpose.', []],
    search(p, a) { const r = tools.search(a.text, p), [note, f] = seen(p), what = x => x.caption.slice(x.caption.indexOf(': ') + 2); if (!f.length) return [note, '', []]; if (!r.length) return ['I found nothing about that in the video.', note, []];
      return [[`${nOf(r.length, 'matching moment')}.`, ...r.slice(0, 3).map(x => `${hhmm(x.ts)}  ${Z(x.zone)}: ${what(x)}`)].join('\n'), note, r.map(x => ev(x.flight, x.t, x.ts, what(x).slice(0, 90)))] },
  };
  const answer = question => { const [intent, p, a] = plan(question), [answer, note, evidence] = DO[intent](p, a); return { answer, note, evidence: evidence.slice(0, 8), intent } };
  // Read-only lookups for the AI version of the analyst (api/ask.js).
  answer.context = { day, zones, flights: T.flights };
  answer.lookup = (name, a = {}) => {
    const p = Object.fromEntries(['start', 'end', 'zone', 'colour', 'type', 'rule'].filter(k => a[k]).map(k => [k, String(a[k])]));
    const trim = f => ({ flight: f.flight, t: f.t, ts: f.ts, zone: f.zone, ...(f.n != null && { n: f.n }), caption: f.caption });
    if (name === 'coverage') return tools.coverage(p); if (name === 'vehicles') return tools.vehicles(p); if (name === 'alerts') return tools.alerts(p);
    if (name === 'busiest') { if (!['people', 'vehicles', 'bicycles'].includes(a.column ?? 'people')) throw Error('unknown column'); return tools.busiest(a.column ?? 'people', p).map(trim) }
    if (name === 'search_frames') return tools.search(String(a.text || ''), p).map(trim);
    if (name === 'tracks') return T.tracks.filter(t => t.label === a.label && inside(p, t.ts, t.zone));
    if (name === 'scenes') return T.scenes.filter(x => inside({ start: p.start, end: p.end }, x.ts) && (!a.flight || x.flight === a.flight));
    throw Error('unknown tool ' + name) };
  return answer;
}
