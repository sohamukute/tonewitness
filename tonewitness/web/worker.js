// One of several workers. Each holds a share of the catalogue and answers two questions about a recording: which piece holds it and where, and is it still there.
"use strict";
const SR = 16384;
let core, song, rec, out, agree;
const pieces = new Map();                                   // number -> sound

async function begin(code) {
  const env = {sin: Math.sin, cos: Math.cos, log: Math.log, exp: Math.exp, lgamma: x => Math.log([1, 1, 1, 2, 6, 24, 120][x])};
  core = (await WebAssembly.instantiate(code, {env})).instance.exports;
  core.start();
  const at = (name, Kind, n) => new Kind(core.memory.buffer, core[name].value, n);
  song = at("song", Int16Array, 126 * SR); rec = at("rec", Float32Array, 10 * SR + 512); out = at("out", Float64Array, 16); agree = at("agree", Float32Array, 244);
}
const hear = x => { rec.set(x); core.hear(x.length); };
const take = id => { song.set(pieces.get(id)); return pieces.get(id).length; };
const answer = id => ({piece: id, nats: out[0], at: out[1], drift: out[2], agree: agree.slice()});

// The best place in this share: every place by the search, the best twelve by the judge's first look, its whole law where that is enough to give a name
// (limit) and at the best three.
function find(x, limit) {
  hear(x);
  let places = [];
  for (const id of pieces.keys()) {
    core.search(take(id));
    for (let j = 0; j < 3; j++) if (out[2 * j] >= 0) places.push({id, score: out[2 * j], at: out[2 * j + 1]});
  }
  places = places.sort((a, b) => b.score - a.score).slice(0, 12);
  for (const q of places) q.first = core.judge(take(q.id), q.at, 0);
  let best = null, others = 3;
  for (const q of places.sort((a, b) => b.first - a.first)) {
    if (q.first < limit && others-- <= 0) break;
    core.judge(take(q.id), q.at, 1);
    if (!best || out[0] > best.nats) best = answer(q.id);
  }
  return best;
}
function follow(x, id, at) { hear(x); core.judge(take(id), Math.round(at), 1); return answer(id); }

async function on(m) {
  if (m.do === "begin") return begin(m.code);
  if (m.do === "piece") { pieces.set(m.id, m.sound); return pieces.size; }
  if (m.do === "find") return find(m.x, m.limit);
  if (m.do === "follow") return follow(m.x, m.id, m.at);
}
if (typeof module !== "undefined") module.exports = {on};
else { let last = Promise.resolve(); self.onmessage = e => { last = last.then(async () => self.postMessage({ticket: e.data.ticket, answer: await on(e.data)})); }; }
