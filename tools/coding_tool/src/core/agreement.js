// Inter-coder agreement at the document × construct level: a coder scores 1
// for a construct in a document if they marked it at least once there.

export function cohenKappa(pairs) {
  const n = pairs.length;
  if (!n) return { kappa: null, po: null, pe: null, pabak: null, n: 0 };
  let a = 0, b = 0, c = 0;
  for (const [x, y] of pairs) { if (x && y) a++; else if (x) b++; else if (y) c++; }
  const po = (n - b - c) / n, p1 = (a + b) / n, p2 = (a + c) / n;
  const pe = p1 * p2 + (1 - p1) * (1 - p2);
  return { kappa: pe === 1 ? null : (po - pe) / (1 - pe), po, pe, pabak: 2 * po - 1, n };
}

export function fleissKappa(counts, k) {
  const n = counts.length;
  if (!n || k < 2) return { kappa: null, pbar: null, pe: null, n };
  const pbar = counts.reduce((s, x) => s + (x * (x - 1) + (k - x) * (k - x - 1)) / (k * (k - 1)), 0) / n;
  const p1 = counts.reduce((s, x) => s + x, 0) / (n * k), pe = p1 * p1 + (1 - p1) * (1 - p1);
  return { kappa: pe === 1 ? null : (pbar - pe) / (1 - pe), pbar, pe, n };
}

const mean = xs => { const v = xs.filter(x => x != null); return v.length ? v.reduce((s, x) => s + x, 0) / v.length : null; };

export function agreementTable(project, codingsBySlot, finishedBySlot) {
  const slots = Object.keys(finishedBySlot).map(Number).sort((a, b) => a - b);
  const raters = new Map(project.docs.map(d => [d.id, slots.filter(s => finishedBySlot[s].has(d.id))]));
  const shared = project.docs.filter(d => raters.get(d.id).length >= 2);
  const marked = new Set();
  for (const s of slots) for (const c of codingsBySlot[s] || []) marked.add(`${s}\u0000${c.docId}\u0000${c.construct}`);
  const v = (s, docId, construct) => marked.has(`${s}\u0000${docId}\u0000${construct}`) ? 1 : 0;
  const involved = slots.filter(s => shared.some(d => raters.get(d.id).includes(s)));
  const sizes = new Set(shared.map(d => raters.get(d.id).length));
  const method = involved.length <= 2 ? "cohen" : sizes.size === 1 ? "fleiss" : "pairwise-cohen-mean";
  const names = [...project.codebook.map(c => c.name)];
  for (const s of slots) for (const c of codingsBySlot[s] || []) if (!names.includes(c.construct)) names.push(c.construct);

  const score = constructs => {
    const units = shared.flatMap(d => constructs.map(c => ({ d, c, r: raters.get(d.id) })));
    const vals = units.flatMap(u => u.r.map(s => v(s, u.d.id, u.c)));
    const prevalence = vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : null;
    if (method === "fleiss") {
      const k = [...sizes][0], f = fleissKappa(units.map(u => u.r.reduce((n, s) => n + v(s, u.d.id, u.c), 0)), k);
      return { kappa: f.kappa, po: f.pbar, pabak: f.pbar == null ? null : 2 * f.pbar - 1, prevalence, n: units.length };
    }
    const pairs = [];
    for (let i = 0; i < involved.length; i++) for (let j = i + 1; j < involved.length; j++) {
      const [a, b] = [involved[i], involved[j]];
      const ck = cohenKappa(units.filter(u => u.r.includes(a) && u.r.includes(b)).map(u => [v(a, u.d.id, u.c), v(b, u.d.id, u.c)]));
      if (ck.n) pairs.push(ck);
    }
    if (method === "cohen") { const ck = pairs[0] || cohenKappa([]); return { kappa: ck.kappa, po: ck.po, pabak: ck.pabak, prevalence, n: units.length }; }
    return { kappa: mean(pairs.map(p => p.kappa)), po: mean(pairs.map(p => p.po)), pabak: mean(pairs.map(p => p.pabak)), prevalence, n: units.length };
  };
  return { method, sharedDocs: shared.length, rows: names.map(c => ({ construct: c, method, ...score([c]) })), overall: { construct: "All constructs", method, ...score(names) } };
}
