// What leaves the tool: the coders' codings and the adjudicated result, as a
// long CSV (one row per passage), a 0/1 matrix, or JSON.
import { toCSV } from "./csv.js";

const docOrder = project => new Map(project.docs.map(d => [d.id, d.n]));
const constructNames = (project, extra) => {
  const names = project.codebook.map(c => c.name);
  for (const c of extra) if (!names.includes(c)) names.push(c);
  return names;
};
const coderName = (names, slot) => (names && names[slot]) || `Coder ${slot}`;
const byPos = (a, b) => (a.start == null) - (b.start == null) || (a.start ?? 0) - (b.start ?? 0) || a.construct.localeCompare(b.construct);

// Adjudication state per document: { off, rev, add, ex, done, note } (ids of passages in off / rev).
export function consensus(project, passagesByDoc, adjState) {
  const n = docOrder(project), texts = new Map(project.docs.map(d => [d.id, d.text]));
  const known = new Set(project.codebook.map(c => c.name)), out = [];
  for (const [docId, passages] of Object.entries(passagesByDoc)) {
    const s = (adjState.posts || {})[docId] || {}, off = new Set(s.off || []), rev = new Set(s.rev || []);
    for (const p of passages) {
      const row = { docId, construct: p.construct, start: p.start, end: p.end, quote: p.quote };
      if (p.status === "agreed") { if (!off.has(p.id)) out.push({ ...row, source: "all coders" }); }
      else if (p.status === "single") { if (!(adjState.reviewSingle && off.has(p.id))) out.push({ ...row, source: "single coder" }); }
      else if (!off.has(p.id)) out.push({ ...row, source: s.done || rev.has(p.id) ? "adjudicated" : "pending: ceiling" });
    }
    for (const name of s.add || []) {
      const source = known.has(name) ? "added" : "new construct", spans = (s.ex || {})[name] || [];
      if (!spans.length) out.push({ docId, construct: name, start: null, end: null, quote: "", source });
      for (const [a, b] of spans) out.push({ docId, construct: name, start: a, end: b, quote: texts.get(docId).slice(a, b), source });
    }
  }
  return out.sort((a, b) => n.get(a.docId) - n.get(b.docId) || byPos(a, b));
}

export function exportLong(project, codings, { names } = {}) {
  const n = docOrder(project);
  const rows = [...codings].sort((a, b) => n.get(a.docId) - n.get(b.docId) || a.slot - b.slot || byPos(a, b))
    .map(c => [c.docId, coderName(names, c.slot), c.construct, c.start ?? "", c.end ?? "", c.quote, c.comment || ""]);
  return toCSV([["doc_id", "coder", "construct", "start", "end", "quote", "comment"], ...rows]);
}

export function exportMatrix(project, codings, finishedBySlot, { names } = {}) {
  const cols = constructNames(project, codings.map(c => c.construct));
  const has = new Set(codings.map(c => `${c.slot}\u0000${c.docId}\u0000${c.construct}`));
  const slots = Object.keys(finishedBySlot).map(Number).sort((a, b) => a - b), rows = [];
  for (const d of project.docs) for (const s of slots) if (finishedBySlot[s].has(d.id))
    rows.push([d.id, coderName(names, s), ...cols.map(c => has.has(`${s}\u0000${d.id}\u0000${c}`) ? 1 : 0)]);
  return toCSV([["doc_id", "coder", ...cols], ...rows]);
}

export const exportConsensusLong = (project, rows) =>
  toCSV([["doc_id", "construct", "start", "end", "quote", "source"], ...rows.map(r => [r.docId, r.construct, r.start ?? "", r.end ?? "", r.quote, r.source])]);

export function exportConsensusMatrix(project, rows, docIds) {
  const cols = constructNames(project, rows.map(r => r.construct)), has = new Set(rows.map(r => r.docId + "\u0000" + r.construct));
  return toCSV([["doc_id", ...cols], ...docIds.map(d => [d, ...cols.map(c => has.has(d + "\u0000" + c) ? 1 : 0)])]);
}

export const exportJSON = obj => JSON.stringify(obj, (k, v) => v instanceof Set ? [...v] : v instanceof Map ? Object.fromEntries(v) : v, 2);
