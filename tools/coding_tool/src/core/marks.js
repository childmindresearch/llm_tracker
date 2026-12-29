// Where quotes sit in a text, and the coder's file: one CSV that carries a
// coder's marks and which documents they finished, tied to the project.
import { wordWiden } from "./text.js";
import { parseCSV, toCSV, rowsToObjects } from "./csv.js";
import { docsForSlot } from "./project.js";

const reEsc = s => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

// Exact (any case),
// else the quote's words with any separators between them; then whole words.
export function locateQuote(text, quote) {
  const q = String(quote ?? "").trim();
  if (!q) return null;
  let m = new RegExp(reEsc(q), "iu").exec(text);
  if (!m) {
    const words = q.match(/[\p{L}\p{N}_']+/gu);
    if (!words) return null;
    m = new RegExp(words.slice(0, 80).map(reEsc).join("[^\\p{L}\\p{N}_']+"), "iu").exec(text);
    if (!m) return null;
  }
  return wordWiden(text, m.index, m.index + m[0].length);
}

export const CODER_COLS = ["project_id", "doc_id", "doc_hash", "coder_slot", "coder", "kind", "construct", "start", "end",
  "quote", "comment", "doc_done", "doc_note", "marked_at"];

export function coderStateToCSV(project, state) {
  const rows = [CODER_COLS];
  for (const d of docsForSlot(project, state.slot)) {
    const s = state.docs[d.id] || { marks: [], done: "", note: "" };
    const base = [project.projectId, d.id, d.hash, state.slot, state.name];
    rows.push([...base, "doc", "", "", "", "", "", s.done || "", s.note || "", ""]);
    for (const m of [...s.marks].sort((a, b) => a.start - b.start || a.construct.localeCompare(b.construct)))
      rows.push([...base, "mark", m.construct, m.start, m.end, d.text.slice(m.start, m.end), m.comment || "", "", "", m.at || ""]);
  }
  // constructs the coder added (not in the codebook), with their description
  for (const name of state.custom || [])
    rows.push([project.projectId, "", "", state.slot, state.name, "construct", name, "", "", "", (state.customDefs || {})[name] || "", "", "", ""]);
  return toCSV(rows);
}

export function parseCoderCSV(project, csvText) {
  const empty = { codings: [], finished: new Set(), skipped: [], unknownConstructs: [] };
  const rows = parseCSV(csvText);
  if (!rows.length || !CODER_COLS.every(c => rows[0].includes(c)))
    return { ...empty, error: "This is not a coding file made by this tool" };
  const objs = rowsToObjects(rows);
  if (!objs.length) return { ...empty, error: "This coding file is empty" };
  if (objs.some(o => o.project_id !== project.projectId)) return { ...empty, error: "This file belongs to another project" };
  const byId = new Map(project.docs.map(d => [d.id, d])), known = new Set(project.codebook.map(c => c.name));
  const slot = +objs[0].coder_slot, name = objs[0].coder;
  const state = { slot, name, cur: 0, docs: {} }, codings = [], finished = new Set(), skipped = [], unknown = new Set(), bad = new Set(), newConstructs = [];
  for (const o of objs) {
    if (o.kind === "construct") {
      newConstructs.push({ name: o.construct, description: o.comment });
      (state.custom ||= []).push(o.construct); (state.customDefs ||= {})[o.construct] = o.comment;
      continue;
    }
    const d = byId.get(o.doc_id);
    if (!d || d.hash !== o.doc_hash) {
      if (!bad.has(o.doc_id)) { bad.add(o.doc_id); skipped.push({ docId: o.doc_id, reason: d ? "text changed" : "not in project" }); }
      continue;
    }
    const s = () => state.docs[d.id] || (state.docs[d.id] = { marks: [], done: "", note: "" });
    if (o.kind === "doc") {
      if (o.doc_done || o.doc_note) Object.assign(s(), { done: o.doc_done, note: o.doc_note });
      if (o.doc_done) finished.add(d.id);
    } else if (o.kind === "mark") {
      const start = +o.start, end = +o.end;
      s().marks.push({ id: `${o.construct}|${start}`, construct: o.construct, start, end, comment: o.comment, at: o.marked_at });
      codings.push({ docId: d.id, slot, construct: o.construct, start, end, quote: d.text.slice(start, end), comment: o.comment });
      if (!known.has(o.construct)) unknown.add(o.construct);
    }
  }
  return { slot, name, state, codings, finished, skipped, unknownConstructs: [...unknown], newConstructs };
}
