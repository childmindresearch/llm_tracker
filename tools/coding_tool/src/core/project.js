// The project: documents, codebook and who codes which documents.
import { normalizeText, cyrb53 } from "./text.js";

// Row numbers in messages count the CSV header as row 1.
export function docsFromRows(objs, { idCol, textCol, ctxCols = [], titleCol = null }) {
  const docs = [], errors = [], firstRow = new Map();
  objs.forEach((o, i) => {
    const row = i + 2, id = String(o[idCol] ?? "").trim();
    const title = titleCol ? String(o[titleCol] ?? "").trim() : "";
    const body = String(o[textCol] ?? "");
    const text = title ? title + "\n\n" + body : body;
    if (!id) { errors.push(`Row ${row}: empty id`); return; }
    if (!text.trim()) { errors.push(`Row ${row} (${id}): empty text`); return; }
    if (firstRow.has(id)) { errors.push(`Duplicate id "${id}" in rows ${firstRow.get(id)} and ${row}`); return; }
    firstRow.set(id, row);
    docs.push({ id, text, ctx: Object.fromEntries(ctxCols.map(c => [c, String(o[c] ?? "")])) });
  });
  return { docs, errors };
}

export function docsFromFiles(files) {
  const sorted = [...files].sort((a, b) => a.path.localeCompare(b.path, undefined, { numeric: true }));
  const docs = [], errors = [], seen = new Map();
  for (const f of sorted) {
    const id = f.path.split("/").pop().replace(/\.[^.]+$/, "");
    if (seen.has(id)) { errors.push(`Duplicate id "${id}": ${seen.get(id)} and ${f.path}`); continue; }
    if (!String(f.text).trim()) { errors.push(`${f.path}: empty text`); continue; }
    seen.set(id, f.path);
    docs.push({ id, text: f.text, ctx: {} });
  }
  return { docs, errors };
}

export function parseCodebookText(s) {
  return String(s).split(/\r?\n/).map(l => l.trim()).filter(Boolean).map(l => {
    const i = l.search(/[:\t]/);
    return i < 0 ? { name: l, definition: "", examples: "" } : { name: l.slice(0, i).trim(), definition: l.slice(i + 1).trim(), examples: "" };
  });
}

export function codebookFromRows(objs) {
  if (objs.length && !("name" in objs[0])) throw new Error('The codebook CSV needs a "name" column (and optionally "definition" and "examples")');
  return objs.filter(o => String(o.name ?? "").trim()).map(o => ({
    name: String(o.name).trim(), definition: String(o.definition ?? "").trim(), examples: String(o.examples ?? "").trim() }));
}

// A project's id is created once and kept, so fixing a text mid-study only
// invalidates that document (checked by its hash), not every coder's work.
export const newProjectId = () => Array.from(globalThis.crypto.getRandomValues(new Uint8Array(8)), b => b.toString(16).padStart(2, "0")).join("");

export function buildProject({ name, docs, codebook, coders, createdAt = new Date().toISOString(), projectId = newProjectId() }) {
  const ds = docs.map((d, i) => { const text = normalizeText(d.text); return { id: String(d.id), n: i + 1, text, hash: cyrb53(text), ctx: d.ctx || {} }; });
  return { schema: 1, name, createdAt, projectId, codebookVersion: cyrb53(JSON.stringify(codebook)), docs: ds, codebook, coders };
}

export function validateCoders(coders, nDocs) {
  const errs = [];
  for (const c of coders) {
    const who = `Coder ${c.slot}`;
    if (!String(c.name ?? "").trim()) errs.push(`${who}: missing name`);
    if (!(c.from >= 1)) errs.push(`${who}: "from" must be at least 1`);
    if (!(c.to <= nDocs)) errs.push(`${who}: "to" must be at most ${nDocs}`);
    if (c.from > c.to) errs.push(`${who}: "from" is after "to"`);
  }
  return errs;
}

export const slotsForDoc = (project, docId) => {
  const d = project.docs.find(x => x.id === docId);
  return d ? project.coders.filter(c => d.n >= c.from && d.n <= c.to).map(c => c.slot) : [];
};

export const docsForSlot = (project, slot) => {
  const c = project.coders.find(x => x.slot === slot);
  return c ? project.docs.filter(d => d.n >= c.from && d.n <= c.to) : [];
};

export function assignmentSummary(project) {
  const perCoder = project.coders.map(c => ({ slot: c.slot, count: docsForSlot(project, c.slot).length }));
  const groups = new Map(); let unassigned = 0;
  for (const d of project.docs) {
    const s = slotsForDoc(project, d.id);
    if (!s.length) unassigned++;
    else if (s.length > 1) groups.set(s.join("+"), (groups.get(s.join("+")) || 0) + 1);
  }
  const shared = [...groups].map(([k, count]) => ({ slots: k.split("+").map(Number), count }));
  return { perCoder, shared, unassigned };
}
