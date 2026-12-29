import { test } from "node:test";
import assert from "node:assert/strict";
import { locateQuote, coderStateToCSV, parseCoderCSV, CODER_COLS } from "../src/core/marks.js";
import { buildProject } from "../src/core/project.js";
import { parseCSV, rowsToObjects, toCSV } from "../src/core/csv.js";

test("locateQuote widens a quote cut mid-word", () => {
  assert.deepEqual(locateQuote("I can do this now", "can do thi"), [2, 13]);
});
test("locateQuote is case-insensitive and matches across separators", () => {
  const t = "Hola\nmundo cruel";
  const [a, b] = locateQuote(t, "hola mundo");
  assert.equal(t.slice(a, b), "Hola\nmundo");
  assert.deepEqual(locateQuote(t, "MUNDO"), [5, 10]);
});
test("locateQuote returns null when the quote is not there", () => {
  assert.equal(locateQuote("abc def", "xyz"), null);
  assert.equal(locateQuote("abc def", ""), null);
});

const project = buildProject({
  name: "t", codebook: [{ name: "Loneliness", definition: "", examples: "" }],
  docs: [{ id: "a", text: "Hola 😀 mundo, me siento solo" }, { id: "b", text: "Otro texto" }, { id: "c", text: "Tercero" }],
  coders: [{ slot: 1, name: "Lia", from: 1, to: 2 }, { slot: 2, name: "Noa", from: 2, to: 3 }],
});
const state = { slot: 1, name: "Lia", cur: 0, docs: {
  a: { marks: [
    { id: "Joy|5", construct: "Joy", start: 5, end: 7, comment: "", at: "2026-12-23T10:01:00Z" },
    { id: "Loneliness|25", construct: "Loneliness", start: 25, end: 29, comment: 'says "solo",\nclearly', at: "2026-12-23T10:00:00Z" }],
    done: "2026-12-23T10:02:00Z", note: "ok" },
} };

test("coder CSV has the agreed columns and quotes that equal the text slice", () => {
  const rows = parseCSV(coderStateToCSV(project, state));
  assert.deepEqual(rows[0], CODER_COLS);
  const objs = rowsToObjects(rows), text = project.docs[0].text;
  assert.equal(objs.filter(o => o.kind === "doc").length, 2);
  for (const o of objs.filter(o => o.kind === "mark")) assert.equal(o.quote, text.slice(+o.start, +o.end));
  assert.ok(objs.some(o => o.quote === "😀"));
});
test("coder CSV round-trips the state", () => {
  const r = parseCoderCSV(project, coderStateToCSV(project, state));
  assert.equal(r.error, undefined);
  assert.equal(r.slot, 1); assert.equal(r.name, "Lia");
  assert.deepEqual(r.state, state);
  assert.deepEqual([...r.finished], ["a"]);
  assert.equal(r.codings.length, 2);
  assert.deepEqual(r.codings.find(c => c.construct === "Joy"), { docId: "a", slot: 1, construct: "Joy", start: 5, end: 7, quote: "😀", comment: "" });
  assert.deepEqual(r.unknownConstructs, ["Joy"]);
});
const tamper = (fn) => {
  const rows = parseCSV(coderStateToCSV(project, state));
  rows.slice(1).forEach(r => fn(Object.fromEntries(CODER_COLS.map((c, i) => [c, i])), r));
  return toCSV(rows);
};
test("a file from another project is rejected whole", () => {
  const r = parseCoderCSV(project, tamper((ix, r) => { r[ix.project_id] = "ffffffffffffffff"; }));
  assert.match(r.error, /another project/);
  assert.deepEqual(r.codings, []);
});
test("documents whose text changed are skipped, the rest is loaded", () => {
  const fixed = buildProject({ name: "t", codebook: project.codebook, coders: project.coders, projectId: project.projectId,
    docs: project.docs.map(d => d.id === "a" ? { ...d, text: d.text + " (typo fixed)" } : d) });
  const r = parseCoderCSV(fixed, coderStateToCSV(project, state));
  assert.equal(r.error, undefined);
  assert.deepEqual(r.skipped, [{ docId: "a", reason: "text changed" }]);
  assert.equal(r.codings.length, 0);
  assert.deepEqual([...r.finished], []);
});
test("unknown documents are skipped and finished only holds done documents", () => {
  const r = parseCoderCSV(project, tamper((ix, r) => { if (r[ix.doc_id] === "b") r[ix.doc_id] = "zzz"; }));
  assert.deepEqual(r.skipped, [{ docId: "zzz", reason: "not in project" }]);
  assert.deepEqual([...r.finished], ["a"]);
});
test("a CSV that is not a coder file is rejected", () => {
  assert.match(parseCoderCSV(project, "x,y\n1,2\n").error, /not a coding file/i);
});

test("new constructs and their descriptions travel in the coder file", () => {
  const st = { ...state, custom: ["Joy"], customDefs: { Joy: "feels happy, with \"quotes\", and a comma" } };
  const csv = coderStateToCSV(project, st);
  const r = parseCoderCSV(project, csv);
  assert.equal(r.error, undefined);
  assert.deepEqual(r.newConstructs, [{ name: "Joy", description: 'feels happy, with "quotes", and a comma' }]);
  assert.deepEqual(r.state.customDefs, { Joy: 'feels happy, with "quotes", and a comma' });
  assert.equal(r.codings.length, 2);
});
