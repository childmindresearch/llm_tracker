import { test } from "node:test";
import assert from "node:assert/strict";
import { consensus, exportLong, exportMatrix, exportConsensusLong, exportConsensusMatrix, exportJSON } from "../src/core/exports.js";
import { buildPassages } from "../src/core/passages.js";
import { buildProject } from "../src/core/project.js";
import { parseCSV, rowsToObjects } from "../src/core/csv.js";

const project = buildProject({ name: "t",
  docs: [{ id: "d1", text: "I feel alone and hopeless today" }, { id: "d2", text: "Only one coder read this" }],
  codebook: [{ name: "Lonely", definition: "", examples: "" }, { name: "Hopeless", definition: "", examples: "" }],
  coders: [{ slot: 1, name: "Lia", from: 1, to: 2 }, { slot: 2, name: "Noa", from: 1, to: 1 }] });
const T = project.docs[0].text;
const c = (slot, docId, construct, start, end) => ({ docId, slot, construct, start, end, quote: project.docs.find(d => d.id === docId).text.slice(start, end), comment: "" });
const codings = [c(1, "d1", "Lonely", 7, 12), c(2, "d1", "Lonely", 7, 12), c(1, "d1", "Hopeless", 17, 25), c(2, "d1", "Hopeless", 26, 31), c(1, "d2", "Lonely", 0, 4)];
const passagesByDoc = { d1: buildPassages(project.docs[0], codings, [1, 2]), d2: buildPassages(project.docs[1], codings, [1]) };
const st = posts => ({ posts, reviewSingle: false });

test("without decisions the consensus is the ceiling", () => {
  const r = consensus(project, passagesByDoc, st({}));
  assert.deepEqual(r.map(x => [x.docId, x.construct, x.start, x.source]), [
    ["d1", "Lonely", 7, "all coders"], ["d1", "Hopeless", 17, "pending: ceiling"], ["d1", "Hopeless", 26, "pending: ceiling"], ["d2", "Lonely", 0, "single coder"]]);
});
test("unticking an agreed passage removes it", () => {
  assert.ok(!consensus(project, passagesByDoc, st({ d1: { off: ["Lonely|7"] } })).some(x => x.construct === "Lonely" && x.docId === "d1"));
});
test("a done document turns kept disagreements into adjudicated", () => {
  const r = consensus(project, passagesByDoc, st({ d1: { off: ["Hopeless|26"], done: "x" } }));
  assert.deepEqual(r.filter(x => x.docId === "d1").map(x => [x.construct, x.start, x.source]), [["Lonely", 7, "all coders"], ["Hopeless", 17, "adjudicated"]]);
});
test("a reviewed passage is adjudicated even before the document is done", () => {
  const r = consensus(project, passagesByDoc, st({ d1: { rev: ["Hopeless|17"] } }));
  assert.equal(r.find(x => x.start === 17).source, "adjudicated");
});
test("single-coder passages stay unless reviewing them is on and they are unticked", () => {
  assert.ok(consensus(project, passagesByDoc, st({ d2: { off: ["Lonely|0"] } })).some(x => x.docId === "d2"));
  assert.ok(!consensus(project, passagesByDoc, { posts: { d2: { off: ["Lonely|0"] } }, reviewSingle: true }).some(x => x.docId === "d2"));
});
test("constructs added by the adjudicator", () => {
  const r = consensus(project, passagesByDoc, st({ d1: { add: ["Hopeless", "Grief"], ex: { Hopeless: [[0, 6]], Grief: [] } } }));
  assert.deepEqual(r.filter(x => /added|new/.test(x.source)).map(x => [x.construct, x.start, x.quote, x.source]),
    [["Hopeless", 0, "I feel", "added"], ["Grief", null, "", "new construct"]]);
});
test("the coding matrix has one row per finished (doc, coder), codebook order then unknown constructs", () => {
  const rows = parseCSV(exportMatrix(project, [...codings, c(2, "d1", "Joy", 0, 1)], { 1: new Set(["d1", "d2"]), 2: new Set(["d1"]) }, { names: { 1: "Lia", 2: "Noa" } }));
  assert.deepEqual(rows[0], ["doc_id", "coder", "Lonely", "Hopeless", "Joy"]);
  assert.deepEqual(rows.slice(1), [["d1", "Lia", "1", "1", "0"], ["d1", "Noa", "1", "1", "1"], ["d2", "Lia", "1", "0", "0"]]);
});
test("long exports carry positions and quotes", () => {
  const l = rowsToObjects(parseCSV(exportLong(project, codings, { names: { 1: "Lia", 2: "Noa" } })));
  assert.deepEqual(Object.keys(l[0]), ["doc_id", "coder", "construct", "start", "end", "quote", "comment"]);
  assert.equal(l.length, 5);
  for (const r of l) assert.equal(r.quote, project.docs.find(d => d.id === r.doc_id).text.slice(+r.start, +r.end));
  const cl = rowsToObjects(parseCSV(exportConsensusLong(project, consensus(project, passagesByDoc, st({})))));
  assert.deepEqual(Object.keys(cl[0]), ["doc_id", "construct", "start", "end", "quote", "source"]);
  const cm = parseCSV(exportConsensusMatrix(project, consensus(project, passagesByDoc, st({})), ["d1", "d2"]));
  assert.deepEqual(cm, [["doc_id", "Lonely", "Hopeless"], ["d1", "1", "1"], ["d2", "1", "0"]]);
  assert.deepEqual(JSON.parse(exportJSON({ s: new Set(["a"]) })), { s: ["a"] });
});
