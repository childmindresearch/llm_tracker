import { test } from "node:test";
import assert from "node:assert/strict";
import { buildPassages } from "../src/core/passages.js";

const doc = { id: "d", text: "I feel alone and there is no future for me at all" };
const c = (slot, construct, start, end, quote) => ({ docId: "d", slot, construct, start, end, quote: quote ?? doc.text.slice(start, end), comment: "" });

test("overlapping spans of the same construct merge into one agreed passage", () => {
  const ps = buildPassages(doc, [c(1, "Lonely", 2, 12), c(2, "Lonely", 7, 12)], [1, 2]);
  assert.equal(ps.length, 1);
  assert.deepEqual({ ...ps[0], excerpts: undefined }, { id: "Lonely|2", construct: "Lonely", start: 2, end: 12, quote: "feel alone", by: [1, 2], status: "agreed", excerpts: undefined });
  assert.deepEqual(ps[0].excerpts, { 1: ["feel alone"], 2: ["alone"] });
});
test("separate spans are separate disagreements in text order", () => {
  const ps = buildPassages(doc, [c(2, "Hopeless", 27, 36), c(1, "Hopeless", 0, 12)], [1, 2]);
  assert.deepEqual(ps.map(p => [p.id, p.status, p.by]), [["Hopeless|0", "disagreement", [1]], ["Hopeless|27", "disagreement", [2]]]);
});
test("with three eligible coders, two of three is a disagreement", () => {
  const ps = buildPassages(doc, [c(1, "Lonely", 7, 12), c(3, "Lonely", 7, 12)], [1, 2, 3]);
  assert.equal(ps[0].status, "disagreement");
  assert.deepEqual(ps[0].by, [1, 3]);
});
test("one eligible coder makes every passage single", () => {
  const ps = buildPassages(doc, [c(1, "Lonely", 7, 12), c(1, "Hopeless", 27, 36)], [1]);
  assert.deepEqual(ps.map(p => p.status), ["single", "single"]);
});
test("unlocated codings sort last with a u-id", () => {
  const ps = buildPassages(doc, [c(1, "Lonely", null, null, "not in the text"), c(2, "Lonely", 7, 12)], [1, 2]);
  assert.deepEqual(ps.map(p => p.id), ["Lonely|7", "Lonely|u0"]);
  assert.equal(ps[1].status, "disagreement");
  assert.equal(ps[1].quote, "not in the text");
});
test("touching spans do not merge", () => {
  assert.equal(buildPassages(doc, [c(1, "X", 0, 6), c(2, "X", 6, 12)], [1, 2]).length, 2);
});
test("codings of coders who did not finish the document are ignored", () => {
  const ps = buildPassages(doc, [c(1, "X", 0, 6), c(2, "X", 20, 25)], [1]);
  assert.deepEqual(ps.map(p => p.id), ["X|0"]);
});
test("exact duplicates from one coder count once; constructs sort by position", () => {
  const ps = buildPassages(doc, [c(1, "B", 7, 12), c(1, "B", 7, 12), c(2, "A", 27, 36), c(2, "B", 7, 12)], [1, 2]);
  assert.deepEqual(ps.map(p => [p.id, p.status]), [["B|7", "agreed"], ["A|27", "disagreement"]]);
  assert.deepEqual(ps[0].excerpts, { 1: ["alone"], 2: ["alone"] });
});
