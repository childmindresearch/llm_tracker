import { test } from "node:test";
import assert from "node:assert/strict";
import { docsFromRows, docsFromFiles, parseCodebookText, codebookFromRows, buildProject, validateCoders,
  assignmentSummary, docsForSlot, slotsForDoc } from "../src/core/project.js";

const docs10 = Array.from({ length: 10 }, (_, i) => ({ id: "d" + (i + 1), text: "text " + (i + 1) }));
const cb = [{ name: "Hopelessness", definition: "no future", examples: "" }];
const proj = coders => buildProject({ name: "t", docs: docs10, codebook: cb, coders });

test("assignmentSummary counts per coder, shared and unassigned", () => {
  const p = proj([{ slot: 1, name: "A", from: 1, to: 6 }, { slot: 2, name: "B", from: 5, to: 10 }]);
  const s = assignmentSummary(p);
  assert.deepEqual(s.perCoder, [{ slot: 1, count: 6 }, { slot: 2, count: 6 }]);
  assert.deepEqual(s.shared, [{ slots: [1, 2], count: 2 }]);
  assert.equal(s.unassigned, 0);
  assert.equal(assignmentSummary(proj([{ slot: 1, name: "A", from: 1, to: 4 }, { slot: 2, name: "B", from: 6, to: 10 }])).unassigned, 1);
});
test("docsForSlot and slotsForDoc follow the ranges", () => {
  const p = proj([{ slot: 1, name: "A", from: 1, to: 6 }, { slot: 2, name: "B", from: 5, to: 10 }]);
  assert.deepEqual(docsForSlot(p, 2).map(d => d.id), ["d5", "d6", "d7", "d8", "d9", "d10"]);
  assert.deepEqual(slotsForDoc(p, "d5"), [1, 2]);
  assert.deepEqual(slotsForDoc(p, "d1"), [1]);
});
test("validateCoders flags bad ranges and missing names", () => {
  const errs = validateCoders([{ slot: 1, name: "", from: 3, to: 2 }, { slot: 2, name: "B", from: 0, to: 11 }], 10);
  assert.equal(errs.length, 4);
  assert.deepEqual(validateCoders([{ slot: 1, name: "A", from: 1, to: 10 }], 10), []);
});
test("projectId is created once and kept when texts or codebook change", () => {
  const c = [{ slot: 1, name: "A", from: 1, to: 10 }];
  const a = buildProject({ name: "t", docs: docs10, codebook: cb, coders: c });
  const b = buildProject({ name: "t", docs: docs10, codebook: cb, coders: c });
  assert.notEqual(a.projectId, b.projectId, "two projects get two ids");
  assert.match(a.projectId, /^[0-9a-f]{16}$/);
  const edited = buildProject({ name: "t", docs: docs10.map((x, i) => i ? x : { ...x, text: "other" }), codebook: [{ ...cb[0], definition: "changed" }], coders: c, projectId: a.projectId });
  assert.equal(edited.projectId, a.projectId);
  assert.notEqual(edited.codebookVersion, a.codebookVersion);
  assert.notEqual(edited.docs[0].hash, a.docs[0].hash);
  assert.equal(a.docs[0].n, 1);
  assert.equal(a.docs[0].hash.length, 16);
});
test("buildProject normalizes texts", () => {
  const p = buildProject({ name: "t", docs: [{ id: "x", text: "\uFEFFa\r\nb" }], codebook: cb, coders: [] });
  assert.equal(p.docs[0].text, "a\nb");
});
test("parseCodebookText splits at the first colon or tab", () => {
  assert.deepEqual(parseCodebookText("Hopelessness: no future: ever\n\nBurden\tfeels like a burden\nLoneliness"), [
    { name: "Hopelessness", definition: "no future: ever", examples: "" },
    { name: "Burden", definition: "feels like a burden", examples: "" },
    { name: "Loneliness", definition: "", examples: "" }]);
});
test("codebookFromRows needs a name column", () => {
  assert.deepEqual(codebookFromRows([{ name: "A", definition: "d" }, { name: "" }]), [{ name: "A", definition: "d", examples: "" }]);
  assert.throws(() => codebookFromRows([{ construct: "A" }]), /name/);
});
test("docsFromRows maps columns, context and title, and reports duplicates", () => {
  const rows = [{ id: "p1", title: "T", body: "B", sub: "SW" }, { id: "p2", title: "", body: "C", sub: "x" }, { id: "p1", title: "", body: "D", sub: "" }];
  const { docs, errors } = docsFromRows(rows, { idCol: "id", textCol: "body", ctxCols: ["sub"], titleCol: "title" });
  assert.equal(docs[0].text, "T\n\nB");
  assert.equal(docs[1].text, "C");
  assert.deepEqual(docs[0].ctx, { sub: "SW" });
  assert.equal(errors.length, 1);
  assert.match(errors[0], /p1.*rows? 2.*4|rows 2 and 4/);
});
test("docsFromRows reports empty ids and texts", () => {
  const { errors } = docsFromRows([{ id: "", body: "x" }, { id: "a", body: "  " }], { idCol: "id", textCol: "body" });
  assert.equal(errors.length, 2);
});
test("docsFromFiles uses file names and natural order", () => {
  const { docs, errors } = docsFromFiles([{ path: "f/post10.txt", text: "c" }, { path: "f/post2.docx", text: "b" }, { path: "f/post1.txt", text: "a" }]);
  assert.deepEqual(docs.map(d => d.id), ["post1", "post2", "post10"]);
  assert.deepEqual(errors, []);
});
