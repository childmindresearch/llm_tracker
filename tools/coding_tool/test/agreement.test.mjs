import { test } from "node:test";
import assert from "node:assert/strict";
import { cohenKappa, fleissKappa, agreementTable } from "../src/core/agreement.js";
import { buildProject } from "../src/core/project.js";

const near = (a, b, msg) => assert.ok(Math.abs(a - b) < 1e-9, `${msg ?? ""} ${a} vs ${b}`);
const rep = (n, v) => Array.from({ length: n }, () => v);

test("cohenKappa on a known table", () => {
  const r = cohenKappa([...rep(4, [1, 1]), [1, 0], [0, 1], ...rep(4, [0, 0])]);
  near(r.kappa, 0.6); near(r.po, 0.8); near(r.pabak, 0.6); assert.equal(r.n, 10);
});
test("cohenKappa is null when chance agreement is total", () => {
  const r = cohenKappa(rep(5, [0, 0]));
  assert.equal(r.kappa, null); assert.equal(r.po, 1);
});
test("fleissKappa on small known cases", () => {
  near(fleissKappa([3, 2, 1, 0], 3).kappa, 1 / 3);
  assert.equal(fleissKappa([3, 0, 3, 0], 3).kappa, 1);
});

const docs = Array.from({ length: 6 }, (_, i) => ({ id: "d" + (i + 1), text: "text " + (i + 1) }));
const cb = [{ name: "X", definition: "", examples: "" }, { name: "Y", definition: "", examples: "" }];
const cod = (slot, docId, construct) => ({ docId, slot, construct, start: 0, end: 4, quote: "text", comment: "" });

test("agreementTable uses only documents two or more coders finished", () => {
  const p = buildProject({ name: "t", docs, codebook: cb, coders: [{ slot: 1, name: "A", from: 1, to: 4 }, { slot: 2, name: "B", from: 3, to: 6 }] });
  const t = agreementTable(p,
    { 1: [cod(1, "d1", "X"), cod(1, "d3", "X"), cod(1, "d4", "Y")], 2: [cod(2, "d3", "X"), cod(2, "d6", "Y")] },
    { 1: new Set(["d1", "d2", "d3", "d4"]), 2: new Set(["d3", "d4", "d5", "d6"]) });
  assert.equal(t.sharedDocs, 2); assert.equal(t.method, "cohen");
  const x = t.rows.find(r => r.construct === "X"), y = t.rows.find(r => r.construct === "Y");
  assert.equal(x.n, 2); near(x.po, 1); near(x.prevalence, 0.5);
  near(y.po, 0.5); near(y.pabak, 0);
  assert.equal(t.overall.n, 4); near(t.overall.po, 0.75);
});
test("a shared document one coder has not finished is left out", () => {
  const p = buildProject({ name: "t", docs, codebook: cb, coders: [{ slot: 1, name: "A", from: 1, to: 4 }, { slot: 2, name: "B", from: 3, to: 6 }] });
  const t = agreementTable(p, { 1: [], 2: [] }, { 1: new Set(["d3", "d4"]), 2: new Set(["d3"]) });
  assert.equal(t.sharedDocs, 1);
});
test("three coders on the same documents use Fleiss; uneven overlap uses the pairwise mean", () => {
  const p = buildProject({ name: "t", docs, codebook: cb, coders: [1, 2, 3].map(s => ({ slot: s, name: "c" + s, from: 1, to: 6 })) });
  const all = new Set(docs.map(d => d.id));
  const even = agreementTable(p, { 1: [cod(1, "d1", "X")], 2: [cod(2, "d1", "X")], 3: [] }, { 1: all, 2: all, 3: all });
  assert.equal(even.method, "fleiss");
  const uneven = agreementTable(p, { 1: [], 2: [], 3: [] }, { 1: all, 2: all, 3: new Set(["d1"]) });
  assert.equal(uneven.method, "pairwise-cohen-mean");
  assert.equal(uneven.sharedDocs, 6);
});
