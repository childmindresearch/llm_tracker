import { test } from "node:test";
import assert from "node:assert/strict";
import { externalToCodings } from "../src/ui/import_external.js";
import { buildProject } from "../src/core/project.js";

const project = buildProject({ name: "t", docs: [{ id: "p1", text: "I can do this now" }, { id: "p2", text: "Nobody cares about me" }, { id: "p3", text: "Fine" }],
  codebook: [{ name: "Hope", definition: "", examples: "" }, { name: "Lonely", definition: "", examples: "" }],
  coders: [{ slot: 1, name: "Lia", from: 1, to: 3 }, { slot: 2, name: "Noa", from: 2, to: 3 }] });

test("wide mode: one column per construct; quotes, 1 and 0", () => {
  const rows = [{ doc: "p1", Hope: "can do thi", Lonely: "0" }, { doc: "p2", Hope: "", Lonely: "Nobody cares | not in the text" }, { doc: "p3", Hope: "1", Lonely: "" }, { doc: "zz", Hope: "x", Lonely: "" }];
  const r = externalToCodings(project, rows, { mode: "wide", doc: "doc", constructs: ["Hope", "Lonely"] }, 1);
  assert.deepEqual(r.codings.map(c => [c.docId, c.construct, c.start, c.end, c.quote]), [
    ["p1", "Hope", 2, 13, "can do this"], ["p2", "Lonely", 0, 12, "Nobody cares"], ["p2", "Lonely", null, null, "not in the text"], ["p3", "Hope", null, null, ""]]);
  assert.equal(r.unlocated, 1);
  assert.deepEqual(r.unknownDocs, ["zz"]);
  assert.deepEqual([...r.finished], ["p1", "p2", "p3"]);
  assert.ok(r.codings.every(c => c.slot === 1));
});
test("long mode with a coder column keeps only that coder's rows; finished = the slot's range", () => {
  const rows = [{ id: "p2", who: "Noa", code: "Lonely", q: "cares about" }, { id: "p2", who: "Lia", code: "Hope", q: "Nobody" }, { id: "p3", who: "Noa", code: "Grief", q: "" }];
  const r = externalToCodings(project, rows, { mode: "long", doc: "id", construct: "code", quote: "q", coder: "who", coderValue: "Noa" }, 2);
  assert.deepEqual(r.codings.map(c => [c.docId, c.construct, c.quote]), [["p2", "Lonely", "cares about"], ["p3", "Grief", ""]]);
  assert.deepEqual([...r.finished], ["p2", "p3"]);
  assert.deepEqual(r.unknownConstructs, ["Grief"]);
});
