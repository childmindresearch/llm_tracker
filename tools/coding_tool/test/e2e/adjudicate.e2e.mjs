import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { buildProject } from "../../src/core/project.js";
import { coderStateToCSV, CODER_COLS } from "../../src/core/marks.js";
import { parseCSV, rowsToObjects, toCSV } from "../../src/core/csv.js";
import { writeProjectHTML } from "../helpers/projecthtml.mjs";

export default async ({ launch, assert }) => {
  const docs = Array.from({ length: 6 }, (_, i) => ({ id: "d" + (i + 1), text: `Document ${i + 1}: I feel alone and hopeless` }));
  const project = buildProject({ name: "Adj test", docs, codebook: ["X", "Y", "Z"].map(name => ({ name, definition: "def " + name, examples: "" })),
    coders: [{ slot: 1, name: "Lia", from: 1, to: 4 }, { slot: 2, name: "Noa", from: 3, to: 6 }] });
  const span = (doc, word) => { const t = project.docs.find(d => d.id === doc).text, a = t.indexOf(word); return [a, a + word.length]; };
  const m = (construct, [start, end]) => ({ id: `${construct}|${start}`, construct, start, end, comment: "", at: "t" });
  const done = marks => ({ marks, done: "2026-12-23T00:00:00Z", note: "" });
  const s1 = { slot: 1, name: "Lia", cur: 0, docs: { d1: done([m("Z", span("d1", "alone"))]), d2: done([]), d3: done([m("X", span("d3", "alone"))]), d4: done([m("Y", span("d4", "hopeless"))]) } };
  const s2 = { slot: 2, name: "Noa", cur: 0, docs: { d3: done([m("X", span("d3", "alone"))]), d4: done([]), d5: done([m("Z", span("d5", "hopeless"))]), d6: done([]) } };
  const dir = mkdtempSync(join(tmpdir(), "ct-adj-"));
  const f1 = join(dir, "coding_Lia.csv"), f2 = join(dir, "coding_Noa.csv"), bad = join(dir, "other.csv"), changed = join(dir, "changed.csv");
  writeFileSync(f1, coderStateToCSV(project, s1)); writeFileSync(f2, coderStateToCSV(project, s2));
  const rows = parseCSV(coderStateToCSV(project, s2)), ix = Object.fromEntries(CODER_COLS.map((c, i) => [c, i]));
  writeFileSync(bad, toCSV(rows.map((r, i) => i ? Object.assign([...r], { [ix.project_id]: "ffffffffffffffff" }) : r)));
  writeFileSync(changed, toCSV(rows.map((r, i) => i && r[ix.doc_id] === "d6" ? Object.assign([...r], { [ix.doc_hash]: "0000000000000000" }) : r)));
  const url = pathToFileURL(writeProjectHTML(project, join(dir, "p.html"))).href;

  const { page, close } = await launch();
  try {
    await page.open(url);
    if (await page.eval(`!!document.querySelector("#whoDlg[open]")`)) await page.eval(`document.querySelector("#whoDlg").close()`);
    await page.click(`#tabs button[data-tab="adjudicate"]`);
    await page.setFiles("#adjFiles", [f1, bad]);
    await page.waitFor(`document.querySelectorAll("#adjFileList li").length === 2`);
    assert.match(await page.eval(`document.querySelector("#adjFileList").textContent`), /another project/);
    await page.setFiles("#adjFiles", [changed]);
    await page.waitFor(`/1 skipped: text changed/.test(document.querySelector("#adjFileList").textContent)`);
    await page.click("#adjShowNames");
    await page.setFiles("#adjFiles", [f2]);   // same coder slot: replaces the changed file
    await page.waitFor(`/Noa/.test(document.querySelector("#adjFileList").textContent) && !/skipped/.test(document.querySelector("#adjFileList").textContent)`);
    assert.match(await page.eval(`document.querySelector("#adjAgreement").textContent`), /2 documents coded by 2 or more coders/);
    assert.match(await page.eval(`document.querySelector("#adjAgreement").textContent`), /Cohen/);

    await page.click("#adjStart");
    await page.waitFor(`document.querySelector("#adjCount")`);
    assert.match(await page.eval(`document.querySelector("#adjCount").textContent`), /^0 of 1 decided/);
    await page.eval(`window.__ct.adj.goDoc("d4")`);
    await page.eval(`(() => { const cb = document.querySelector('#adjPanel .row[data-id="Y|' + ${span("d4", "hopeless")[0]} + '"] input'); cb.click(); })()`);
    await page.click("#adjDone");
    assert.match(await page.eval(`document.querySelector("#adjCount").textContent`), /^1 of 1 decided/);

    const fin = await page.download(() => page.eval(`window.__ct.adj.exportFinal("long")`));
    const final = rowsToObjects(parseCSV(fin.text));
    assert.ok(!final.some(r => r.construct === "Y"), "the rejected disagreement is gone");
    assert.deepEqual(final.filter(r => r.doc_id === "d3").map(r => [r.construct, r.source]), [["X", "all coders"]]);
    assert.deepEqual(final.filter(r => ["d1", "d5"].includes(r.doc_id)).map(r => r.source), ["single coder", "single coder"]);

    await page.eval(`window.__ct.adj.setName("Judge")`);
    const sheet = await page.download(() => page.click("#adjExport"));
    const srows = rowsToObjects(parseCSV(sheet.text));
    assert.deepEqual(Object.keys(srows[0]), ["doc_id", "construct", "quote", "entry", "marked_by", "final", "decided", "doc_done", "marked_text", "comment", "adjudicator", "decided_at"]);
    assert.equal(srows.find(r => r.construct === "Y").final, "0");
    assert.equal(srows.find(r => r.construct === "X").marked_by, "All coders");

    await page.eval(`window.__ct.adj.reset()`);
    assert.match(await page.eval(`document.querySelector("#adjCount").textContent`), /^0 of 1 decided/);
    await page.setFiles("#adjSheetFile", [sheet.path]);
    await page.waitFor(`/^1 of 1 decided/.test(document.querySelector("#adjCount").textContent)`);
    assert.deepEqual(page.exceptions.map(e => e.exception?.description || e.text), []);
  } finally { close(); }
};
