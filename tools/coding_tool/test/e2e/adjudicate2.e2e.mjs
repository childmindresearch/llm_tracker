// Adjudication edge cases: a sheet before any coder file, documents with no
// passages in the sheet round trip, blinding, and decisions made stale by a
// coder file added afterwards.
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { buildProject } from "../../src/core/project.js";
import { coderStateToCSV } from "../../src/core/marks.js";
import { parseCSV, rowsToObjects, toCSV } from "../../src/core/csv.js";
import { writeProjectHTML } from "../helpers/projecthtml.mjs";
import { sleep } from "./cdp.mjs";

export default async ({ launch, assert }) => {
  const T = "I feel alone and hopeless now";
  const project = buildProject({ name: "Adj2", docs: [{ id: "d1", text: T }, { id: "d2", text: "Nothing to see" }],
    codebook: [{ name: "Y", definition: "", examples: "" }],
    coders: [1, 2, 3].map(slot => ({ slot, name: ["Lia", "Noa", "Kim"][slot - 1], from: 1, to: 2 })) });
  const m = (w) => { const a = T.indexOf(w); return { id: "Y|" + a, construct: "Y", start: a, end: a + w.length, comment: "", at: "t" }; };
  const st = (slot, marks) => ({ slot, name: ["Lia", "Noa", "Kim"][slot - 1], cur: 0, docs: { d1: { marks, done: "x", note: "" }, d2: { marks: [], done: "x", note: "" } } });
  const dir = mkdtempSync(join(tmpdir(), "ct-adj2-")), f = n => join(dir, n);
  writeFileSync(f("c1.csv"), coderStateToCSV(project, st(1, [m("hopeless")])));
  writeFileSync(f("c2.csv"), coderStateToCSV(project, st(2, [])));
  writeFileSync(f("c3.csv"), coderStateToCSV(project, st(3, [m("and hopeless")])));
  writeFileSync(f("sheet0.csv"), toCSV([["doc_id", "construct", "quote", "entry", "marked_by", "final", "decided", "doc_done", "marked_text", "comment", "adjudicator", "decided_at"], ["d1", "Y", "x", "Y|17", "Coder A", "0", "yes", "yes", "", "", "J", "t"]]));
  const url = pathToFileURL(writeProjectHTML(project, f("p.html"))).href;
  const { page, close } = await launch();
  try {
    await page.open(url);
    await page.eval(`document.querySelector("#whoDlg")?.close()`);
    await page.click(`#tabs button[data-tab="adjudicate"]`);
    await page.setFiles("#adjSheetFile", [f("sheet0.csv")]);     // no coder files yet
    await sleep(300);
    assert.deepEqual(page.exceptions.map(e => e.exception?.description || e.text), [], "a sheet before the coder files does not crash");
    assert.match(await page.eval(`document.querySelector("#toast").textContent`), /coders' files first/);

    await page.setFiles("#adjFiles", [f("c1.csv"), f("c2.csv")]);
    await page.waitFor(`document.querySelectorAll("#adjFileList li").length === 2`);
    const list = await page.eval(`document.querySelector("#tab-adjudicate").textContent`);
    assert.ok(!/Lia|Noa/.test(list), "coders are blinded");
    await page.click("#adjShowNames");
    assert.match(await page.eval(`document.querySelector("#adjFileList").textContent`), /Lia/);

    await page.click("#adjStart"); await page.eval(`document.querySelector("#adjHelpDlg")?.close()`);
    await page.eval(`window.__ct.adj.goDoc("d1")`);
    await page.eval(`document.querySelector('#adjPanel .row[data-id="Y|17"] input').click()`);
    await page.click("#adjDone");                                   // d1 done, Y rejected → d2
    await page.click("#adjAddComment");
    await page.eval(`(() => { const t = document.querySelector("#adjNote"); t.value = "nothing here"; t.dispatchEvent(new Event("input", { bubbles: true })); })()`);
    await page.click("#adjDone");
    await page.eval(`window.__ct.adj.setName("Judge")`);
    const sheet = await page.download(() => page.click("#adjExport"));
    await page.eval(`window.__ct.adj.reset()`);
    await page.setFiles("#adjSheetFile", [sheet.path]);
    await page.waitFor(`/2\\/2 docs done/.test(document.querySelector("#adjCount").textContent)`);
    assert.equal(await page.eval(`window.__ct.adj.state.posts.d2.note`), "nothing here");

    await page.click("#adjBack");
    await page.setFiles("#adjFiles", [f("c3.csv")]);                 // a third coder shifts the passage
    await page.waitFor(`document.querySelectorAll("#adjFileList li").length === 3`);
    assert.equal(await page.eval(`window.__ct.adj.state.posts.d1.done`), "", "d1 is reopened");
    assert.match(await page.eval(`document.querySelector("#toast").textContent`), /reopened/);
    const fin = rowsToObjects(parseCSV((await page.download(() => page.eval(`window.__ct.adj.exportFinal("long")`))).text));
    assert.deepEqual(fin.filter(r => r.doc_id === "d1").map(r => r.source), ["pending: ceiling"]);
    assert.deepEqual(page.exceptions.map(e => e.exception?.description || e.text), []);
  } finally { close(); }
};
