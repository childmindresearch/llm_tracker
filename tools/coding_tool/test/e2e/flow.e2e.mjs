// The whole circuit through the UI: set up a project, two coders code their
// ranges in the downloaded page, the coordinator adjudicates and exports.
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { toCSV, parseCSV, rowsToObjects } from "../../src/core/csv.js";
import { SELECT_JS } from "../helpers/projecthtml.mjs";

export default async ({ launch, fileUrl, assert }) => {
  const dir = mkdtempSync(join(tmpdir(), "ct-flow-"));
  const texts = Array.from({ length: 10 }, (_, i) => `Doc ${i + 1}: alpha beta gamma delta`);
  writeFileSync(join(dir, "docs.csv"), toCSV([["id", "text"], ...texts.map((t, i) => ["doc" + (i + 1), t])]));
  const set = (sel, v) => `(() => { const e = document.querySelector(${JSON.stringify(sel)}); e.value = ${JSON.stringify(v)}; e.dispatchEvent(new Event("input", { bubbles: true })); })()`;
  const { page, close } = await launch();
  try {
    await page.addInit(SELECT_JS);
    await page.open(fileUrl);
    await page.eval(set("#pjName", "Flow"));
    await page.setFiles("#pjCsv", [join(dir, "docs.csv")]);
    await page.waitFor(`document.querySelector("#mapper[open]")`); await page.click("#mapperOk");
    await page.waitFor(`/10 documents/.test(document.querySelector("#pjDocsInfo").textContent)`);
    await page.eval(set("#pjCbText", "X: first\nY: second"));
    await page.eval(set('#pjCoders [data-slot="1"] .cname', "Ana")); await page.eval(set('#pjCoders [data-slot="1"] .cto', "6"));
    await page.eval(set('#pjCoders [data-slot="2"] .cname', "Bo")); await page.eval(set('#pjCoders [data-slot="2"] .cfrom', "5"));
    const proj = await page.download(() => page.click("#pjDownload"));
    const projUrl = pathToFileURL(proj.path).href, files = [];

    for (const [slot, second] of [[1, "gamma"], [2, "delta"]]) {
      await page.open(projUrl);
      if (!(await page.eval(`!!document.querySelector("#whoDlg[open]")`))) await page.click("#cdWho");  // same browser: switch coder
      await page.click(`#whoDlg button[data-slot="${slot}"]`); await page.click("#cdHelpClose");
      const n = await page.eval(`window.__ct.code.docs.length`);
      for (let k = 0; k < n; k++) {
        const t = await page.eval(`window.__ct.code.cur().text`);
        for (const [w, c] of [["alpha", "X"], [second, "Y"]]) {
          await page.eval(`__select("#cdText", ${t.indexOf(w)}, ${t.indexOf(w) + w.length})`);
          await page.eval(`(() => { const i = document.querySelector("#cdSearch"); i.value = ${JSON.stringify(c)}; i.dispatchEvent(new Event("input", { bubbles: true })); i.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true })); })()`);
        }
        await page.click("#cdDone");
      }
      assert.equal(await page.eval(`document.querySelector("#cdCount").textContent`), `${n} of ${n} done`);
      files.push((await page.download(() => page.click("#cdDownload"))).path);
    }

    await page.open(projUrl);
    await page.eval(`document.querySelector("#whoDlg")?.close()`);
    await page.click(`#tabs button[data-tab="adjudicate"]`);
    await page.setFiles("#adjFiles", files);
    await page.waitFor(`document.querySelectorAll("#adjFileList li").length === 2`);
    await page.click("#adjStart"); await page.eval(`document.querySelector("#adjHelpDlg")?.close()`);
    assert.match(await page.eval(`document.querySelector("#adjCount").textContent`), /^0 of 4 decided/);
    for (let k = 0; k < 10; k++) await page.click("#adjDone");
    assert.match(await page.eval(`document.querySelector("#adjCount").textContent`), /^4 of 4 decided · 10\/10 docs done/);
    const fin = rowsToObjects(parseCSV((await page.download(() => page.eval(`window.__ct.adj.exportFinal("long")`))).text));
    const by = s => fin.filter(r => r.source === s).length;
    assert.deepEqual([fin.length, by("all coders"), by("adjudicated"), by("single coder")], [22, 2, 4, 16]);
    assert.deepEqual(page.exceptions.map(e => e.exception?.description || e.text), []);
  } finally { close(); }
};
