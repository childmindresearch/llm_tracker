// Auto-save never destroys newer work: a reload after storage failed must not
// overwrite the file, and switching coder must not write into the other's file.
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { buildProject } from "../../src/core/project.js";
import { writeProjectHTML } from "../helpers/projecthtml.mjs";
import { sleep } from "./cdp.mjs";

export default async ({ launch, assert }) => {
  const project = buildProject({ name: "Autosave", docs: [{ id: "a", text: "First text" }, { id: "b", text: "Second text" }],
    codebook: [{ name: "X", definition: "", examples: "" }], coders: [{ slot: 1, name: "Ana", from: 1, to: 2 }, { slot: 2, name: "Bo", from: 2, to: 2 }] });
  const url = pathToFileURL(writeProjectHTML(project, join(mkdtempSync(join(tmpdir(), "ct-as-")), "p.html"))).href;
  const file = `"coding_Ana_" + new Date().toISOString().slice(0, 10) + ".csv"`;
  const fileHas = re => `window.__readOPFS(${file}).then(t => ${re}.test(t)).catch(() => false)`;
  const { page, close } = await launch();
  try {
    await page.stubPicker();
    await page.open(url);
    await page.click(`#whoDlg button[data-slot="1"]`);            // picking your name also starts auto-save
    await page.waitFor(fileHas(`/,doc,/`));
    await page.click("#cdHelpClose");
    await page.click("#cdDone");                                   // a done (saved in the browser too)
    await page.waitFor(fileHas(`/,a,[0-9a-f]+,1,Ana,doc(,[^,\\r\\n]*){5},20/`));
    await page.eval(`Storage.prototype.setItem = function () { throw new DOMException("full", "QuotaExceededError"); }`);
    await page.click("#cdDone");                                   // b done: only the file has it
    await page.waitFor(fileHas(`/,b,[0-9a-f]+,1,Ana,doc(,[^,\\r\\n]*){5},20/`));
    await page.reload();
    await page.waitFor(`document.querySelector("#whoDlg[open]")`);
    await page.click(`#whoDlg button[data-slot="1"]`);
    await sleep(1500);
    assert.ok(await page.eval(fileHas(`/,b,[0-9a-f]+,1,Ana,doc(,[^,\\r\\n]*){5},20/`)), "the reload did not overwrite the newer file");
    assert.equal(await page.eval(`document.querySelector("#cdAutosave").textContent`), "Load it and resume");
    await page.click("#cdAutosave");
    await page.waitFor(`!!(window.__ct.code.state.docs.b || {}).done`);
    assert.ok(await page.eval(fileHas(`/,b,[0-9a-f]+,1,Ana,doc(,[^,\\r\\n]*){5},20/`)));

    // switching coder right after a change: Ana's pending save still writes Ana's work
    await page.eval(`(() => { const t = document.querySelector("#cdNote"); t.value = "note by Ana"; t.dispatchEvent(new Event("input", { bubbles: true })); })()`);
    await page.click("#cdWho"); await page.click(`#whoDlg button[data-slot="2"]`);
    await page.eval(`document.querySelector("#cdHelpDlg")?.close()`);
    await sleep(1200);
    const text = await page.eval(`window.__readOPFS(${file})`);
    assert.ok(!/,2,Bo,/.test(text), "no rows of Bo in Ana's file");
    assert.match(text, /note by Ana/);
    assert.deepEqual(page.exceptions.map(e => e.exception?.description || e.text), []);
  } finally { close(); }
};
