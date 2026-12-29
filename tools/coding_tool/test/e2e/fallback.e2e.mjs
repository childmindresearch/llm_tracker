// Safari / Firefox (no save dialog API) and a browser whose storage is full.
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { buildProject } from "../../src/core/project.js";
import { writeProjectHTML } from "../helpers/projecthtml.mjs";
import { sleep } from "./cdp.mjs";

export default async ({ launch, assert }) => {
  const project = buildProject({ name: "Fallback", docs: [{ id: "a", text: "Some text" }], codebook: [{ name: "X", definition: "", examples: "" }],
    coders: [{ slot: 1, name: "Ana", from: 1, to: 1 }] });
  const url = pathToFileURL(writeProjectHTML(project, join(mkdtempSync(join(tmpdir(), "ct-fb-")), "p.html"))).href;
  const { page, close } = await launch();
  try {
    await page.addInit(`window.showSaveFilePicker = undefined; Storage.prototype.setItem = function () { throw new DOMException("full", "QuotaExceededError"); };`);
    await page.open(url);
    await page.click(`#whoDlg button[data-slot="1"]`);
    await page.eval(`document.querySelector("#cdHelpDlg")?.close()`);
    await page.click("#cdDone");
    await sleep(100);
    assert.equal(await page.eval(`document.querySelector("#cdAutosave").hidden`), true, "no auto-save button");
    assert.equal(await page.eval(`document.querySelector("#cdDownload").hidden`), false, "download button");
    assert.equal(await page.eval(`document.querySelector("#warn").hidden`), false, "storage warning");
    for (const tab of ["project", "adjudicate", "code"]) await page.click(`#tabs button[data-tab="${tab}"]`);
    const dl = await page.download(() => page.click("#cdDownload"));
    assert.match(dl.text, /,doc,/);
    assert.deepEqual(page.exceptions.map(e => e.exception?.description || e.text), []);
  } finally { close(); }
};
