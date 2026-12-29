import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { buildProject } from "../../src/core/project.js";
import { toCSV } from "../../src/core/csv.js";
import { makeZip, xlsxFixture } from "../helpers/makezip.mjs";
import { writeProjectHTML } from "../helpers/projecthtml.mjs";

export default async ({ launch, assert }) => {
  const project = buildProject({ name: "Ext", docs: [{ id: "p1", text: "I can do this now" }, { id: "p2", text: "Nobody cares about me" }, { id: "p3", text: "Fine, really fine" }],
    codebook: [{ name: "Hope", definition: "", examples: "" }, { name: "Lonely", definition: "", examples: "" }],
    coders: [{ slot: 1, name: "Lia", from: 1, to: 3 }, { slot: 2, name: "Noa", from: 1, to: 3 }] });
  const dir = mkdtempSync(join(tmpdir(), "ct-ext-"));
  writeFileSync(join(dir, "meg.xlsx"), makeZip(xlsxFixture([["post", "Hope", "Lonely"], ["p1", "can do thi", ""], ["p2", "", "not in the text"], ["p3", "", ""]])));
  writeFileSync(join(dir, "eva.csv"), toCSV([["post_id", "construct", "quote"], ["p1", "Hope", "do this"], ["p2", "Lonely", "Nobody cares"]]));
  const url = pathToFileURL(writeProjectHTML(project, join(dir, "p.html"))).href;
  const { page, close } = await launch();
  const map = async (pairs) => {
    await page.waitFor(`document.querySelector("#mapper[open]")`);
    await page.eval(`(() => { const s = k => document.querySelector('#mapper [data-key="' + k + '"]'); const v = ${JSON.stringify(pairs)};
      for (const [k, x] of Object.entries(v)) { const e = s(k); if (Array.isArray(x)) for (const o of e.options) o.selected = x.includes(o.value); else e.value = x; } })()`);
    await page.click("#mapperOk");
  };
  try {
    await page.open(url);
    await page.eval(`document.querySelector("#whoDlg")?.close()`);
    await page.click(`#tabs button[data-tab="adjudicate"]`);

    await page.click("#adjExternal");
    await page.waitFor(`document.querySelector("#extDlg[open]")`);
    await page.eval(`document.querySelector("#extSlot").value = "1"; document.querySelector("#extModeWide").checked = true`);
    await page.setFiles("#extFile", [join(dir, "meg.xlsx")]);
    await map({ doc: "post", constructs: ["Hope", "Lonely"] });
    await page.waitFor(`/Coder A · imported/.test(document.querySelector("#adjFileList").textContent)`);

    await page.click("#adjExternal");
    await page.waitFor(`document.querySelector("#extDlg[open]")`);
    await page.eval(`document.querySelector("#extSlot").value = "2"; document.querySelector("#extModeLong").checked = true`);
    await page.setFiles("#extFile", [join(dir, "eva.csv")]);
    await map({ doc: "post_id", construct: "construct", quote: "quote" });
    await page.waitFor(`/Coder B · imported/.test(document.querySelector("#adjFileList").textContent)`);
    assert.match(await page.eval(`document.querySelector("#adjFileList").textContent`), /1 quote not found in the text/);
    assert.match(await page.eval(`document.querySelector("#adjAgreement").textContent`), /3 documents coded by 2 or more coders/);

    await page.click("#adjStart");
    await page.eval(`document.querySelector("#adjHelpDlg")?.close()`);
    const p1 = await page.eval(`window.__ct.adj.post("p1")`);
    assert.deepEqual(p1.agreed.map(c => c.quote), ["can do this"], "the mid-word quote is widened and merges with Noa's");
    const p2 = await page.eval(`window.__ct.adj.post("p2")`);
    assert.deepEqual(p2.codes.map(c => [c.quote, c.start === null]), [["Nobody cares", false], ["not in the text", true]], "unlocated quotes come last");
    assert.deepEqual(page.exceptions.map(e => e.exception?.description || e.text), []);
  } finally { close(); }
};
