// A text fixed mid-study (same project id): the coder's marks on that document
// follow their quote, the document goes back to "not done", the rest is untouched.
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { buildProject } from "../../src/core/project.js";
import { writeProjectHTML, SELECT_JS } from "../helpers/projecthtml.mjs";

export default async ({ launch, assert }) => {
  const dir = mkdtempSync(join(tmpdir(), "ct-chg-"));
  const base = { name: "Changed", codebook: [{ name: "Lonely", definition: "", examples: "" }], coders: [{ slot: 1, name: "Ana", from: 1, to: 2 }] };
  const v1 = buildProject({ ...base, docs: [{ id: "a", text: "I feel so alone" }, { id: "b", text: "Fine today" }] });
  const v2 = buildProject({ ...base, projectId: v1.projectId, docs: [{ id: "a", text: "Honestly, I feel so alone" }, { id: "b", text: "Fine today" }] });
  const u1 = pathToFileURL(writeProjectHTML(v1, join(dir, "v1.html"))).href, u2 = pathToFileURL(writeProjectHTML(v2, join(dir, "v2.html"))).href;
  const { page, close } = await launch();
  try {
    await page.addInit(SELECT_JS);
    await page.open(u1);
    await page.click(`#whoDlg button[data-slot="1"]`); await page.click("#cdHelpClose");
    await page.eval(`__select("#cdText", 10, 15)`);
    await page.eval(`(() => { const i = document.querySelector("#cdSearch"); i.value = "Lon"; i.dispatchEvent(new Event("input", { bubbles: true })); i.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true })); })()`);
    await page.click("#cdDone");   // a done → b
    await page.click("#cdDone");   // b done
    await page.open(u2);
    await page.click(`#whoDlg button[data-slot="1"]`);
    const s = await page.eval(`window.__ct.code.state.docs`);
    assert.deepEqual(s.a.marks.map(m => [m.construct, m.start, m.end]), [["Lonely", 20, 25]]);
    assert.equal(s.a.done, "", "the changed document is reopened");
    assert.ok(s.b.done, "an unchanged document stays done");
    assert.match(await page.eval(`document.querySelector("#toast").textContent`), /1 document.*changed/);
    assert.deepEqual(page.exceptions.map(e => e.exception?.description || e.text), []);
  } finally { close(); }
};
