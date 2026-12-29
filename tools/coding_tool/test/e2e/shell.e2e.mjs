import { writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { buildProject } from "../../src/core/project.js";
import { sleep } from "./cdp.mjs";

export default async ({ launch, fileUrl, assert }) => {
  const tricky = "Hola 😀 </script><b>x</b> & \u2028 fin";
  const project = buildProject({ name: "Shell test", docs: [{ id: "a", text: tricky }, { id: "b", text: "Otro" }],
    codebook: [{ name: "X", definition: "", examples: "" }], coders: [{ slot: 1, name: "Ana", from: 1, to: 2 }] });
  const dir = mkdtempSync(join(tmpdir(), "ct-shell-")), pj = join(dir, "p.project.json");
  writeFileSync(pj, JSON.stringify(project));
  const { page, close } = await launch();
  try {
    await page.stubPicker();
    await page.open(fileUrl);
    assert.equal(await page.eval(`document.querySelector("#tab-project").hidden`), false, "empty tool opens on Project");
    await page.setFiles("#shellProjectFile", [pj]);
    await page.waitFor(`window.__ct.app.project && window.__ct.app.project.docs.length === 2`);
    const dl = await page.download(() => page.eval(`window.__ct.downloadProjectHTML(window.__ct.app.project)`));
    assert.match(dl.name, /\.html$/);

    await page.open(pathToFileURL(dl.path).href);
    assert.equal(await page.eval(`document.querySelector("#tab-code").hidden`), false, "project HTML opens on Code");
    assert.equal(await page.eval(`window.__ct.loadEmbeddedProject().docs[0].text`), tricky);
    assert.equal(await page.eval(`document.querySelectorAll("body script").length`), 2, "embedded text did not break out of its script tag");

    // auto-save: a test autosaver writes a counter to the OPFS stand-in for the picked file
    await page.eval(`(() => { const st = document.createElement("span"), b = document.createElement("button"); document.body.append(st, b);
      window.__n = 0; window.__as = window.__ct.makeAutosave({ key: "test-key", suggestedName: () => "auto.txt", build: () => "n=" + window.__n, statusEl: st, button: b });
      window.__as.init().then(() => b.click()); })()`);
    await page.waitFor(`window.__readOPFS("auto.txt").then(t => t === "n=0").catch(() => false)`);
    await page.eval(`window.__n = 5; window.__as.schedule()`);
    await page.waitFor(`window.__readOPFS("auto.txt").then(t => t === "n=5").catch(() => false)`, 3000);
    await page.reload();
    await page.eval(`(() => { const st = document.createElement("span"), b = document.createElement("button"); document.body.append(st, b);
      window.__as = window.__ct.makeAutosave({ key: "test-key", suggestedName: () => "auto.txt", build: () => "n=9", statusEl: st, button: b });
      return window.__as.init().then(() => window.__as.schedule()); })()`);
    await page.waitFor(`window.__readOPFS("auto.txt").then(t => t === "n=9").catch(() => false)`, 3000);
    await sleep(50);
    assert.deepEqual(page.exceptions.map(e => e.exception?.description || e.text), []);
  } finally { close(); }
};
