import { writeFileSync, mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { toCSV } from "../../src/core/csv.js";
import { buildProject } from "../../src/core/project.js";
import { makeZip, docxFixture } from "../helpers/makezip.mjs";

const embedded = html => JSON.parse(/<script id="project" type="application\/json">([\s\S]*?)<\/script>/.exec(html)[1]);

export default async ({ launch, fileUrl, assert }) => {
  const dir = mkdtempSync(join(tmpdir(), "ct-proj-"));
  const rows = [["post_id", "title", "body", "subreddit"]];
  for (let i = 1; i <= 12; i++) rows.push(["p" + i, i === 1 ? "My title" : "", i === 2 ? "line one\r\nline two" : `body of post ${i}`, "SW"]);
  writeFileSync(join(dir, "posts.csv"), toCSV(rows));
  const folder = join(dir, "folder"); require_mkdir(folder);
  writeFileSync(join(folder, "doc10.txt"), "ten"); writeFileSync(join(folder, "doc2.txt"), "two");
  writeFileSync(join(folder, "doc1.docx"), makeZip(docxFixture("<w:p><w:r><w:t>one from word</w:t></w:r></w:p>")));
  writeFileSync(join(folder, "notes.pdf"), "x");

  const { page, close } = await launch();
  try {
    await page.open(fileUrl);
    await page.eval(`document.querySelector("#pjName").value = "Test study"; document.querySelector("#pjName").dispatchEvent(new Event("input", { bubbles: true }))`);
    await page.setFiles("#pjCsv", [join(dir, "posts.csv")]);
    await page.waitFor(`document.querySelector("#mapper[open]")`);
    await page.eval(`(() => { const s = k => document.querySelector('#mapper [data-key="' + k + '"]');
      s("id").value = "post_id"; s("text").value = "body"; s("title").value = "title";
      for (const o of s("ctx").options) o.selected = o.value === "subreddit"; })()`);
    await page.click("#mapperOk");
    await page.waitFor(`document.querySelector("#pjDocsInfo").textContent.includes("12 documents")`);
    assert.equal(await page.eval(`document.querySelectorAll("#pjPreview tbody tr").length`), 5);

    await page.eval(`(() => { const t = document.querySelector("#pjCbText"); t.value = "Hopelessness: no future\\nBurden\\tfeels like a burden\\nLoneliness"; t.dispatchEvent(new Event("input", { bubbles: true })); })()`);
    await page.waitFor(`document.querySelector("#pjCbInfo").textContent.includes("3 constructs")`);
    await page.eval(`(() => { const n = document.querySelector("#pjNCoders"); n.value = "2"; n.dispatchEvent(new Event("input", { bubbles: true })); })()`);
    await page.eval(`(() => { const set = (sel, v) => { const e = document.querySelector(sel); e.value = v; e.dispatchEvent(new Event("input", { bubbles: true })); };
      set('#pjCoders [data-slot="1"] .cname', "Lia"); set('#pjCoders [data-slot="1"] .cfrom', "1"); set('#pjCoders [data-slot="1"] .cto', "8");
      set('#pjCoders [data-slot="2"] .cname', "Noa"); set('#pjCoders [data-slot="2"] .cfrom', "5"); set('#pjCoders [data-slot="2"] .cto', "12"); })()`);
    const summary = await page.eval(`document.querySelector("#pjSummary").textContent`);
    assert.match(summary, /shared by 1\+2: 4/);
    assert.match(summary, /unassigned: 0/);
    assert.equal(await page.eval(`document.querySelector("#pjDownload").disabled`), false);

    const dl = await page.download(() => page.click("#pjDownload"));
    const p = embedded(dl.text);
    assert.equal(p.docs.length, 12);
    assert.equal(p.docs[0].text.startsWith("My title\n\n"), true);
    assert.equal(p.docs[1].text, "line one\nline two");
    assert.deepEqual(p.docs[0].ctx, { subreddit: "SW" });
    assert.deepEqual(p.coders.map(c => [c.name, c.from, c.to]), [["Lia", 1, 8], ["Noa", 5, 12]]);
    assert.equal(p.codebook.length, 3);

    // a bad range blocks the download
    await page.eval(`(() => { const e = document.querySelector('#pjCoders [data-slot="2"] .cto'); e.value = "40"; e.dispatchEvent(new Event("input", { bubbles: true })); })()`);
    assert.equal(await page.eval(`document.querySelector("#pjDownload").disabled`), true);
    assert.match(await page.eval(`document.querySelector("#pjCoderErr").textContent`), /at most 12/);

    // the draft survives a reload
    await page.reload();
    assert.match(await page.eval(`document.querySelector("#pjDocsInfo").textContent`), /12 documents/);

    // opening a project file replaces the existing draft, and stays after editing
    const other = join(dir, "other.project.json");
    writeFileSync(other, JSON.stringify(buildProject({ name: "Imported study", docs: [{ id: "x1", text: "one" }, { id: "x2", text: "two" }],
      codebook: [{ name: "Z", definition: "", examples: "" }], coders: [{ slot: 1, name: "Zoe", from: 1, to: 2 }] })));
    await page.setFiles("#shellProjectFile", [other]);
    await page.waitFor(`/2 documents/.test(document.querySelector("#pjDocsInfo").textContent)`);
    assert.equal(await page.eval(`document.querySelector("#pjName").value`), "Imported study");
    await page.eval(`(() => { const e = document.querySelector("#pjName"); e.value = "Imported study v2"; e.dispatchEvent(new Event("input", { bubbles: true })); })()`);
    assert.deepEqual(await page.eval(`window.__ct.app.project.docs.map(d => d.id)`), ["x1", "x2"]);

    // folder of .txt / .docx
    await page.setFiles("#pjFolder", [folder]);
    await page.waitFor(`document.querySelector("#pjDocsInfo").textContent.includes("3 documents")`);
    assert.match(await page.eval(`document.querySelector("#pjDocsInfo").textContent`), /1 file ignored/);
    assert.deepEqual(await page.eval(`window.__ct.app.project.docs.map(d => [d.id, d.text])`), [["doc1", "one from word"], ["doc2", "two"], ["doc10", "ten"]]);
    assert.deepEqual(page.exceptions.map(e => e.exception?.description || e.text), []);
  } finally { close(); }
};
import { mkdirSync } from "node:fs";
function require_mkdir(d) { mkdirSync(d, { recursive: true }); }
