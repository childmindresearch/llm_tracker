import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { buildProject } from "../../src/core/project.js";
import { parseCSV, rowsToObjects } from "../../src/core/csv.js";
import { writeProjectHTML, SELECT_JS } from "../helpers/projecthtml.mjs";
import { sleep } from "./cdp.mjs";
import { readFileSync } from "node:fs";
import { readZip } from "../../src/core/zip.js";

const TEXT = "Hola 😀 mundo, me siento solo y sin futuro";
export default async ({ launch, assert }) => {
  const project = buildProject({ name: "Code test",
    docs: [{ id: "a", text: TEXT, ctx: { subreddit: "SW" } }, { id: "b", text: "Second document here" }, { id: "c", text: "Third one" }],
    codebook: ["Hopelessness", "Loneliness", "Burden"].map(name => ({ name, definition: "def of " + name, examples: "" })),
    coders: [{ slot: 1, name: "Lia", from: 1, to: 2 }, { slot: 2, name: "Noa", from: 2, to: 3 }] });
  const url = pathToFileURL(writeProjectHTML(project, join(mkdtempSync(join(tmpdir(), "ct-code-")), "p.html"))).href;
  const { page, close } = await launch();
  const mark = async (a, b, query) => {
    await page.eval(`__select("#cdText", ${a}, ${b})`);
    await page.waitFor(`!document.querySelector("#cdPop").hidden`);
    await page.eval(`(() => { const i = document.querySelector("#cdSearch"); i.value = ${JSON.stringify(query)}; i.dispatchEvent(new Event("input", { bubbles: true }));
      i.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true })); })()`);
  };
  const marks = () => page.eval(`window.__ct.code.state.docs.a.marks.map(m => [m.construct, m.start, m.end])`);
  try {
    await page.addInit(SELECT_JS);
    await page.open(url);
    await page.waitFor(`document.querySelector("#whoDlg[open]")`);
    await page.click(`#whoDlg button[data-slot="1"]`);
    if (await page.eval(`!!document.querySelector("#cdHelpDlg[open]")`)) await page.click("#cdHelpClose");
    assert.equal(await page.eval(`document.querySelectorAll("#cdList [data-doc]").length`), 2);
    assert.match(await page.eval(`document.querySelector("#cdCtx").textContent`), /SW/);

    await mark(10, 27, "hopel");
    assert.deepEqual(await marks(), [["Hopelessness", 8, 29]]);
    assert.equal(TEXT.slice(8, 29), "mundo, me siento solo");
    await mark(26, 42, "Lonel");           // starts inside the highlight just made
    await mark(5, 7, "burd");              // the emoji
    assert.deepEqual(await marks(), [["Burden", 5, 7], ["Hopelessness", 8, 29], ["Loneliness", 25, 42]]);
    assert.equal(await page.eval(`document.querySelector("#cdText").textContent`), TEXT, "highlights do not change the text");
    assert.equal(await page.eval(`document.querySelectorAll("#cdMarks [data-id]").length`), 3);

    // a construct that is not in the codebook
    await mark(32, 35, "Grief");
    assert.deepEqual((await marks()).find(m => m[0] === "Grief"), ["Grief", 32, 35]);
    await page.eval(`__select("#cdText", 0, 4)`);
    await page.eval(`(() => { const i = document.querySelector("#cdSearch"); i.value = "gri"; i.dispatchEvent(new Event("input", { bubbles: true })); })()`);
    assert.match(await page.eval(`document.querySelector("#cdSugg").textContent`), /^Grief/, "the new construct is offered again");
    await page.eval(`document.querySelector("#cdSearch").dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }))`);

    // the header fits next to the tabs in a narrower window
    await page.send("Emulation.setDeviceMetricsOverride", { width: 1190, height: 800, deviceScaleFactor: 1, mobile: false });
    await sleep(100);
    const [tabsRight, hdrLeft] = await page.eval(`[document.querySelector("#tabs").getBoundingClientRect().right, Math.min(...[...document.querySelectorAll("#hdr > *")].filter(e => e.offsetParent).map(e => e.getBoundingClientRect().left))]`);
    assert.ok(hdrLeft >= tabsRight, `header controls (${hdrLeft}) do not overlap the tabs (${tabsRight})`);
    await page.send("Emulation.clearDeviceMetricsOverride");

    await page.click("#cdDone");
    assert.equal(await page.eval(`window.__ct.code.cur().id`), "b", "done moves to the next document");
    const dl = await page.download(() => page.click("#cdDownload"));
    assert.match(dl.name, /^coding_Lia_\d{4}-\d\d-\d\d\.csv$/);
    const rows = rowsToObjects(parseCSV(dl.text));
    assert.ok(rows.find(r => r.kind === "doc" && r.doc_id === "a").doc_done);
    for (const r of rows.filter(r => r.kind === "mark")) assert.equal(r.quote, TEXT.slice(+r.start, +r.end));
    assert.deepEqual(rows.filter(r => r.kind === "mark").map(r => r.quote), ["😀", "mundo, me siento solo", "solo y sin futuro", "sin"]);

    // finishing every document shows the final screen, with the new constructs to describe
    await page.click("#cdDone");                                      // b is the last one
    await page.waitFor(`document.querySelector("#cdFinishDlg[open]")`);
    assert.match(await page.eval(`document.querySelector("#cdFinishDlg").textContent`), /Grief/);
    await page.eval(`(() => { const t = document.querySelector('#cdFinishDlg textarea[data-name="Grief"]'); t.value = "sadness after a loss"; t.dispatchEvent(new Event("input", { bubbles: true })); })()`);
    const zip = await page.download(() => page.click("#cdFinishDownload"));
    assert.match(zip.name, /^coding_Lia_\d{4}-\d\d-\d\d\.zip$/);
    const zb = readFileSync(zip.path), files = await readZip(zb.buffer.slice(zb.byteOffset, zb.byteOffset + zb.byteLength));
    const names = [...files.keys()].sort();
    assert.equal(names.length, 2);
    const csvName = names.find(n => n.startsWith("coding_")), ncName = names.find(n => n.startsWith("new_constructs_"));
    const nc = rowsToObjects(parseCSV(new TextDecoder().decode(files.get(ncName))));
    assert.deepEqual(nc.map(r => [r.construct, r.description, r.marks]), [["Grief", "sadness after a loss", "1"]]);
    assert.match(new TextDecoder().decode(files.get(csvName)), /construct,Grief,,,,sadness after a loss/);
    await page.eval(`document.querySelector("#cdFinishDlg").close()`);

    // the coordinator can add the .zip as it is
    await page.click(`#tabs button[data-tab="adjudicate"]`);
    await page.setFiles("#adjFiles", [zip.path]);
    await page.waitFor(`document.querySelectorAll("#adjFileList li").length === 1 && !/bad/.test(document.querySelector("#adjFileList li").className)`);
    await page.click(`#tabs button[data-tab="code"]`);

    await page.reload();
    await page.waitFor(`document.querySelector("#whoDlg[open]")`);
    assert.equal(await page.eval(`document.querySelector("#whoDlg button.primary").dataset.slot`), "1", "the last coder is offered first");
    await page.click(`#whoDlg button.primary`);
    assert.equal((await page.eval(`window.__ct.code.state.docs.a.marks.length`)), 4);

    await page.click("#cdWho");
    await page.click(`#whoDlg button[data-slot="2"]`);
    if (await page.eval(`!!document.querySelector("#cdHelpDlg[open]")`)) await page.click("#cdHelpClose");
    assert.deepEqual(await page.eval(`[...document.querySelectorAll("#cdList [data-doc]")].map(e => e.dataset.doc)`), ["b", "c"]);
    assert.deepEqual(await page.eval(`window.__ct.code.state.docs`), {});
    assert.deepEqual(page.exceptions.map(e => e.exception?.description || e.text), []);
  } finally { close(); }
};
