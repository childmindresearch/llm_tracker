// Codings made outside this tool (a spreadsheet per coder, with quotes instead
// of positions): each quote is located in the text.
import { locateQuote } from "../core/marks.js";
import { docsForSlot } from "../core/project.js";
import { parseCSV, rowsToObjects } from "../core/csv.js";
import { xlsxToRows } from "../core/office.js";

// mapping: { mode: "long", doc, construct, quote?, coder?, coderValue? } or { mode: "wide", doc, constructs: [col…] }.
// In wide mode a cell is empty or 0 (absent), 1 (present, no quote) or quotes separated by " | ".
export function externalToCodings(project, rows, mapping, slot) {
  const byId = new Map(project.docs.map(d => [d.id, d])), known = new Set(project.codebook.map(c => c.name));
  const codings = [], unknownDocs = new Set(), unknownConstructs = new Set();
  let unlocated = 0;
  const add = (d, construct, quote) => {
    quote = String(quote ?? "").trim();
    const at = quote ? locateQuote(d.text, quote) : null;
    if (quote && !at) unlocated++;
    if (!known.has(construct)) unknownConstructs.add(construct);
    codings.push(at ? { docId: d.id, slot, construct, start: at[0], end: at[1], quote: d.text.slice(at[0], at[1]), comment: "" }
      : { docId: d.id, slot, construct, start: null, end: null, quote, comment: "" });
  };
  for (const r of rows) {
    if (mapping.coder && String(r[mapping.coder]).trim() !== mapping.coderValue) continue;
    const id = String(r[mapping.doc] ?? "").trim(); if (!id) continue;
    const d = byId.get(id); if (!d) { unknownDocs.add(id); continue; }
    if (mapping.mode === "wide") {
      for (const col of mapping.constructs) {
        const v = String(r[col] ?? "").trim();
        if (!v || v === "0") continue;
        if (v === "1") add(d, col, "");
        else v.split(" | ").filter(q => q.trim()).forEach(q => add(d, col, q));
      }
    } else {
      const construct = String(r[mapping.construct] ?? "").trim();
      if (construct) add(d, construct, mapping.quote ? r[mapping.quote] : "");
    }
  }
  return { codings, finished: new Set(docsForSlot(project, slot).map(d => d.id)), unlocated, unknownDocs: [...unknownDocs], unknownConstructs: [...unknownConstructs] };
}

async function readTable(file) {
  const rows = /\.xlsx$/i.test(file.name) ? await xlsxToRows(await file.arrayBuffer()) : parseCSV(await file.text());
  return rowsToObjects(rows);
}

function openExternalImport(project, addEntry, done) {
  let dlg = document.querySelector("#extDlg");
  if (!dlg) { dlg = document.createElement("dialog"); dlg.id = "extDlg"; dlg.style.width = "min(560px,92vw)"; document.body.append(dlg); }
  dlg.innerHTML = `<div class="inner"><h2>Import codings made outside this tool</h2>
    <p class="ex">A CSV or .xlsx with one coder's codings. Quotes are located in the texts; the ones that cannot be found are kept and listed at the end of each document.</p>
    <label class="mapf"><span>Whose codings are these?</span><select id="extSlot">${project.coders.map(c => `<option value="${c.slot}">Coder ${c.slot} · ${esc(c.name)} (documents ${c.from}–${c.to})</option>`).join("")}</select></label>
    <div class="mapf"><span>Layout</span><div><label><input type="radio" name="extMode" id="extModeLong" checked> one row per coding (document, construct, quote)</label><br>
      <label><input type="radio" name="extMode" id="extModeWide"> one column per construct (each cell: quotes, or 1 / 0)</label></div></div>
    <label class="filebtn">Choose the file…<input type="file" id="extFile" accept=".csv,.xlsx,text/csv" hidden></label></div>
    <div class="dlgfoot"><span class="spacer"></span><button id="extCancel">Cancel</button></div>`;
  dlg.querySelector("#extCancel").onclick = () => dlg.close();
  dlg.querySelector("#extFile").onchange = async e => {
    const file = e.target.files[0]; if (!file) return;
    const slot = +dlg.querySelector("#extSlot").value, wide = dlg.querySelector("#extModeWide").checked;
    dlg.close();
    try {
      const objs = await readTable(file), headers = Object.keys(objs[0] || {});
      if (!headers.length) { toast("That file is empty"); return; }
      const docField = { key: "doc", label: "Document id", required: true, guess: /^(doc_?id|post_?id|id|post|doc)$/i };
      const m = await columnMapper(headers, wide ? [docField, { key: "constructs", label: "Construct columns", multiple: true }]
        : [docField, { key: "construct", label: "Construct", required: true, guess: /^(construct|code|label)$/i },
          { key: "quote", label: "Quote", guess: /^(quote|excerpt|text|evidence)$/i }, { key: "coder", label: "Coder (if the file has several)", guess: /^coder$/i }],
        { title: `Columns of ${file.name}` });
      if (!m) return;
      const mapping = { mode: wide ? "wide" : "long", ...m };
      if (!wide && m.coder) {
        const values = [...new Set(objs.map(o => String(o[m.coder]).trim()).filter(Boolean))];
        const w = await columnMapper(values, [{ key: "value", label: `Which coder is Coder ${slot}?`, required: true }], { title: "Coder in the file" });
        if (!w) return;
        mapping.coderValue = w.value;
      }
      if (wide && !mapping.constructs.length) { toast("Choose at least one construct column", 5000); return; }
      const r = externalToCodings(project, objs, mapping, slot), c = project.coders.find(x => x.slot === slot);
      addEntry({ fileName: file.name, slot, name: c.name, codings: r.codings, finished: r.finished, skipped: [], unknownConstructs: r.unknownConstructs,
        external: true, unlocated: r.unlocated, unknownDocs: r.unknownDocs });
      done();
      toast(`Imported ${r.codings.length} codings for ${c.name}` + (r.unlocated ? ` (${r.unlocated} quotes not found in the text)` : ""), 5000);
    } catch (err) { toast("Could not read the file: " + err.message, 6000); }
  };
  dlg.showModal();
}
