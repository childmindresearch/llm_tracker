// Project tab: texts, codebook and coders, then a copy of this page with the
// project inside it to send to the coders.

const DRAFT_KEY = "ct-draft-project";
const draft = { name: "", docs: [], docErrors: [], ignored: 0, source: "", codebook: [], cbText: "", coders: [], projectId: "", createdAt: "" };
let projectAutosave = null;

function replaceDraftWith(p, source) {
  Object.assign(draft, { name: p.name, docs: p.docs.map(d => ({ id: d.id, text: d.text, ctx: d.ctx })), docErrors: [], ignored: 0, codebook: p.codebook, coders: p.coders,
    source, projectId: p.projectId, createdAt: p.createdAt, cbText: p.codebook.map(c => c.definition ? `${c.name}: ${c.definition}` : c.name).join("\n") });
  saveDraft();
}

function loadDraft() {
  const embedded = loadEmbeddedProject();
  try { Object.assign(draft, JSON.parse(localStorage.getItem(DRAFT_KEY) || "null") || {}); } catch (e) {}
  // a project page edits its own project, never a draft left by another one in this browser
  if (embedded && draft.projectId !== embedded.projectId) draft.docs = [];
  if (!draft.docs.length && embedded) {
    Object.assign(draft, { name: embedded.name, docs: embedded.docs.map(d => ({ id: d.id, text: d.text, ctx: d.ctx })), codebook: embedded.codebook,
      cbText: embedded.codebook.map(c => c.definition ? `${c.name}: ${c.definition}` : c.name).join("\n"), coders: embedded.coders, source: "this project", projectId: embedded.projectId, createdAt: embedded.createdAt });
  }
}
function saveDraft() {
  if (!draft.projectId) draft.projectId = newProjectId();
  if (!draft.createdAt) draft.createdAt = new Date().toISOString();
  try { localStorage.setItem(DRAFT_KEY, JSON.stringify(draft)); } catch (e) { $("#warn").hidden = false; }
  if (draft.docs.length) setProject(buildProject({ name: draft.name || "Untitled project", docs: draft.docs, codebook: draft.codebook, coders: draft.coders, projectId: draft.projectId, createdAt: draft.createdAt }));
  if (projectAutosave) projectAutosave.schedule();
}

function evenSplit(nCoders, nDocs, old = []) {
  return Array.from({ length: nCoders }, (_, i) => ({ slot: i + 1, name: (old[i] && old[i].name) || "",
    from: Math.floor(i * nDocs / nCoders) + 1, to: Math.floor((i + 1) * nDocs / nCoders) }));
}
function setDocs({ docs, errors }, source, ignored = 0) {
  Object.assign(draft, { docs, docErrors: errors, source, ignored });
  draft.coders = evenSplit(Math.max(1, draft.coders.length || 2), docs.length, draft.coders);
  saveDraft(); renderProjectTab();
}

async function importDocsCSV(file) {
  const objs = rowsToObjects(parseCSV(await readText(file))), headers = Object.keys(objs[0] || {});
  if (!headers.length) { toast("That CSV is empty"); return; }
  const m = await columnMapper(headers, [
    { key: "id", label: "Document id", required: true, guess: /^(doc_?id|post_?id|id)$/i },
    { key: "text", label: "Text to code", required: true, guess: /^(text|body|selftext|content)$/i },
    { key: "title", label: "Title to put before the text", guess: /^title$/i },
    { key: "ctx", label: "Context shown to coders (not coded)", multiple: true }],
    { title: `Columns of ${file.name}`, note: "Coders mark passages in the text only; context columns are shown above it." });
  if (!m) return;
  setDocs(docsFromRows(objs, { idCol: m.id, textCol: m.text, titleCol: m.title || null, ctxCols: m.ctx.filter(c => c !== m.text && c !== m.id) }), file.name);
}

async function importDocsFolder(fileList) {
  const files = [], all = [...fileList];
  for (const f of all) {
    const path = f.webkitRelativePath || f.name;
    if (/\.txt$/i.test(path)) files.push({ path, text: await readText(f) });
    else if (/\.docx$/i.test(path)) {
      try { files.push({ path, text: await docxToText(await readBuffer(f)) }); }
      catch (e) { draft.docErrors.push(`${path}: ${e.message}`); }
    }
  }
  setDocs(docsFromFiles(files), "a folder", all.length - files.length);
}

async function importCodebookCSV(file) {
  try {
    draft.codebook = codebookFromRows(rowsToObjects(parseCSV(await readText(file))));
    draft.cbText = draft.codebook.map(c => c.definition ? `${c.name}: ${c.definition}` : c.name).join("\n");
    saveDraft(); renderProjectTab();
  } catch (e) { toast(e.message, 6000); }
}

const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
function summaryText(p) {
  const s = assignmentSummary(p);
  return [...s.perCoder.map(c => `Coder ${c.slot}: ${plural(c.count, "doc")}`), ...s.shared.map(g => `shared by ${g.slots.join("+")}: ${g.count}`),
    `unassigned: ${s.unassigned}`].join(" · ");
}

function renderProjectTab() {
  const sec = $("#tab-project"), p = app.project, nDocs = draft.docs.length;
  const coderErr = nDocs ? validateCoders(draft.coders, nDocs) : [];
  const problems = [...(!nDocs ? ["Add the texts"] : []), ...(!draft.codebook.length ? ["Add the codebook"] : []), ...coderErr];
  const ctxCols = [...new Set(draft.docs.flatMap(d => Object.keys(d.ctx || {})))];
  sec.innerHTML = `<div class="wrap" style="max-width:980px">
  <div class="card"><h3>1 · Project</h3><input type="text" id="pjName" placeholder="Project name" value="${esc(draft.name)}" style="width:100%"></div>
  <div class="card"><h3>2 · Texts</h3>
    <p class="ex">A CSV with one row per document, or a folder of .txt and .docx files (each file is one document; its name is the id).</p>
    <label class="filebtn">CSV file…<input type="file" id="pjCsv" accept=".csv,text/csv" hidden></label>
    <label class="filebtn">Folder of .txt / .docx…<input type="file" id="pjFolder" webkitdirectory multiple hidden></label>
    <label class="filebtn" for="shellProjectFile">Open a project file…</label>
    <p id="pjDocsInfo" class="${nDocs ? "ok" : "ex"}">${nDocs ? `${plural(nDocs, "document")} from ${esc(draft.source)}${draft.ignored ? ` · ${plural(draft.ignored, "file")} ignored (only .txt and .docx are read)` : ""}` : "No texts yet."}</p>
    ${draft.docErrors.length ? `<ul class="errs">${draft.docErrors.slice(0, 20).map(e => `<li>${esc(e)}</li>`).join("")}${draft.docErrors.length > 20 ? `<li>… and ${draft.docErrors.length - 20} more</li>` : ""}</ul>` : ""}
    ${nDocs ? `<table class="mini" id="pjPreview"><thead><tr><th>#</th><th>id</th><th>text</th>${ctxCols.map(c => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>
      ${draft.docs.slice(0, 5).map((d, i) => `<tr><td>${i + 1}</td><td>${esc(d.id)}</td><td>${esc(d.text.slice(0, 120))}${d.text.length > 120 ? "…" : ""}</td>${ctxCols.map(c => `<td>${esc((d.ctx || {})[c])}</td>`).join("")}</tr>`).join("")}
      </tbody></table>` : ""}
  </div>
  <div class="card"><h3>3 · Codebook</h3>
    <p class="ex">One construct per line, as <code>Name: definition</code>, or a CSV with columns <code>name</code>, <code>definition</code> and optionally <code>examples</code>.</p>
    <label class="filebtn">Codebook CSV…<input type="file" id="pjCbCsv" accept=".csv,text/csv" hidden></label>
    <textarea id="pjCbText" placeholder="Hopelessness: expects nothing good in the future">${esc(draft.cbText)}</textarea>
    <p id="pjCbInfo" class="${draft.codebook.length ? "ok" : "ex"}">${draft.codebook.length ? plural(draft.codebook.length, "construct") : "No constructs yet."}</p>
  </div>
  <div class="card"><h3>4 · Coders</h3>
    <p class="ex">Each coder codes the documents from number <i>from</i> to number <i>to</i> (in the order above). Overlapping ranges are coded by more than one coder: agreement is measured there.</p>
    <label>How many coders? <input type="number" id="pjNCoders" min="1" max="20" value="${draft.coders.length || 2}"></label>
    <table class="mini" id="pjCoders"><thead><tr><th></th><th>Name</th><th>From</th><th>To</th></tr></thead><tbody>
      ${draft.coders.map(c => `<tr data-slot="${c.slot}"><td>Coder ${c.slot}</td><td><input type="text" class="cname" value="${esc(c.name)}" placeholder="Name"></td>
        <td><input type="number" class="cfrom" value="${c.from}" min="1" max="${nDocs}"></td><td><input type="number" class="cto" value="${c.to}" min="1" max="${nDocs}"></td></tr>`).join("")}
    </tbody></table>
    <ul class="errs" id="pjCoderErr">${coderErr.map(e => `<li>${esc(e)}</li>`).join("")}</ul>
    <p id="pjSummary" class="ex">${p && nDocs && !coderErr.length ? esc(summaryText(p)) : ""}</p>
  </div>
  <div class="card"><h3>5 · Send to the coders</h3>
    <p class="ex">The project page is this same file with the texts and the codebook inside: send it to every coder. Each one picks their name when they open it.</p>
    <button class="primary" id="pjDownload"${problems.length ? " disabled" : ""}>Download project page (.html)</button>
    <button id="pjExport"${nDocs ? "" : " disabled"}>Export project file (.json)</button>
    <span class="ex">${problems.length ? esc("Missing: " + problems.join("; ")) : ""}</span>
  </div></div>`;
}

function onProjectInput(e) {
  const t = e.target;
  if (t.id === "pjName") { draft.name = t.value; saveDraft(); $("#pname").textContent = draft.name; return; }
  if (t.id === "pjCbText") {
    draft.cbText = t.value; draft.codebook = parseCodebookText(t.value); saveDraft();
    const info = $("#pjCbInfo"); info.textContent = draft.codebook.length ? plural(draft.codebook.length, "construct") : "No constructs yet."; info.className = draft.codebook.length ? "ok" : "ex";
    refreshFooter(); return;
  }
  if (t.id === "pjNCoders") {
    const n = Math.max(1, Math.min(20, +t.value || 1));
    if (n !== draft.coders.length) { draft.coders = evenSplit(n, draft.docs.length, draft.coders); saveDraft(); renderProjectTab(); $("#pjNCoders").focus(); }
    return;
  }
  const row = t.closest("#pjCoders tr[data-slot]");
  if (row) {
    const c = draft.coders.find(x => x.slot === +row.dataset.slot);
    if (t.classList.contains("cname")) c.name = t.value; else if (t.classList.contains("cfrom")) c.from = +t.value; else if (t.classList.contains("cto")) c.to = +t.value;
    saveDraft(); refreshFooter();
  }
}
function refreshFooter() {  // update errors, summary and buttons without re-rendering the inputs being typed in
  const keep = document.activeElement && document.activeElement.id ? "#" + document.activeElement.id : null;
  const focusRow = document.activeElement && document.activeElement.closest("#pjCoders tr[data-slot]");
  const cls = focusRow && [...document.activeElement.classList].find(c => /^c(name|from|to)$/.test(c));
  const pos = document.activeElement && document.activeElement.selectionStart;
  renderProjectTab();
  const el = focusRow ? $(`#pjCoders tr[data-slot="${focusRow.dataset.slot}"] .${cls}`) : keep && $(keep);
  if (el) { el.focus(); try { if (pos != null) el.setSelectionRange(pos, pos); } catch (e) {} }
}

async function onProjectChange(e) {
  const t = e.target, files = t.files;
  if (!files || !files.length) return;
  try {
    if (t.id === "pjCsv") await importDocsCSV(files[0]);
    else if (t.id === "pjFolder") await importDocsFolder(files);
    else if (t.id === "pjCbCsv") await importCodebookCSV(files[0]);
  } catch (err) { toast("Could not read the file: " + err.message, 6000); }
  t.value = "";
}

function onProjectClick(e) {
  if (e.target.id === "pjDownload" && app.project) downloadProjectHTML(app.project);
  if (e.target.id === "pjExport" && app.project) exportProjectJSON(app.project);
}

TABS.project = {
  show() {
    if (!this.ready) {
      loadDraft(); this.ready = true;
      const sec = $("#tab-project");
      sec.addEventListener("input", onProjectInput); sec.addEventListener("change", onProjectChange); sec.addEventListener("click", onProjectClick);
      if (draft.docs.length && !app.project) saveDraft();
    }
    // a project opened from a file replaces the draft
    if (app.loadedFromFile) { app.loadedFromFile = false; replaceDraftWith(app.project, "a project file"); }
    const st = document.createElement("span"), b = document.createElement("button");
    $("#hdr").append(st, b);
    if (projectAutosave) projectAutosave.dispose();
    projectAutosave = makeAutosave({ key: DRAFT_KEY, suggestedName: () => `${slug(draft.name || "project")}.project.json`,
      build: () => JSON.stringify(app.project, null, 2), statusEl: st, button: b, accept: { "application/json": [".json"] },
      load: async text => { setProject(await importProjectJSON(new Blob([text]))); replaceDraftWith(app.project, "the auto-saved project file"); renderProjectTab(); } });
    projectAutosave.init();
    renderProjectTab();
  },
};
