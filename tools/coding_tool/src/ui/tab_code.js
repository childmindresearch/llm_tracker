// Code tab: a coder reads their documents, selects passages and gives each a
// construct of the codebook. Their work is kept in this browser and, if they
// choose, auto-saved to a CSV that the coordinator collects.

const code = { project: null, state: null, key: "", cur: () => code.docs[code.state.cur], docs: [], filter: false, autosave: null, pop: null, hover: null };

const whoKey = p => `ct-${p.projectId}-who`;
const codeKey = (p, slot) => `ct-${p.projectId}-code-${slot}`;
function codeSave() {
  try { localStorage.setItem(code.key, JSON.stringify(code.state)); } catch (e) { $("#warn").hidden = false; }
  if (code.autosave) code.autosave.schedule();
}
const docState = id => code.state.docs[id] || (code.state.docs[id] = { marks: [], done: "", note: "", hash: code.project.docs.find(d => d.id === id).hash });
const pruneDoc = id => { const s = code.state.docs[id]; if (s && !s.marks.length && !s.done && !s.note) delete code.state.docs[id]; };

// [start, end) of the current selection inside container, in plain-text offsets.
function selectionOffsets(container) {
  const sel = getSelection();
  if (!sel.rangeCount || sel.isCollapsed) return null;
  const r = sel.getRangeAt(0);
  if (!container.contains(r.startContainer) || !container.contains(r.endContainer)) return null;
  const at = (node, off) => { const x = document.createRange(); x.setStart(container, 0); x.setEnd(node, off); return x.toString().length; };
  return [at(r.startContainer, r.startOffset), at(r.endContainer, r.endOffset)];
}
function trimSpan(text, a, b) {
  while (a < b && /\s/.test(text[a])) a++;
  while (b > a && /\s/.test(text[b - 1])) b--;
  return a < b ? wordWiden(text, a, b) : null;
}

function renderMarkedText(text, marks, hoverId) {
  const cuts = new Set([0, text.length]);
  for (const m of marks) { cuts.add(m.start); cuts.add(m.end); }
  const pts = [...cuts].sort((a, b) => a - b);
  let html = "";
  for (let i = 0; i < pts.length - 1; i++) {
    const a = pts[i], b = pts[i + 1], seg = esc(text.slice(a, b)), on = marks.filter(m => m.start <= a && m.end >= b);
    html += on.length ? `<mark class="m${on.length > 1 ? " multi" : ""}${on.some(m => m.id === hoverId) ? " hov" : ""}" data-ids="${esc(on.map(m => m.id).join("\n"))}" title="${esc(on.map(m => m.construct).join(", "))}">${seg}</mark>` : seg;
  }
  return html;
}

function codeHeader() {
  const done = code.docs.filter(d => code.state.docs[d.id] && code.state.docs[d.id].done).length;
  $("#hdr").innerHTML = `<div class="progress"><div class="bar"><div style="width:${code.docs.length ? 100 * done / code.docs.length : 0}%"></div></div><span id="cdCount">${done} of ${code.docs.length} done</span></div>
    <span id="cdAsStatus" class="autosave" hidden></span><button id="cdAutosave" hidden></button>
    <button class="ghost" id="cdWho" title="Switch coder">${esc(code.state.name)} ▾</button>
    <button class="ghost" id="cdHelp">Instructions</button>
    <select id="cdExport" title="Export"><option value="">Export…</option><option value="long">Marks, one row each (CSV)</option><option value="matrix">Document × construct 0/1 (CSV)</option><option value="json">JSON</option></select>
    <button class="primary" id="cdDownload">Download my coding</button>`;
  if (code.autosave) code.autosave.dispose();
  const st = code.state, pr = code.project;   // this instance only ever writes this coder's work
  code.autosave = makeAutosave({ key: code.key, suggestedName: codingFileName, build: () => coderStateToCSV(pr, st), statusEl: $("#cdAsStatus"), button: $("#cdAutosave"),
    load: text => loadCodingText(text) });
  code.autosave.init();
}
const codingFileName = () => `coding_${slug(code.state.name)}_${today()}.csv`;

function renderCode() {
  const sec = $("#tab-code"), d = code.cur();
  if (!d) { sec.innerHTML = `<div class="wrap"><p>No documents are assigned to you in this project.</p></div>`; return; }
  const s = code.state.docs[d.id] || { marks: [], done: "", note: "" }, marks = [...s.marks].sort((a, b) => a.start - b.start || a.construct.localeCompare(b.construct));
  const list = code.docs.map((x, i) => ({ x, i })).filter(({ x, i }) => !code.filter || i === code.state.cur || !(code.state.docs[x.id] && code.state.docs[x.id].done));
  const ctx = Object.entries(d.ctx || {}).filter(([, v]) => v);
  sec.innerHTML = `<div class="wrap" style="max-width:1400px"><div class="cgrid">
    <div class="doclist" id="cdList"><label class="flt"><input type="checkbox" id="cdFilter"${code.filter ? " checked" : ""}> only not done</label>
      ${list.map(({ x, i }) => { const st = code.state.docs[x.id]; return `<div data-doc="${esc(x.id)}" data-i="${i}" class="${i === code.state.cur ? "cur" : ""}"><span class="st">${st && st.done ? "✓" : st && st.marks.length ? "•" : ""}</span>${esc(x.id)}</div>`; }).join("")}</div>
    <div><div class="postnav"><button id="cdPrev" title="Previous (←)">‹</button><h2>${esc(d.id)}</h2><button id="cdNext" title="Next (→)">›</button>
      <span class="badge"${s.done ? "" : " hidden"}>Done</span><span class="spacer"></span><span class="ex">${code.state.cur + 1} / ${code.docs.length}</span></div>
      ${ctx.length ? `<div class="ctx" id="cdCtx">${ctx.map(([k, v]) => `<span><b>${esc(k)}:</b> ${esc(v)}</span>`).join("")}</div>` : `<div id="cdCtx"></div>`}
      <div class="text" id="cdText">${renderMarkedText(d.text, marks, code.hover)}</div></div>
    <div class="panel mk"><h3>Your marks (${marks.length})</h3>
      <div id="cdMarks">${marks.length ? marks.map(m => `<div class="row" data-id="${esc(m.id)}"><label><b>${esc(m.construct)}</b>${code.project.codebook.some(c => c.name === m.construct) ? "" : ' <span class="who you">new</span>'}<span class="q">“${esc(short(d.text.slice(m.start, m.end)))}”</span>
        ${m.comment || m.id === code.commentOpen ? `<textarea class="cm" data-id="${esc(m.id)}" placeholder="Comment">${esc(m.comment)}</textarea>` : ""}</label>
        <span class="acts"><button class="ghost" data-act="change" title="Change construct">✎</button><button class="ghost" data-act="comment" title="Comment">💬</button><button class="ghost" data-act="del" title="Delete">×</button></span></div>`).join("")
        : `<div class="empty">Select text in the document to mark a passage.</div>`}</div>
      <h3>Note on this document</h3><textarea id="cdNote" placeholder="Optional">${esc(s.note)}</textarea>
      <button class="primary done" id="cdDone">${s.done ? "Mark as not done" : "Done, next document"}</button>
      <div class="hint">Select a passage, then type the construct and press <kbd>Enter</kbd>.</div>
    </div></div></div>
    <div class="pop" id="cdPop" hidden><input id="cdSearch" placeholder="Construct…" autocomplete="off"><div class="sugg" id="cdSugg"></div><div class="def" id="cdDef"></div></div>`;
}
const short = (q, n = 150) => q.length > n ? q.slice(0, n).replace(/\s+\S*$/, "") + " …" : q;

function codeSuggest(q) {
  const ql = q.toLowerCase().trim(), names = [...code.project.codebook.map(c => c.name), ...(code.state.custom || [])];
  const rank = n => { const l = n.toLowerCase(); return l.startsWith(ql) ? 0 : l.split(/[\s/-]+/).some(w => w.startsWith(ql)) ? 1 : 2; };
  const opts = names.filter(n => !ql || n.toLowerCase().includes(ql)).sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
  const isNew = n => !code.project.codebook.some(c => c.name === n);
  const items = opts.map(n => `<div data-name="${esc(n)}">${esc(n)}${isNew(n) ? ' <span class="who you">new</span>' : ""}</div>`);
  if (ql && !names.some(n => n.toLowerCase() === ql)) items.push(`<div data-name="${esc(q.trim())}">+ New construct: “${esc(q.trim())}”</div>`);
  $("#cdSugg").innerHTML = items.join("") || `<div class="agreed">Type a construct of the codebook, or a new one.</div>`;
  const first = $("#cdSugg div[data-name]"); if (first) first.classList.add("on");
  codeDef();
}
function codeDef() {
  const on = $("#cdSugg .on"), c = on && code.project.codebook.find(x => x.name === on.dataset.name);
  $("#cdDef").textContent = c ? c.definition : "";
}
function openPop(span, changeId = null) {
  code.pop = { span, changeId };
  const pop = $("#cdPop"), r = getSelection().rangeCount ? getSelection().getRangeAt(0).getBoundingClientRect() : $("#cdText").getBoundingClientRect();
  pop.hidden = false;
  pop.style.left = Math.max(8, Math.min(window.innerWidth - 340, r.left + window.scrollX)) + "px";
  pop.style.top = (r.bottom + window.scrollY + 6) + "px";
  const i = $("#cdSearch"); i.value = ""; codeSuggest(""); i.focus();
}
function closePop() { code.pop = null; const p = $("#cdPop"); if (p) p.hidden = true; }
function choose(name) {
  const d = code.cur(), s = docState(d.id), { span, changeId } = code.pop || {};
  if (!name || (!span && !changeId)) return closePop();
  if (!code.project.codebook.some(c => c.name === name) && !(code.state.custom ||= []).includes(name)) {
    code.state.custom.push(name);
    toast(`“${name}” is not in the codebook: it was added as a new construct. Please explain it in a comment (💬).`, 6000);
  }
  if (changeId) {
    const m = s.marks.find(x => x.id === changeId);
    m.construct = name; m.id = `${name}|${m.start}`;
    s.marks = s.marks.filter((x, i, a) => a.findIndex(y => y.id === x.id) === i);
  } else {
    const [start, end] = span, id = `${name}|${start}`, old = s.marks.find(x => x.id === id);
    if (old) { old.end = Math.max(old.end, end); old.quote = d.text.slice(old.start, old.end); }
    else s.marks.push({ id, construct: name, start, end, quote: d.text.slice(start, end), comment: "", at: new Date().toISOString() });
  }
  s.marks.sort((a, b) => a.start - b.start || a.construct.localeCompare(b.construct));
  closePop(); getSelection().removeAllRanges(); codeSave(); renderCode(); codeHeaderCount();
}
function codeHeaderCount() {
  const done = code.docs.filter(d => code.state.docs[d.id] && code.state.docs[d.id].done).length;
  const c = $("#cdCount"); if (c) c.textContent = `${done} of ${code.docs.length} done`;
  const bar = $("#hdr .bar div"); if (bar) bar.style.width = (code.docs.length ? 100 * done / code.docs.length : 0) + "%";
}
function codeGo(i) { if (i < 0 || i >= code.docs.length) return; code.state.cur = i; code.hover = null; closePop(); codeSave(); renderCode(); window.scrollTo(0, 0); }

function chooseCoder(slot, fromClick = false) {
  const p = code.project, c = p.coders.find(x => x.slot === slot);
  try { localStorage.setItem(whoKey(p), String(slot)); } catch (e) {}
  code.key = codeKey(p, slot);
  let st = null; try { st = JSON.parse(localStorage.getItem(code.key) || "null"); } catch (e) {}
  code.state = st || { slot, name: c.name, cur: 0, docs: {}, seenHelp: false };
  code.state.name = c.name;
  code.docs = docsForSlot(p, slot);
  reconcileTexts();
  if (code.state.cur >= code.docs.length) code.state.cur = 0;
  const dlg = $("#whoDlg"); if (dlg && dlg.open) dlg.close();
  codeHeader(); renderCode();
  if (fromClick) code.autosave.startFromClick();
  if (!code.state.seenHelp) { code.state.seenHelp = true; codeSave(); openCodeHelp(); }
}
// A text fixed in a newer project page: move that document's marks to where
// their quote is now, drop the ones that are gone, and reopen the document.
function reconcileTexts() {
  const byId = new Map(code.project.docs.map(d => [d.id, d]));
  let changed = 0, lost = 0;
  for (const [id, s] of Object.entries(code.state.docs)) {
    const d = byId.get(id);
    if (!d) continue;
    if (s.hash && s.hash !== d.hash) {
      changed++;
      s.marks = s.marks.flatMap(m => {
        const at = m.quote && locateQuote(d.text, m.quote);
        if (!at) { lost++; return []; }
        return [{ ...m, start: at[0], end: at[1], id: `${m.construct}|${at[0]}`, quote: d.text.slice(at[0], at[1]) }];
      });
      s.done = "";
    }
    s.hash = d.hash;
  }
  if (changed) {
    codeSave();
    toast(`${changed} document${changed === 1 ? "" : "s"} changed in this version of the project: the marks were moved to the new text` +
      (lost ? `, and ${lost} that could not be found were removed` : "") + ". Check them and mark them done again.", 9000);
  }
}

function askWho() {
  let dlg = $("#whoDlg");
  if (!dlg) { dlg = document.createElement("dialog"); dlg.id = "whoDlg"; dlg.style.width = "min(440px,92vw)"; document.body.append(dlg); }
  const last = +(localStorage.getItem(whoKey(code.project)) || 0);
  for (const c of code.project.coders) prefetchSaved(codeKey(code.project, c.slot));
  const order = [...code.project.coders].sort((a, b) => (b.slot === last) - (a.slot === last));
  const auto = typeof window.showSaveFilePicker === "function";
  dlg.innerHTML = `<div class="inner"><h2>${last ? "Welcome back" : "Who are you?"}</h2><p class="ex">Pick your name. You will see the documents assigned to you.${auto ? " Then choose where to keep your work: the page saves it to that file after every change." : ""}</p>
    <div class="whoBtns">${order.map(c => `<button data-slot="${c.slot}"${c.slot === last ? ' class="primary"' : ""}>${c.slot === last ? "Continue as " : ""}${esc(c.name)} <span class="ex">· documents ${c.from}–${c.to}</span></button>`).join("")}</div></div>`;
  dlg.onclick = e => { const b = e.target.closest("button[data-slot]"); if (b) chooseCoder(+b.dataset.slot, true); };
  dlg.showModal();
}
function openCodeHelp() {
  let dlg = $("#cdHelpDlg");
  if (!dlg) { dlg = document.createElement("dialog"); dlg.id = "cdHelpDlg"; document.body.append(dlg); }
  const cb = code.project.codebook;
  dlg.innerHTML = `<div class="inner"><h2>Instructions</h2>
    <ol><li>Read the document.</li><li><b>Select with the mouse</b> each passage that shows a construct of the codebook, type the construct and press <kbd>Enter</kbd>. A passage can have more than one construct, and a construct can be marked in more than one passage.</li>
    <li>If no construct of the codebook fits, type a new one: it is marked as <b>new</b>; explain it with 💬. Use ✎ to change a mark's construct, 💬 to comment on it, × to delete it.</li>
    <li>Click <b>Done, next document</b>. A document only counts once it is done, even if it has no marks.</li></ol>
    <p>Your work is kept in this browser. In Chrome or Edge, click <b>Auto-save to a file</b> once and choose where to keep it; the page then saves after every change. When you finish, send the file (or <b>Download my coding</b>) to the coordinator. Shortcuts: <kbd>←</kbd> <kbd>→</kbd> previous/next document.</p>
    <h3>Codebook (${cb.length} constructs)</h3><input class="cbsearch" id="cdCbSearch" placeholder="Search constructs…"><div id="cdCbList"></div></div>
    <div class="dlgfoot"><label>Continue from my coding file…<input type="file" id="cdLoadFile" accept=".csv,text/csv" hidden></label><span class="spacer"></span><button class="primary" id="cdHelpClose">Start</button></div>`;
  const list = q => { const ql = q.toLowerCase(); $("#cdCbList").innerHTML = cb.filter(c => !ql || (c.name + " " + c.definition).toLowerCase().includes(ql))
    .map(c => `<div class="cb"><b>${esc(c.name)}</b><div>${esc(c.definition)}</div>${c.examples ? `<div class="ex">${esc(c.examples)}</div>` : ""}</div>`).join(""); };
  list(""); dlg.querySelector("#cdCbSearch").oninput = e => list(e.target.value);
  dlg.querySelector("#cdHelpClose").onclick = () => dlg.close();
  dlg.querySelector("#cdLoadFile").onchange = async e => {
    const f = e.target.files[0]; e.target.value = ""; if (!f) return;
    try { loadCodingText(await readText(f)); dlg.close(); } catch (err) { toast("Could not load the file: " + err.message, 6000); }
  };
  dlg.showModal();
}

// The end: all documents done. Describe the constructs you added, then one
// download with everything the coordinator needs.
function usedCustom() {
  const known = new Set(code.project.codebook.map(c => c.name)), used = new Map();
  for (const d of code.docs) for (const m of (code.state.docs[d.id] || { marks: [] }).marks)
    if (!known.has(m.construct)) { const u = used.get(m.construct) || { marks: 0, docs: new Set(), quotes: [] }; u.marks++; u.docs.add(d.id); u.quotes.push(d.text.slice(m.start, m.end)); used.set(m.construct, u); }
  return used;
}
function finishFiles() {
  const used = usedCustom(), base = `${slug(code.state.name)}_${today()}`;
  code.state.custom = (code.state.custom || []).filter(n => used.has(n));
  const files = { [`coding_${base}.csv`]: coderStateToCSV(code.project, code.state) };
  if (used.size) files[`new_constructs_${base}.csv`] = toCSV([["construct", "description", "marks", "documents", "quotes"],
    ...[...used].map(([n, u]) => [n, (code.state.customDefs || {})[n] || "", u.marks, [...u.docs].join(" | "), u.quotes.join(" | ")])]);
  return { files, base };
}
function openFinish() {
  let dlg = $("#cdFinishDlg");
  if (!dlg) { dlg = document.createElement("dialog"); dlg.id = "cdFinishDlg"; dlg.style.width = "min(620px,92vw)"; document.body.append(dlg); }
  const used = usedCustom(), defs = code.state.customDefs ||= {}, n = code.docs.length;
  const one = !used.size, fname = one ? codingFileName() : `coding_${slug(code.state.name)}_${today()}.zip`;
  dlg.innerHTML = `<div class="inner"><h2>Done: ${n === 1 ? "your document" : `all ${n} documents`} ✓</h2>
    ${used.size ? `<p>You added ${used.size} construct${used.size === 1 ? "" : "s"} that ${used.size === 1 ? "is" : "are"} not in the codebook. Describe ${used.size === 1 ? "it" : "each one"} so the coordinator knows what you meant:</p>
      ${[...used].map(([nm, u]) => `<div class="cb"><b>${esc(nm)}</b> <span class="ex">· ${u.marks} mark${u.marks === 1 ? "" : "s"} in ${u.docs.size} document${u.docs.size === 1 ? "" : "s"}</span>
        <textarea data-name="${esc(nm)}" placeholder="What does this construct mean? When did you use it?">${esc(defs[nm] || "")}</textarea></div>`).join("")}` : `<p>You did not add constructs outside the codebook.</p>`}
    <p>Download your work and send <b>${esc(fname)}</b> to the coordinator${one ? "" : ": it holds your coding and a file with your new constructs"}.</p></div>
    <div class="dlgfoot"><button class="ghost" id="cdFinishClose">Keep reviewing</button><span class="spacer"></span><button class="primary" id="cdFinishDownload">Download my coding</button></div>`;
  dlg.oninput = e => { const t = e.target.closest("textarea[data-name]"); if (t) { defs[t.dataset.name] = t.value; codeSave(); } };
  dlg.querySelector("#cdFinishClose").onclick = () => dlg.close();
  dlg.querySelector("#cdFinishDownload").onclick = () => {
    const { files, base } = finishFiles();
    if (Object.keys(files).length === 1) downloadFile(Object.keys(files)[0], Object.values(files)[0]);
    else { const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([writeZip(files)], { type: "application/zip" })); a.download = `coding_${base}.zip`; document.body.append(a); a.click(); setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000); }
    toast(`Downloaded. Send ${Object.keys(files).length === 1 ? Object.keys(files)[0] : `coding_${base}.zip`} to the coordinator.`, 8000);
  };
  dlg.showModal();
}

// Continue from a coding file (auto-saved or downloaded) of the current coder.
function loadCodingText(text) {
  const r = parseCoderCSV(code.project, text);
  if (r.error) throw new Error(r.error);
  if (r.slot !== code.state.slot) throw new Error(`this file is ${r.name}'s, not ${code.state.name}'s`);
  for (const d of code.docs) if (r.state.docs[d.id]) r.state.docs[d.id].hash = d.hash;
  code.state.docs = r.state.docs;
  codeSave(); renderCode(); codeHeaderCount();
  toast(`Loaded ${Object.keys(r.state.docs).length} documents from the file` + (r.skipped.length ? ` (${r.skipped.length} skipped: their text changed)` : "") + ".", 5000);
}

function codeExport(kind) {
  const { codings, finished } = parseCoderCSV(code.project, coderStateToCSV(code.project, code.state));
  const names = { [code.state.slot]: code.state.name }, base = `coding_${slug(code.state.name)}_${today()}`;
  if (kind === "long") downloadFile(base + "_marks.csv", exportLong(code.project, codings, { names }));
  if (kind === "matrix") downloadFile(base + "_matrix.csv", exportMatrix(code.project, codings, { [code.state.slot]: finished }, { names }));
  if (kind === "json") downloadFile(base + ".json", exportJSON({ project: code.project.name, projectId: code.project.projectId, coder: code.state.name, slot: code.state.slot, codings, finished }), "application/json");
}

function bindCode() {
  const sec = $("#tab-code");
  sec.addEventListener("mouseup", e => {
    if (!e.target.closest("#cdText")) return;
    const d = code.cur(), off = selectionOffsets($("#cdText")), span = off && trimSpan(d.text, off[0], off[1]);
    if (span) openPop(span);
  });
  sec.addEventListener("input", e => {
    const t = e.target, d = code.cur();
    if (t.id === "cdSearch") codeSuggest(t.value);
    else if (t.id === "cdNote") { docState(d.id).note = t.value; pruneDoc(d.id); codeSave(); }
    else if (t.classList.contains("cm")) { const m = docState(d.id).marks.find(x => x.id === t.dataset.id); if (m) { m.comment = t.value; codeSave(); } }
  });
  sec.addEventListener("keydown", e => {
    if (e.target.id !== "cdSearch") return;
    const items = [...document.querySelectorAll("#cdSugg div[data-name]")], i = items.findIndex(x => x.classList.contains("on"));
    if (e.key === "Enter") { e.preventDefault(); if (items[Math.max(0, i)]) choose(items[Math.max(0, i)].dataset.name); }
    else if (e.key === "Escape") closePop();
    else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault(); if (!items.length) return;
      items.forEach(x => x.classList.remove("on")); const j = (i + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length;
      items[j].classList.add("on"); items[j].scrollIntoView({ block: "nearest" }); codeDef();
    }
  });
  sec.addEventListener("click", e => {
    const t = e.target, d = code.cur();
    const sug = t.closest("#cdSugg div[data-name]"); if (sug) return choose(sug.dataset.name);
    if (code.pop && !t.closest("#cdPop") && !t.closest("#cdText")) closePop();
    const li = t.closest("#cdList [data-i]"); if (li) return codeGo(+li.dataset.i);
    if (t.id === "cdFilter") { code.filter = t.checked; return renderCode(); }
    if (t.id === "cdPrev") return codeGo(code.state.cur - 1);
    if (t.id === "cdNext") return codeGo(code.state.cur + 1);
    if (t.id === "cdDone") {
      const s = docState(d.id);
      if (s.done) { s.done = ""; pruneDoc(d.id); codeSave(); renderCode(); codeHeaderCount(); return; }
      s.done = new Date().toISOString(); codeSave(); codeHeaderCount();
      const n = code.docs.length, next = [...Array(n).keys()].map(k => (code.state.cur + 1 + k) % n).find(k => !(code.state.docs[code.docs[k].id] || {}).done);
      if (next == null) { renderCode(); openFinish(); }
      else codeGo(next);
      return;
    }
    const row = t.closest("#cdMarks .row"), act = t.closest("button[data-act]");
    if (row && act) {
      const s = docState(d.id), id = row.dataset.id;
      if (act.dataset.act === "del") { s.marks = s.marks.filter(m => m.id !== id); pruneDoc(d.id); code.hover = null; codeSave(); renderCode(); }
      if (act.dataset.act === "comment") { code.commentOpen = id; renderCode(); const ta = $(`#cdMarks textarea[data-id="${CSS.escape(id)}"]`); if (ta) ta.focus(); }
      if (act.dataset.act === "change") openPop(null, id);
    }
  });
  sec.addEventListener("mouseover", e => {
    const row = e.target.closest("#cdMarks .row"), id = row ? row.dataset.id : null;
    if (id === code.hover) return;
    code.hover = id; const d = code.cur(), s = code.state.docs[d.id];
    if (d && s) $("#cdText").innerHTML = renderMarkedText(d.text, s.marks, id);
  });
  $("#hdr").addEventListener("click", e => {
    if (app.tab !== "code") return;
    if (e.target.id === "cdDownload") downloadFile(codingFileName(), coderStateToCSV(code.project, code.state));
    if (e.target.id === "cdHelp") openCodeHelp();
    if (e.target.closest("#cdWho")) askWho();
  });
  $("#hdr").addEventListener("change", e => { if (e.target.id === "cdExport" && e.target.value) { codeExport(e.target.value); e.target.value = ""; } });
  document.addEventListener("keydown", e => {
    if (app.tab !== "code" || !code.state || /INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName) || document.querySelector("dialog[open]")) return;
    if (e.key === "ArrowLeft") codeGo(code.state.cur - 1);
    if (e.key === "ArrowRight") codeGo(code.state.cur + 1);
  });
}

TABS.code = {
  show() {
    const sec = $("#tab-code");
    if (!app.project) { sec.innerHTML = `<div class="wrap"><p>Open a project page (the .html file the coordinator sent you), or set one up in the Project tab.</p></div>`; return; }
    if (!this.bound) { bindCode(); this.bound = true; }
    if (code.project !== app.project) { code.project = app.project; code.state = null; }
    if (code.state) { codeHeader(); renderCode(); return; }
    sec.innerHTML = ""; askWho();   // always one click on opening: it lets the page start or resume auto-save
  },
};
