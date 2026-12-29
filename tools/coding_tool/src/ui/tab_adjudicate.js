// Adjudicate tab: load the coders' files, see their agreement, and decide
// passage by passage. The adjudication view is ported from an earlier
// adjudication page; it lives in one closure because its names (state,
// render, go…) would collide with the other tabs in the shared module scope.

const adj = (() => {
  let P = null, key = "", filesKey = "", autosave = null, canSave = true;
  let entries = [];   // loaded coder files: { fileName, slot, name, codings, finished:Set, skipped, unknownConstructs, external } or { fileName, error }
  let POSTS = [], BYID = {}, CASES = {}, CNAMES = [], LET = {}, TOTAL = 0, CB = [], CBBY = {}, AGR = null;
  let state = null, view = "data", bound = false;
  let openInfo = null, showComment = false, markFor = null, hovered = null, sel = 0, afterName = null;

  // ---------- loading ----------
  const freshState = () => ({ name: "", mode: "post", cur: 0, ccur: 0, posts: {}, custom: [], seenHelp: false, reviewSingle: false });
  function open(project) {
    P = project; key = `ct-${P.projectId}-adj`; filesKey = key + "-files";
    prefetchSaved(key);
    CB = P.codebook; CBBY = Object.fromEntries(CB.map(c => [c.name, c]));
    state = freshState(); canSave = true;
    try { Object.assign(state, JSON.parse(localStorage.getItem(key) || "{}")); } catch (e) { canSave = false; }
    entries = [];
    try { entries = (JSON.parse(localStorage.getItem(filesKey) || "[]")).map(e => ({ ...e, finished: new Set(e.finished) })); } catch (e) {}
    view = entries.some(e => !e.error) && Object.keys(state.posts).length ? "adjudicate" : "data";
    rebuild();
  }
  function saveFiles() {
    try { localStorage.setItem(filesKey, JSON.stringify(entries.filter(e => !e.error).map(e => ({ ...e, finished: [...e.finished] })))); }
    catch (e) { toast("The coders' files are too large to keep in this browser: add them again after reloading.", 6000); }
  }
  const save = () => {
    if (canSave) try { localStorage.setItem(key, JSON.stringify(state)); } catch (e) { canSave = false; $("#warn").hidden = false; }
    if (autosave) autosave.schedule();
  };
  function addEntry(entry) {
    if (!entry.error) {
      const old = entries.findIndex(e => !e.error && e.slot === entry.slot);
      if (old >= 0) { toast(`Replaced the earlier file of Coder ${entry.slot} (${entries[old].name}).`); entries.splice(old, 1); }
    }
    entries.push(entry);
    entries.sort((a, b) => (a.error ? 1 : 0) - (b.error ? 1 : 0) || (a.slot || 0) - (b.slot || 0));
    saveFiles(); rebuild();
  }
  async function loadFiles(files) {
    for (const f of files) {
      let text = "";
      if (/\.zip$/i.test(f.name)) {   // the Code tab's final download: the coding CSV is inside
        try {
          const z = await readZip(await readBuffer(f)), name = [...z.keys()].find(n => /(^|\/)coding_[^/]*\.csv$/i.test(n));
          text = name ? new TextDecoder().decode(z.get(name)) : "";
        } catch (e) {}
      } else text = await readText(f);
      const r = parseCoderCSV(P, text);
      addEntry(r.error ? { fileName: f.name, error: r.error } : { fileName: f.name, slot: r.slot, name: r.name, codings: r.codings, finished: r.finished, skipped: r.skipped, unknownConstructs: r.unknownConstructs, newConstructs: r.newConstructs });
    }
    render();
  }

  function rebuild() {
    const ok = entries.filter(e => !e.error);
    LET = Object.fromEntries(ok.map((e, i) => [e.slot, String.fromCharCode(65 + i)]));
    const codingsBySlot = Object.fromEntries(ok.map(e => [e.slot, e.codings])), finishedBySlot = Object.fromEntries(ok.map(e => [e.slot, e.finished]));
    const all = ok.flatMap(e => e.codings);
    POSTS = [];
    for (const d of P.docs) {
      const eligible = ok.filter(e => e.finished.has(d.id)).map(e => e.slot);
      if (!eligible.length) continue;
      const ps = buildPassages(d, all, eligible).map(x => ({ ...x, name: x.construct, letters: x.by.map(s => LET[s]).join("") }));
      POSTS.push({ id: d.id, n: d.n, text: d.text, ctx: d.ctx, eligible, codes: ps.filter(x => x.status === "disagreement"), agreed: ps.filter(x => x.status === "agreed"), single: ps.filter(x => x.status === "single") });
    }
    BYID = Object.fromEntries(POSTS.map(p => [p.id, p]));
    CASES = {};
    for (const p of POSTS) for (const c of [...p.codes, ...p.agreed, ...(state.reviewSingle ? p.single : [])]) (CASES[c.name] ||= []).push({ post: p, code: c });
    CNAMES = Object.keys(CASES).sort((a, b) => a.localeCompare(b));
    TOTAL = POSTS.reduce((n, p) => n + p.codes.length + (state.reviewSingle ? p.single.length : 0), 0);
    if (state.cur >= POSTS.length) state.cur = 0;
    if (state.ccur >= CNAMES.length) state.ccur = 0;
    AGR = ok.length ? agreementTable(P, codingsBySlot, finishedBySlot) : null;
    return reconcileDecisions();
  }
  // Decisions are keyed by passage id (construct|start). When coder files
  // change, a passage can merge differently: drop decisions that no longer
  // match and reopen done documents whose passages to decide changed.
  function reconcileDecisions() {
    let reopened = 0;
    for (const p of POSTS) {
      const s = state.posts[p.id]; if (!s) continue;
      const all = new Set([...p.codes, ...p.agreed, ...p.single].map(c => c.id)), toDecide = [...p.codes, ...(state.reviewSingle ? p.single : [])].map(c => c.id);
      const stale = (s.off || []).some(id => !all.has(id)) || (s.rev || []).some(id => !all.has(id)) || (s.done && s.ids && toDecide.some(id => !s.ids.includes(id)));
      s.off = (s.off || []).filter(id => all.has(id)); s.rev = (s.rev || []).filter(id => all.has(id));
      if (stale && s.done) { s.done = ""; reopened++; }
    }
    if (reopened) { save(); toast(`${reopened} document${reopened === 1 ? "" : "s"} reopened: the coders' files changed their passages. Check ${reopened === 1 ? "it" : "them"} again.`, 8000); }
    return reopened;
  }

  // ---------- state helpers ----------
  const ps = p => { const s = state.posts[p.id] || (state.posts[p.id] = {}); s.off ||= []; s.add ||= []; s.rev ||= []; s.note ||= ""; s.done ||= ""; s.ex ||= {}; return s; };
  const isDone = p => !!(state.posts[p.id] && state.posts[p.id].done);
  const reviewable = c => c.status === "disagreement" || (c.status === "single" && state.reviewSingle);
  const decided = (p, id) => { const c = codeOf(p, id); return isDone(p) || ps(p).rev.includes(id) || !c || !reviewable(c); };
  const present = (p, id) => !ps(p).off.includes(id);
  const codeOf = (p, id) => p.codes.find(c => c.id === id) || p.agreed.find(c => c.id === id) || p.single.find(c => c.id === id);
  const allNames = () => [...CB.map(c => c.name), ...state.custom];
  const tagOf = c => c.status === "agreed" ? "All" : c.letters.split("").join(" + ");
  const tagCls = c => c.status === "agreed" ? "AB" : c.status === "single" ? "B" : "A";
  const short = (q, n = 150) => q.length > n ? q.slice(0, n).replace(/\s+\S*$/, "") + " …" : q;

  // ---------- data view ----------
  const who = e => `Coder ${LET[e.slot]}` + (state.showNames ? ` = ${e.name} (Coder ${e.slot} in the project)` : "");
  const fmt = (x, d = 2) => x == null ? "—" : x.toFixed(d);
  const methodLabel = m => ({ cohen: "Cohen's kappa", fleiss: "Fleiss' kappa", "pairwise-cohen-mean": "mean of pairwise Cohen's kappa" }[m]);
  function dataHTML() {
    const ok = entries.filter(e => !e.error), warn = [];
    for (const e of ok) {
      const assigned = docsForSlot(P, e.slot), notDone = assigned.filter(d => !e.finished.has(d.id)).length;
      if (!e.external && notDone) warn.push(`${who(e)}: ${notDone} of ${assigned.length} assigned documents not done; they are left out until done.`);
      if (e.unknownConstructs.length) warn.push(`${who(e)} used constructs that are not in the codebook: ${e.unknownConstructs.join(", ")}.`);
    }
    const missing = P.coders.filter(c => !ok.some(e => e.slot === c.slot)).map(c => state.showNames ? `${c.name} (Coder ${c.slot} in the project)` : `Coder ${c.slot} of the project`);
    const agr = AGR && AGR.sharedDocs ? `<p class="ex">${AGR.sharedDocs} documents coded by 2 or more coders · ${methodLabel(AGR.method)}, per document and construct (a coder scores 1 if they marked the construct at least once).</p>
      <table class="mini"><thead><tr><th>Construct</th><th>n</th><th>Prevalence</th><th>% agreement</th><th>PABAK</th><th>Kappa</th></tr></thead><tbody>
      ${[AGR.overall, ...AGR.rows].map((r, i) => `<tr${i ? "" : ' style="font-weight:600"'}><td>${esc(r.construct)}</td><td>${r.n}</td><td>${fmt(r.prevalence)}</td><td>${r.po == null ? "—" : (100 * r.po).toFixed(1)}</td><td>${fmt(r.pabak)}</td><td>${fmt(r.kappa)}</td></tr>`).join("")}
      </tbody></table><p><button id="adjAgrCsv">Download this table (CSV)</button></p>`
      : AGR ? `<p class="ex">0 documents coded by 2 or more coders yet: agreement needs overlapping ranges, done by both coders.</p>` : `<p class="ex">Add the coders' files first.</p>`;
    const nDis = POSTS.reduce((n, p) => n + p.codes.length, 0), nSingle = POSTS.reduce((n, p) => n + p.single.length, 0);
    return `<div class="wrap" style="max-width:1100px">
    <div class="card"><h3>1 · Coders' files</h3>
      <p class="ex">Add the CSV each coder downloaded (or auto-saved) from the Code tab. A newer file of the same coder replaces the older one.</p>
      <label class="filebtn">Add coding files (.csv)…<input type="file" id="adjFiles" multiple accept=".csv,.zip,text/csv,application/zip" hidden></label>
      <button id="adjExternal">Import codings made outside this tool…</button>
      ${ok.length ? `<p><button class="ghost" id="adjShowNames">${state.showNames ? "Hide" : "Show"} the coders' names</button> <span class="ex">Names stay hidden while you adjudicate; exports carry them.</span></p>` : ""}
      <ul id="adjFileList" class="filelist">${entries.map(e => e.error ? `<li class="bad">${esc(e.fileName)}: ${esc(e.error)}</li>`
        : `<li>${esc(who(e))}${e.external ? " · imported" : ""}: ${e.external ? `${e.finished.size} docs` : `${docsForSlot(P, e.slot).length} docs, ${e.finished.size} done`}${e.unlocated ? ` · ${e.unlocated} quote${e.unlocated === 1 ? "" : "s"} not found in the text` : ""}${e.unknownDocs && e.unknownDocs.length ? ` · ${e.unknownDocs.length} unknown documents: ${esc(e.unknownDocs.slice(0, 8).join(", "))}` : ""}${e.skipped.length ? ` · ${e.skipped.length} skipped: ${esc([...new Set(e.skipped.map(s => s.reason))].join(", "))} (${esc(e.skipped.map(s => s.docId).slice(0, 8).join(", "))}${e.skipped.length > 8 ? "…" : ""})` : ""}
          <button class="ghost" data-remove="${e.slot}" title="Remove">×</button></li>`).join("")}</ul>
      ${missing.length && ok.length ? `<p class="ex">Not loaded yet: ${esc(missing.join(", "))}.</p>` : ""}
      ${warn.length ? `<ul class="errs">${warn.map(w => `<li>${esc(w)}</li>`).join("")}</ul>` : ""}
    </div>
    <div class="card" id="adjAgreement"><h3>2 · Agreement</h3>${agr}</div>
    <div class="card"><h3>3 · Adjudicate</h3>
      <p class="ex">${POSTS.length} documents · ${nDis} passages marked by some coders but not all (to decide) · ${POSTS.reduce((n, p) => n + p.agreed.length, 0)} marked by all · ${nSingle} in documents only one coder saw (accepted as they are unless you review them).</p>
      <label><input type="checkbox" id="adjReviewSingle"${state.reviewSingle ? " checked" : ""}> Also review documents seen by only one coder</label>
      <p><button class="primary" id="adjStart"${POSTS.length ? "" : " disabled"}>${Object.keys(state.posts).length ? "Continue adjudicating" : "Start adjudicating"}</button>
      <label class="filebtn" for="adjSheetFile">Continue from an exported adjudication sheet…</label></p>
    </div></div>`;
  }

  // ---------- adjudication view (ported) ----------
  function textHTML(p, code) {
    const R = [];
    if (code && code.spans) code.spans.forEach(([s, e]) => R.push({ s, e, cls: "Y" }));
    else if (code && code.start != null) R.push({ s: code.start, e: code.end, cls: tagCls(code) });
    const cuts = [...new Set([0, p.text.length, ...R.flatMap(r => [r.s, r.e])])].sort((a, b) => a - b);
    let h = "";
    for (let j = 0; j < cuts.length - 1; j++) {
      const a = cuts[j], b = cuts[j + 1], seg = esc(p.text.slice(a, b)), on = R.filter(r => r.s <= a && r.e >= b);
      h += on.length ? `<mark class="${on[0].cls}">${seg}</mark>` : seg;
    }
    return h;
  }
  const addedCode = name => ({ spans: ps(POSTS[state.cur]).ex[name] || [] });
  function showText(code) {
    const t = $("#adjText"); if (!t) return;
    if (markFor) code = addedCode(markFor);
    t.classList.toggle("marking", !!markFor);
    t.innerHTML = textHTML(POSTS[state.cur], code);
    const m = t.querySelector("mark"); if (m) m.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }
  function defHTML(name) {
    const c = CBBY[name];
    if (!c) {
      const said = entries.filter(e => !e.error).flatMap(e => (e.newConstructs || []).filter(x => x.name === name && x.description).map(x => `<li><span class="who A">${LET[e.slot]}</span> ${esc(x.description)}</li>`));
      return `<p class="ex">New construct (not in the codebook).</p>${said.length ? `<div>Described by the coders:</div><ul>${said.join("")}</ul>` : ""}`;
    }
    return (c.definition ? `<p>${esc(c.definition)}</p>` : `<p class="ex">No definition in the codebook.</p>`) + (c.examples ? `<p class="ex">Examples: ${esc(c.examples)}</p>` : "");
  }
  function rowHTML(p, name, who, i, code) {
    const s = ps(p), k = code ? code.id : name, on = who === "you" || present(p, k);
    const tag = code ? `<span class="who ${tagCls(code)}">${tagOf(code)}</span>` : `<span class="who you">${CBBY[name] ? "added" : "new"}</span>`;
    let det = "";
    if (openInfo === k) {
      const ex = code ? Object.entries(code.excerpts).map(([slot, l]) => l.map(e => `<li><span class="who A">${LET[slot]}</span> ${esc(e)}</li>`).join("")).join("") : "";
      det = `<div class="detail">${defHTML(name)}${ex ? `<div>Marked text:</div><ul>${ex}</ul>` : ""}</div>`;
    }
    let marks = "";
    if (who === "you") {
      const ex = s.ex[name] || [];
      marks = `<div class="marks" data-name="${esc(name)}">${ex.map(([a, b], j) => `<div class="m"><span>“${esc(short(p.text.slice(a, b)))}”</span><button data-unmark="${j}" title="Remove">×</button></div>`).join("")}
        ${markFor === name ? `<div class="prompt">Select the text in the document that shows it.</div><button class="mk" data-stopmark="1">Finish marking</button>`
          : `${ex.length ? "" : `<div class="prompt need">No text marked yet.</div>`}<button class="mk" data-mark="${esc(name)}">+ Mark text</button>`}</div>`;
    }
    const kind = code ? (code.status === "agreed" ? "agr" : code.status === "single" && !state.reviewSingle ? "agr" : "dis") : "";
    const q = code ? `<span class="q">“${esc(short(code.quote))}”</span>` : "";
    return `<div class="row ${kind} ${on ? "" : "off"} ${openInfo === k ? "open" : ""}" data-name="${esc(name)}" data-id="${esc(k)}" data-who="${code ? "coder" : "you"}">
      <input type="checkbox" id="adjr${who}${i}" ${on ? "checked" : ""}><label for="adjr${who}${i}">${esc(name)}${q}</label>${tag}
      <button class="info" title="Definition and marked text">ⓘ</button></div>${det}${marks}`;
  }
  function panelHTML() {
    const p = POSTS[state.cur], s = ps(p), n = p.eligible.length;
    const ctx = Object.entries(p.ctx || {}).filter(([, v]) => v);
    return `${ctx.length ? `<div class="ctx">${ctx.map(([k, v]) => `<span><b>${esc(k)}:</b> ${esc(v)}</span>`).join("")}</div>` : ""}
      <div class="ex" style="font-size:13px;margin-bottom:6px">Coded by ${p.eligible.map(x => "Coder " + LET[x]).join(", ")}</div>
      ${n > 1 ? `<h3 class="dish">Disagreements: passages not marked by all coders (${p.codes.length})</h3>
      ${p.codes.map((c, i) => rowHTML(p, c.name, "d", i, c)).join("") || `<div class="empty">None</div>`}
      <h3>Agreed: passages marked by all coders (${p.agreed.length}) <span class="opt">· review optional</span></h3>
      ${p.agreed.map((c, i) => rowHTML(p, c.name, "g", i, c)).join("") || `<div class="empty">None</div>`}`
      : `<h3${state.reviewSingle ? ' class="dish"' : ""}>Seen by one coder (${p.single.length}) <span class="opt">· ${state.reviewSingle ? "to review" : "accepted · review optional"}</span></h3>
      ${p.single.map((c, i) => rowHTML(p, c.name, "s", i, c)).join("") || `<div class="empty">None</div>`}`}
      ${s.add.length ? `<h3>Added by you</h3>` + s.add.map((nm, i) => rowHTML(p, nm, "you", i)).join("") : ""}
      <div class="add"><input id="adjAdd" placeholder="+ Add a construct or a passage the coders missed" autocomplete="off"><div class="sugg" id="adjSugg" hidden></div></div>
      ${s.note || showComment ? `<textarea id="adjNote" placeholder="Comment (optional)">${esc(s.note)}</textarea>` : `<div class="commentlink"><a href="#" id="adjAddComment">Add a comment</a></div>`}
      <button class="primary done" id="adjDone">${isDone(p) ? "Save and go to next document" : "Done, next document"}</button>
      <div class="hint">or press <kbd>Enter</kbd></div>`;
  }
  const renderPanel = () => { $("#adjPanel").innerHTML = panelHTML(); };
  function caseHTML(c) {
    const p = c.post, d = decided(p, c.code.id), yes = present(p, c.code.id), agr = !reviewable(c.code);
    return `<div class="case ${agr ? "agr" : ""} ${d ? (yes ? "yes" : "no") : ""}" data-post="${esc(p.id)}" data-eid="${esc(c.code.id)}">
      <div class="head"><a href="#" data-open="${esc(p.id)}">${esc(p.id)}</a><span class="who ${tagCls(c.code)}">${tagOf(c.code)}</span><span class="spacer"></span>
      <div class="yn"><button class="yes ${d && yes ? "sel" : ""}" data-yn="1">Present</button><button class="no ${d && !yes ? "sel" : ""}" data-yn="0">Not present</button></div></div>
      <blockquote>“${esc(c.code.quote)}”</blockquote>
      <details><summary>Show full document</summary><div class="text">${textHTML(p, c.code)}</div></details></div>`;
  }
  function header() {
    if (view === "data") { $("#hdr").innerHTML = ""; return; }
    $("#hdr").innerHTML = `<div class="progress"><div class="bar"><div id="adjBar"></div></div><span id="adjCount"></span></div>
      <span id="adjAsStatus" class="autosave" hidden></span><button id="adjAutosave" hidden></button>
      <button class="ghost" id="adjBack" title="Coders' files and agreement">‹ Coders</button><button class="ghost" id="adjHelp">Instructions</button>
      <select id="adjFinal"><option value="">Final codes…</option><option value="long">Passages, one row each (CSV)</option><option value="matrix">Document × construct 0/1 (CSV)</option><option value="json">JSON</option></select>
      <button class="primary" id="adjExport">Export adjudication</button>`;
    if (autosave) autosave.dispose();
    autosave = makeAutosave({ key, suggestedName: fileName, build: buildSheet, statusEl: $("#adjAsStatus"), button: $("#adjAutosave"), beforePick: withName,
      load: text => importSheetText(text) });
    autosave.init();
  }
  function render() {
    const body = $("#adjBody"); if (!body) return;
    if (view !== "data" && !POSTS.length) { view = "data"; header(); }
    if (view === "data") { body.innerHTML = dataHTML(); return; }
    const nd = POSTS.reduce((n, p) => n + [...p.codes, ...(state.reviewSingle ? p.single : [])].filter(c => decided(p, c.id)).length, 0);
    $("#adjBar").style.width = (TOTAL ? 100 * nd / TOTAL : 100) + "%";
    $("#adjCount").textContent = `${nd} of ${TOTAL} decided · ${POSTS.filter(isDone).length}/${POSTS.length} docs done`;
    const nav = (title, done, options) => `<div class="postnav"><button id="adjPrev" title="Previous (←)">‹</button><h2>${esc(title)}</h2><button id="adjNext" title="Next (→)">›</button>
      <span class="badge"${done ? "" : " hidden"}>Done</span><span class="spacer"></span>
      <div class="seg" id="adjMode"><button data-mode="post" class="${state.mode === "post" ? "on" : ""}">By document</button><button data-mode="construct" class="${state.mode === "construct" ? "on" : ""}">By construct</button></div>
      <select id="adjJump" aria-label="Go to">${options}</select></div>`;
    if (state.mode === "post" || !CNAMES.length) {
      const p = POSTS[state.cur];
      body.innerHTML = `<div class="wrap">${nav(`${p.id} · ${state.cur + 1} of ${POSTS.length}`, isDone(p), POSTS.map((q, i) => `<option value="${i}" ${i === state.cur ? "selected" : ""}>${isDone(q) ? "✓ " : ""}${esc(q.id)}</option>`).join(""))}
        <div class="grid"><div class="text" id="adjText"></div><div class="panel" id="adjPanel">${panelHTML()}</div></div></div>`;
      showText(null);
    } else {
      const name = CNAMES[state.ccur], list = CASES[name], dis = list.filter(c => reviewable(c.code)), agr = list.filter(c => !reviewable(c.code));
      const left = dis.filter(c => !decided(c.post, c.code.id)).length;
      body.innerHTML = `<div class="wrap">${nav(name, left === 0, CNAMES.map((n, i) => { const l = CASES[n].filter(c => reviewable(c.code)), d = l.filter(c => decided(c.post, c.code.id)).length;
          return `<option value="${i}" ${i === state.ccur ? "selected" : ""}>${d === l.length ? "✓ " : ""}${esc(n)} (${l.length ? `${d}/${l.length}` : "agreed only"})</option>`; }).join(""))}
        <div class="defbox">${defHTML(name)}<div class="ex">${dis.length} passages to decide (${left} left); ${agr.length} marked by all coders.</div></div>
        <div class="sechead" style="color:#b45309">To decide (${dis.length})</div>${dis.map(caseHTML).join("") || `<div class="empty">None</div>`}
        <div class="sechead">Agreed (${agr.length}) · review optional</div>${agr.map(caseHTML).join("") || `<div class="empty">None</div>`}</div>`;
    }
    save();
  }
  function go(i) {
    const n = state.mode === "post" ? POSTS.length : CNAMES.length;
    if (i < 0 || i >= n) { toast(i < 0 ? "This is the first one." : "This is the last one."); return; }
    if (state.mode === "post") state.cur = i; else state.ccur = i;
    openInfo = null; showComment = false; markFor = null; render(); window.scrollTo(0, 0);
  }
  function markDone() {
    const p = POSTS[state.cur], missing = ps(p).add.filter(n => !(ps(p).ex[n] || []).length);
    if (missing.length) { markFor = missing[0]; renderPanel(); showText(null); toast(`Mark the text that shows “${missing[0]}”: select it in the document.`); return; }
    ps(p).done = new Date().toISOString();
    ps(p).ids = [...p.codes, ...(state.reviewSingle ? p.single : [])].map(c => c.id);
    const next = POSTS.findIndex((q, i) => i > state.cur && !isDone(q)), any = POSTS.findIndex(q => !isDone(q));
    if (next >= 0) go(next);
    else if (any >= 0) { toast("Done. Going to the first document still pending."); go(any); }
    else { render(); toast("All documents are done. Export the adjudication and the final codes."); }
  }
  function suggest(q) {
    const p = POSTS[state.cur], listed = new Set(ps(p).add), coded = new Set([...p.codes, ...p.agreed, ...p.single].map(c => c.name)), ql = q.toLowerCase().trim();
    const opts = allNames().filter(n => !listed.has(n) && (!ql || n.toLowerCase().includes(ql)))
      .map(n => `<div data-name="${esc(n)}">${esc(n)}${CBBY[n] ? "" : ` <span class="who you">new</span>`}${coded.has(n) ? ` <span class="ex">(add another passage)</span>` : ""}</div>`);
    if (ql && !allNames().some(n => n.toLowerCase() === ql)) opts.push(`<div data-name="${esc(q.trim())}">+ New construct: “${esc(q.trim())}”</div>`);
    const box = $("#adjSugg"); box.innerHTML = opts.join("") || `<div class="agreed">No match</div>`; box.hidden = false;
    sel = 0; const first = box.querySelector("div[data-name]"); if (first) first.classList.add("on");
  }
  function addConstruct(name) {
    name = name.trim(); if (!name) return;
    const isNew = !CBBY[name];
    if (!allNames().includes(name)) state.custom.push(name);
    const s = ps(POSTS[state.cur]); if (!s.add.includes(name)) s.add.push(name);
    if (isNew) showComment = true;
    markFor = name; $("#adjSugg").hidden = true; document.activeElement.blur();
    renderPanel(); showText(null); save();
    toast(`Added “${name}”. Now select the text in the document that shows it.` + (isNew ? " Please explain the new construct in a comment." : ""));
  }

  // ---------- export / import ----------
  const COLS = ["doc_id", "construct", "quote", "entry", "marked_by", "final", "decided", "doc_done", "marked_text", "comment", "adjudicator", "decided_at"];
  function buildSheet() {
    const rows = [COLS];
    for (const p of POSTS) {
      const s = ps(p);
      rows.push([p.id, "", "", "", "document", "", "", s.done ? "yes" : "no", "", s.note, state.name, s.done]);
      [...p.codes, ...p.agreed, ...p.single].sort((a, b) => (a.start ?? 1e15) - (b.start ?? 1e15) || a.name.localeCompare(b.name)).forEach(c => rows.push([p.id, c.name, c.quote, c.id,
        c.status === "agreed" ? "All coders" : c.letters.split("").map(l => "Coder " + l).join(", "), present(p, c.id) ? 1 : 0, decided(p, c.id) ? "yes" : "no", s.done ? "yes" : "no", "", s.note, state.name, s.done]));
      s.add.forEach(n => rows.push([p.id, n, "", "added:" + (s.ex[n] || []).map(([a, b]) => `${a}-${b}`).join(";"), CBBY[n] ? "added" : "new construct", 1, "yes", s.done ? "yes" : "no",
        (s.ex[n] || []).map(([a, b]) => p.text.slice(a, b)).join(" | "), s.note, state.name, s.done]));
    }
    return toCSV(rows);
  }
  const fileName = () => `adjudication_${slug(state.name)}_${today()}.csv`;
  function exportSheet() { downloadFile(fileName(), buildSheet()); toast("Exported."); }
  function finalRows() {
    const byDoc = Object.fromEntries(POSTS.map(p => [p.id, [...p.codes, ...p.agreed, ...p.single]]));
    return consensus(P, byDoc, { posts: state.posts, reviewSingle: state.reviewSingle });
  }
  function exportFinal(kind) {
    const rows = finalRows(), base = `final_codes_${slug(P.name)}_${today()}`;
    if (kind === "long") downloadFile(base + ".csv", exportConsensusLong(P, rows));
    if (kind === "matrix") downloadFile(base + "_matrix.csv", exportConsensusMatrix(P, rows, POSTS.map(p => p.id)));
    if (kind === "json") downloadFile(base + ".json", exportJSON({ project: P.name, projectId: P.projectId, adjudicator: state.name, coders: entries.filter(e => !e.error).map(e => ({ slot: e.slot, name: e.name, shownAs: "Coder " + LET[e.slot] })), codes: rows }), "application/json");
  }
  function exportAgreement() {
    const r = [AGR.overall, ...AGR.rows];
    downloadFile(`agreement_${slug(P.name)}_${today()}.csv`, toCSV([["construct", "method", "n", "prevalence", "percent_agreement", "pabak", "kappa"],
      ...r.map(x => [x.construct, x.method, x.n, x.prevalence ?? "", x.po ?? "", x.pabak ?? "", x.kappa ?? ""])]));
  }
  const importSheet = async file => { try { importSheetText(await readText(file)); } catch (e) { toast(e.message, 6000); } };
  function importSheetText(text) {
    const rows = rowsToObjects(parseCSV(text));
    if (!rows.length || !COLS.every(c => c in rows[0])) throw new Error("This file is not an adjudication sheet of this tool.");
    if (!POSTS.length) throw new Error("Add the coders' files first, then continue from the sheet.");
    const fresh = {}; let unknown = 0;
    for (const r of rows) {
      const p = BYID[r.doc_id]; if (!p) { if (r.doc_id) unknown++; continue; }
      const s = fresh[p.id] ||= { off: [], add: [], rev: [], ex: {}, ids: [], note: r.comment || "", done: r.doc_done === "yes" ? r.decided_at : "" };
      if (r.marked_by === "document") continue;
      s.ids.push(r.entry);
      if (r.marked_by === "added" || r.marked_by === "new construct") {
        s.add.push(r.construct); if (!allNames().includes(r.construct)) state.custom.push(r.construct);
        s.ex[r.construct] = r.entry.replace(/^added:/, "").split(";").filter(Boolean).map(x => x.split("-").map(Number));
      } else { if (r.final === "0") s.off.push(r.entry); if (r.decided === "yes" && codeOf(p, r.entry) && reviewable(codeOf(p, r.entry))) s.rev.push(r.entry); }
    }
    Object.assign(state.posts, fresh);
    if (rows[0].adjudicator) state.name = rows[0].adjudicator;
    reconcileDecisions();
    view = "adjudicate"; header(); render();
    toast(`Loaded ${Object.keys(fresh).length} documents` + (unknown ? ` (${unknown} rows did not match)` : "") + ".");
  }
  function withName(fn) {
    if (state.name.trim()) { fn(); return; }
    afterName = fn;
    let dlg = $("#adjNameDlg");
    if (!dlg) {
      dlg = document.createElement("dialog"); dlg.id = "adjNameDlg"; dlg.style.width = "min(440px,92vw)"; document.body.append(dlg);
      dlg.innerHTML = `<div class="inner"><h2>Your name</h2><p>It goes in the exported file, so we know who adjudicated.</p><input class="cbsearch" id="adjNameInput" placeholder="Name"></div>
        <div class="dlgfoot"><span class="spacer"></span><button id="adjNameCancel">Cancel</button><button class="primary" id="adjNameOk">OK</button></div>`;
      dlg.querySelector("#adjNameOk").onclick = () => {
        const n = $("#adjNameInput").value.trim(); if (!n) { $("#adjNameInput").focus(); return; }
        state.name = n; save(); dlg.close(); const f = afterName; afterName = null; if (f) f();
      };
      dlg.querySelector("#adjNameInput").addEventListener("keydown", e => { if (e.key === "Enter") { e.preventDefault(); dlg.querySelector("#adjNameOk").click(); } });
      dlg.querySelector("#adjNameCancel").onclick = () => dlg.close();
    }
    $("#adjNameInput").value = ""; dlg.showModal(); $("#adjNameInput").focus();
  }
  function openHelp() {
    let dlg = $("#adjHelpDlg");
    if (!dlg) { dlg = document.createElement("dialog"); dlg.id = "adjHelpDlg"; document.body.append(dlg); }
    dlg.innerHTML = `<div class="inner"><h2>Instructions</h2>
      <p>Coders marked passages of the documents, each with a construct of the codebook. Overlapping marks of the same construct are merged into one <b>passage</b>, and each passage is judged <b>on its own</b>: <b>does this passage show this construct?</b> Coders are anonymized as Coder A, B, C…</p>
      <ol><li>Read the document.</li>
      <li>Under <b>Disagreements</b> (orange line), each passage marked by some coders but not all is <b>already ticked</b>. <b>Untick</b> any passage that does not show its construct.</li>
      <li>Optional: check the <b>Agreed</b> passages the same way. Documents seen by only one coder are accepted as they are, unless you turned on reviewing them.</li>
      <li>If the document shows a construct no coder marked, add it with the box below the list and <b>select the text</b> that shows it. A construct that is not in the codebook can be added too; explain it in a comment.</li>
      <li>Click <b>Done, next document</b>.</li></ol>
      <p><b>By construct</b> lists every passage of one construct across documents, to apply the same criterion to all: answer <b>Present</b> or <b>Not present</b>. Decisions are shared between the two views.</p>
      <p>Your progress is kept in this browser. In Chrome or Edge, <b>Auto-save to a file</b> saves after every change. <b>Export adjudication</b> gives the decision sheet; <b>Final codes</b> gives the result. Shortcuts: <kbd>←</kbd> <kbd>→</kbd>, <kbd>Enter</kbd> done, <kbd>/</kbd> add a construct.</p>
      <h3>Codebook (${CB.length} constructs)</h3><input class="cbsearch" id="adjCbSearch" placeholder="Search constructs…"><div id="adjCbList"></div></div>
      <div class="dlgfoot"><span class="spacer"></span><button class="primary" id="adjHelpClose">Close</button></div>`;
    const list = q => { const ql = q.toLowerCase(); $("#adjCbList").innerHTML = CB.filter(c => !ql || (c.name + " " + c.definition).toLowerCase().includes(ql))
      .map(c => `<div class="cb"><b>${esc(c.name)}</b><div>${esc(c.definition)}</div>${c.examples ? `<div class="ex">${esc(c.examples)}</div>` : ""}</div>`).join(""); };
    list(""); dlg.querySelector("#adjCbSearch").oninput = e => list(e.target.value);
    dlg.querySelector("#adjHelpClose").onclick = () => dlg.close();
    dlg.addEventListener("close", () => { state.seenHelp = true; save(); }, { once: true });
    dlg.showModal();
  }
  function start() {
    view = "adjudicate"; header(); render(); window.scrollTo(0, 0);
    autosave.startFromClick();
    if (!state.seenHelp) openHelp();
  }

  // ---------- events ----------
  function bind() {
    const sec = $("#tab-adjudicate");
    sec.innerHTML = `<div id="adjBody"></div><input type="file" id="adjSheetFile" accept=".csv,text/csv" hidden>`;
    sec.addEventListener("change", async e => {
      const t = e.target;
      if (t.id === "adjFiles") { await loadFiles([...t.files]); t.value = ""; return; }
      if (t.id === "adjSheetFile") { const f = t.files[0]; t.value = ""; if (f) await importSheet(f); return; }
      if (t.id === "adjReviewSingle") { state.reviewSingle = t.checked; save(); rebuild(); render(); return; }
      if (t.id === "adjJump") { go(+t.value); return; }
      if (t.type !== "checkbox" || view !== "adjudicate") return;
      const row = t.closest(".row"); if (!row) return;
      const name = row.dataset.name, s = ps(POSTS[state.cur]);
      if (row.dataset.who === "you") { if (!t.checked) { s.add = s.add.filter(n => n !== name); delete s.ex[name]; if (markFor === name) markFor = null; showText(null); } }
      else { const id = row.dataset.id; s.off = t.checked ? s.off.filter(n => n !== id) : [...s.off, id]; }
      renderPanel(); save(); render();
    });
    sec.addEventListener("click", e => {
      const t = e.target;
      if (t.id === "adjStart") return start();
      if (t.id === "adjAgrCsv") return exportAgreement();
      if (t.id === "adjShowNames") { state.showNames = !state.showNames; save(); return render(); }
      if (t.id === "adjExternal" && typeof openExternalImport === "function") return openExternalImport(P, addEntry, render);
      const rm = t.closest("[data-remove]"); if (rm) { entries = entries.filter(x => x.error || x.slot !== +rm.dataset.remove); saveFiles(); rebuild(); render(); return; }
      if (view !== "adjudicate") return;
      const md = t.closest("#adjMode button[data-mode]"); if (md) { state.mode = md.dataset.mode; openInfo = null; render(); window.scrollTo(0, 0); return; }
      if (t.id === "adjPrev") return go((state.mode === "post" ? state.cur : state.ccur) - 1);
      if (t.id === "adjNext") return go((state.mode === "post" ? state.cur : state.ccur) + 1);
      const yn = t.closest("[data-yn]");
      if (yn) {
        const cs = yn.closest(".case"), p = BYID[cs.dataset.post], id = cs.dataset.eid, s = ps(p);
        s.off = s.off.filter(n => n !== id); if (yn.dataset.yn === "0") s.off.push(id);
        if (!s.rev.includes(id)) s.rev.push(id);
        const y = window.scrollY; render(); window.scrollTo(0, y); return;
      }
      const op = t.closest("[data-open]");
      if (op) { e.preventDefault(); state.mode = "post"; state.cur = POSTS.indexOf(BYID[op.dataset.open]); openInfo = op.closest(".case").dataset.eid; render(); showText(codeOf(POSTS[state.cur], openInfo)); window.scrollTo(0, 0); return; }
      const mk = t.closest("[data-mark]"); if (mk) { markFor = mk.dataset.mark; openInfo = null; renderPanel(); showText(null); return; }
      if (t.closest("[data-stopmark]")) { markFor = null; renderPanel(); showText(null); return; }
      const um = t.closest("[data-unmark]");
      if (um) { const n = um.closest(".marks").dataset.name, s = ps(POSTS[state.cur]); s.ex[n].splice(+um.dataset.unmark, 1); renderPanel(); showText(markFor ? null : addedCode(n)); save(); return; }
      if (t.closest(".info")) { markFor = null; const n = t.closest(".row").dataset.id; openInfo = openInfo === n ? null : n; renderPanel(); showText(codeOf(POSTS[state.cur], openInfo)); return; }
      if (t.id === "adjDone") return markDone();
      if (t.id === "adjAddComment") { e.preventDefault(); showComment = true; renderPanel(); $("#adjNote").focus(); return; }
      const sg = t.closest("#adjSugg div[data-name]"); if (sg) addConstruct(sg.dataset.name);
    });
    sec.addEventListener("mouseup", () => {
      if (view !== "adjudicate" || !markFor || state.mode !== "post") return;
      const t = $("#adjText"), p = POSTS[state.cur], off = t && selectionOffsets(t), span = off && trimSpan(p.text, off[0], off[1]);
      if (!span) return;
      const s = ps(p); (s.ex[markFor] ||= []).push(span);
      getSelection().removeAllRanges(); renderPanel(); showText(null); save();
    });
    sec.addEventListener("mouseover", e => {
      const row = e.target.closest("#adjPanel .row"); if (view !== "adjudicate" || state.mode !== "post" || openInfo || markFor || !row || row.dataset.id === hovered) return;
      hovered = row.dataset.id; showText(row.dataset.who === "you" ? addedCode(row.dataset.name) : codeOf(POSTS[state.cur], hovered));
    });
    sec.addEventListener("mouseout", e => {
      if (view !== "adjudicate" || state.mode !== "post" || openInfo || markFor || !e.target.closest("#adjPanel") || (e.relatedTarget && e.relatedTarget.closest && e.relatedTarget.closest("#adjPanel"))) return;
      hovered = null; showText(null);
    });
    sec.addEventListener("input", e => {
      if (e.target.id === "adjNote") { ps(POSTS[state.cur]).note = e.target.value; save(); }
      if (e.target.id === "adjAdd") suggest(e.target.value);
    });
    sec.addEventListener("focusin", e => { if (e.target.id === "adjAdd") suggest(e.target.value); });
    sec.addEventListener("focusout", e => { if (e.target.id === "adjAdd") setTimeout(() => { const s = $("#adjSugg"); if (s && document.activeElement.id !== "adjAdd") s.hidden = true; }, 150); });
    $("#hdr").addEventListener("click", e => {
      if (app.tab !== "adjudicate") return;
      if (e.target.id === "adjExport") withName(exportSheet);
      if (e.target.id === "adjHelp") openHelp();
      if (e.target.id === "adjBack") { view = "data"; header(); render(); }
    });
    $("#hdr").addEventListener("change", e => { if (app.tab === "adjudicate" && e.target.id === "adjFinal" && e.target.value) { exportFinal(e.target.value); e.target.value = ""; } });
    document.addEventListener("keydown", e => {
      if (app.tab !== "adjudicate" || view !== "adjudicate" || document.querySelector("dialog[open]")) return;
      if (e.target.id === "adjAdd") {
        const items = [...document.querySelectorAll("#adjSugg div[data-name]")];
        if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); if (!items.length) return; sel = (sel + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length; items.forEach((x, i) => x.classList.toggle("on", i === sel)); items[sel].scrollIntoView({ block: "nearest" }); }
        else if (e.key === "Enter") { e.preventDefault(); if (items[sel]) addConstruct(items[sel].dataset.name); }
        else if (e.key === "Escape") { $("#adjSugg").hidden = true; e.target.blur(); }
        return;
      }
      if (/TEXTAREA|SELECT/.test(e.target.tagName) || (e.target.tagName === "INPUT" && e.target.type !== "checkbox")) { if (e.key === "Escape") e.target.blur(); return; }
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === "ArrowLeft") go((state.mode === "post" ? state.cur : state.ccur) - 1);
      else if (e.key === "ArrowRight") go((state.mode === "post" ? state.cur : state.ccur) + 1);
      else if (e.key === "Enter" && state.mode === "post") markDone();
      else if (e.key === "/" && state.mode === "post") $("#adjAdd").focus();
      else return;
      e.preventDefault();
    });
  }

  return {
    show() {
      const sec = $("#tab-adjudicate");
      if (!app.project) { bound = false; sec.innerHTML = `<div class="wrap"><p>Open the project page first (or set one up in the Project tab).</p></div>`; return; }
      if (!bound) { bind(); bound = true; }
      if (P !== app.project) open(app.project);
      header(); render();
    },
    goDoc(id) { state.mode = "post"; go(POSTS.findIndex(p => p.id === id)); },
    exportFinal, setName(n) { state.name = n; save(); },
    reset() { state.posts = {}; save(); render(); },
    get state() { return state; },
    get entries() { return entries; },
    post(id) { return BYID[id]; },
  };
})();
TABS.adjudicate = { show: () => adj.show() };
