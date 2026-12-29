// DOM helpers. The first line keeps the page exactly as it was loaded, before
// any script touches it, so the tool can write a copy of itself.
const pageSource = "<!DOCTYPE html>\n" + document.documentElement.outerHTML;

const $ = s => document.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const today = () => new Date().toISOString().slice(0, 10);
const slug = s => String(s || "").trim().replace(/[^\p{L}\p{N}]+/gu, "_").replace(/^_|_$/g, "") || "x";

let toastTimer;
function toast(m, ms = 3000) {
  const t = $("#toast"); t.textContent = m; t.classList.add("show");
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove("show"), ms);
}

function downloadFile(name, text, type = "text/csv") {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type: type + ";charset=utf-8" }));
  a.download = name; document.body.append(a); a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
}

const readText = file => file.text();
const readBuffer = file => file.arrayBuffer();

// Asks which column of a table is which field. fields: [{key, label, required, multiple, guess: RegExp}].
// Resolves {key: header | [headers]} or null if cancelled.
function columnMapper(headers, fields, { title = "Which column is which?", note = "" } = {}) {
  let dlg = $("#mapper");
  if (!dlg) { dlg = document.createElement("dialog"); dlg.id = "mapper"; dlg.style.width = "min(560px,92vw)"; document.body.append(dlg); }
  const opts = (f) => (f.multiple || !f.required ? "" : "") + (f.multiple ? "" : `<option value="">${f.required ? "— choose —" : "— none —"}</option>`) +
    headers.map(h => `<option value="${esc(h)}"${!f.multiple && f.guess && f.guess.test(h) ? " selected" : ""}>${esc(h)}</option>`).join("");
  dlg.innerHTML = `<div class="inner"><h2>${esc(title)}</h2>${note ? `<p class="ex">${note}</p>` : ""}
    ${fields.map(f => `<label class="mapf"><span>${esc(f.label)}${f.required ? " *" : ""}</span>
      <select data-key="${f.key}"${f.multiple ? ` multiple size="${Math.min(6, headers.length)}"` : ""}>${opts(f)}</select></label>`).join("")}
    <p class="ex" id="mapperErr"></p></div>
    <div class="dlgfoot"><span class="spacer"></span><button id="mapperCancel">Cancel</button><button class="primary" id="mapperOk">OK</button></div>`;
  return new Promise(res => {
    const read = () => Object.fromEntries(fields.map(f => { const s = dlg.querySelector(`[data-key="${f.key}"]`);
      return [f.key, f.multiple ? [...s.selectedOptions].map(o => o.value) : s.value]; }));
    dlg.querySelector("#mapperCancel").onclick = () => { dlg.close(); res(null); };
    dlg.querySelector("#mapperOk").onclick = () => {
      const v = read(), missing = fields.filter(f => f.required && !v[f.key]).map(f => f.label);
      if (missing.length) { dlg.querySelector("#mapperErr").textContent = "Choose: " + missing.join(", "); return; }
      dlg.close(); res(v);
    };
    dlg.showModal();
  });
}
