// Auto-save to a file the user picks once (File System Access API, Chrome and
// Edge). The file handle is kept in IndexedDB so reopening the page resumes.

const idbFiles = (mode, fn) => new Promise((res, rej) => {
  const o = indexedDB.open("ct-files", 1);
  o.onupgradeneeded = () => o.result.createObjectStore("h");
  o.onerror = () => rej(o.error);
  o.onsuccess = () => { const tx = o.result.transaction("h", mode), r = fn(tx.objectStore("h")); tx.oncomplete = () => res(r && r.result); tx.onerror = () => rej(tx.error); };
});
// Saved handles, read ahead of time so a click can open the save dialog (or
// ask for permission) at once: both must happen within the click, with no await.
const savedHandles = new Map();
function prefetchSaved(key) {
  if (savedHandles.has(key)) return;
  savedHandles.set(key, idbFiles("readonly", st => st.get(key)).then(h => (savedHandles.set(key, h || null), h), () => (savedHandles.set(key, null), null)));
}
const knownSaved = key => { const v = savedHandles.get(key); return v instanceof Promise ? undefined : v; };

const hms = d => d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });

// beforePick(fn) may ask something first (a name) and then call fn; it must
// call fn from the same click, without awaiting, or the picker is refused.
// When the page reopens, the file is read first: if it holds work the page
// does not have (storage failed, another browser), the page offers to load it
// (load(text)) and never overwrites it on its own.
function makeAutosave({ key, suggestedName, build, statusEl, button, accept = { "text/csv": [".csv"] }, beforePick = fn => fn(), load = null }) {
  const supported = typeof window.showSaveFilePicker === "function";
  let handle = null, saved = knownSaved(key) || null, timer = null, writing = false, again = false, pending = null, disposed = false, clicked = false;
  const show = (text, cls, label) => {
    statusEl.hidden = !text; statusEl.textContent = text || ""; statusEl.className = "autosave " + (cls || "");
    button.hidden = !label; if (label) button.textContent = label;
  };
  async function write() {
    if (!handle) return;
    if (writing) { again = true; return; }
    writing = true;
    try {
      const w = await handle.createWritable(); await w.write(build()); await w.close();
      show(`Auto-saving to ${handle.name} · saved ${hms(new Date())}`, "on", "Change file");
    } catch (e) {
      handle = null;
      show("Auto-save stopped: " + (e.message || e.name), "err", "Resume auto-save");
    }
    writing = false;
    if (again) { again = false; write(); }
  }
  async function start(h) {
    handle = saved = h; savedHandles.set(key, h);
    try { await idbFiles("readwrite", st => st.put(h, key)); } catch (e) {}
    await write();
    if (handle) toast(`Your work is saved to ${h.name} after every change.`);
  }
  async function pick() {
    try {
      const desc = Object.values(accept)[0][0].slice(1).toUpperCase();
      await start(await window.showSaveFilePicker({ suggestedName: suggestedName(), types: [{ description: desc, accept }] }));
    } catch (e) { if (e.name !== "AbortError") toast("Could not open the file: " + e.message); }
  }
  async function resume(h) {
    let text = "";
    try { text = await (await h.getFile()).text(); } catch (e) {}
    if (text && load && text !== build()) {
      saved = h; handle = null; pending = text;
      show(`${h.name} has work that is not in this page`, "err", "Load it and resume");
      return;
    }
    await start(h);
  }
  function act() {  // no await before the picker or the permission prompt: they need this click
    if (pending != null && saved) {
      const text = pending; pending = null;
      Promise.resolve().then(() => load(text)).then(() => start(saved), e => { pending = text; toast("Could not load the file: " + e.message, 6000); });
      return;
    }
    if (!handle && saved) {
      saved.requestPermission({ mode: "readwrite" }).then(r => r === "granted" ? resume(saved) : beforePick(pick), () => beforePick(pick));
      return;
    }
    beforePick(pick);
  }
  button.onclick = () => handle ? beforePick(pick) : act();
  button.title = "Choose a file once; the page then saves your work to it after every change";
  async function init() {
    if (!supported) { show("", "", ""); return; }
    show("", "", "Auto-save to a file");
    const known = knownSaved(key);
    const h = known !== undefined ? known : await idbFiles("readonly", st => st.get(key)).catch(() => null);
    if (!h || handle || clicked) return;
    saved = h;
    let perm = "prompt"; try { perm = await h.queryPermission({ mode: "readwrite" }); } catch (e) {}
    if (perm === "granted") await resume(h);
    else show(`Auto-save to ${h.name} is paused`, "err", "Resume auto-save");
  }
  return {
    supported, init, get active() { return !!handle; },
    // called from a click the user makes anyway (picking their name): start or resume auto-save without another click
    startFromClick() { if (!supported || handle || disposed) return; clicked = true; act(); },
    schedule() { if (!handle || disposed) return; clearTimeout(timer); timer = setTimeout(write, 600); },
    // the tab is replacing this instance: write what is pending, then stop
    dispose() { if (disposed) return; disposed = true; if (timer) { clearTimeout(timer); timer = null; write(); } },
  };
}
