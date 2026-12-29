// Headless Chrome over the DevTools protocol, with real waits (no virtual time:
// file IO and OPFS need a real event loop).
import { spawn } from "node:child_process";
import { mkdtempSync, readFileSync, existsSync, readdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const CHROME = process.env.CHROME || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
export const sleep = ms => new Promise(r => setTimeout(r, ms));

export async function launch() {
  const profile = mkdtempSync(join(tmpdir(), "ct-chrome-")), downloads = mkdtempSync(join(tmpdir(), "ct-dl-"));
  const proc = spawn(CHROME, ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--no-first-run",
    "--no-default-browser-check", "--allow-file-access-from-files", "about:blank"], { stdio: "ignore" });
  const portFile = join(profile, "DevToolsActivePort");
  for (let i = 0; i < 100 && !existsSync(portFile); i++) await sleep(100);
  const port = readFileSync(portFile, "utf8").split("\n")[0];
  let targets = [];
  for (let i = 0; i < 50 && !targets.length; i++) { targets = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).filter(t => t.type === "page"); if (!targets.length) await sleep(100); }
  const ws = new WebSocket(targets[0].webSocketDebuggerUrl);
  await new Promise(r => ws.onopen = r);
  let id = 0; const pend = new Map(), listeners = [];
  const exceptions = [];
  ws.onmessage = m => {
    const d = JSON.parse(m.data);
    if (d.id && pend.has(d.id)) { pend.get(d.id)(d); pend.delete(d.id); }
    else if (d.method) { if (d.method === "Runtime.exceptionThrown") exceptions.push(d.params.exceptionDetails); listeners.forEach(f => f(d)); }
  };
  const send = (method, params = {}) => new Promise((res, rej) => { pend.set(++id, d => d.error ? rej(new Error(method + ": " + d.error.message)) : res(d.result)); ws.send(JSON.stringify({ id, method, params })); });
  await send("Page.enable"); await send("Runtime.enable"); await send("DOM.enable");
  await send("Browser.setDownloadBehavior", { behavior: "allow", downloadPath: downloads, eventsEnabled: true });
  // a real save dialog would block headless Chrome: every page gets a file in the origin-private file system instead
  await send("Page.addScriptToEvaluateOnNewDocument", { source: `
    window.showSaveFilePicker = async (o = {}) => (await navigator.storage.getDirectory()).getFileHandle(o.suggestedName || "out.csv", { create: true });
    window.__readOPFS = async name => { const f = await (await (await navigator.storage.getDirectory()).getFileHandle(name)).getFile(); return f.text(); };` });

  const page = {
    send, exceptions, downloads,
    async open(url) {
      const loaded = new Promise(r => listeners.push(function f(d) { if (d.method === "Page.loadEventFired") { listeners.splice(listeners.indexOf(f), 1); r(); } }));
      await send("Page.navigate", { url }); await loaded; await sleep(150);
    },
    async reload() {
      const loaded = new Promise(r => listeners.push(function f(d) { if (d.method === "Page.loadEventFired") { listeners.splice(listeners.indexOf(f), 1); r(); } }));
      await send("Page.reload"); await loaded; await sleep(150);
    },
    async eval(expr) {
      const r = await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true, userGesture: true });
      if (r.exceptionDetails) throw new Error("eval failed: " + (r.exceptionDetails.exception?.description || r.exceptionDetails.text) + "\n  in: " + expr.slice(0, 200));
      return r.result.value;
    },
    async waitFor(expr, ms = 5000) {
      for (const t0 = Date.now(); Date.now() - t0 < ms; await sleep(50)) if (await page.eval(expr)) return true;
      throw new Error("timed out waiting for: " + expr);
    },
    async setFiles(selector, paths) {
      const { result } = await send("Runtime.evaluate", { expression: `document.querySelector(${JSON.stringify(selector)})` });
      if (!result.objectId) throw new Error("no element " + selector);
      await send("DOM.setFileInputFiles", { files: paths, objectId: result.objectId });
    },
    async click(selector) { await page.eval(`(() => { const e = document.querySelector(${JSON.stringify(selector)}); if (!e) throw new Error("no element ${selector.replace(/"/g, "'")}"); e.click(); })()`); },
    // Runs fn (which triggers one download) and returns {name, text}.
    async download(trigger) {
      const before = new Set(readdirSync(downloads));
      const done = new Promise(r => listeners.push(function f(d) { if (d.method === "Browser.downloadProgress" && d.params.state === "completed") { listeners.splice(listeners.indexOf(f), 1); r(); } }));
      await trigger();
      await Promise.race([done, sleep(5000).then(() => { throw new Error("download timed out"); })]);
      const name = readdirSync(downloads).find(n => !before.has(n));
      return { name, path: join(downloads, name), text: readFileSync(join(downloads, name), "utf8") };
    },
    // Replace the save dialog with a file in the origin-private file system.
    async stubPicker() {
      await send("Page.addScriptToEvaluateOnNewDocument", { source: `
        window.showSaveFilePicker = async (o = {}) => (await navigator.storage.getDirectory()).getFileHandle(o.suggestedName || "out.csv", { create: true });
        window.__readOPFS = async name => { const f = await (await (await navigator.storage.getDirectory()).getFileHandle(name)).getFile(); return f.text(); };` });
    },
    async addInit(source) { await send("Page.addScriptToEvaluateOnNewDocument", { source }); },
  };
  return { page, close() { try { ws.close(); } catch {} proc.kill(); try { rmSync(profile, { recursive: true, force: true }); } catch {} } };
}
