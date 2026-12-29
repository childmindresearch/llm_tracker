// Writes a project page the way the Project tab's download does, for tests.
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
const tool = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "coding_tool.html");
export function writeProjectHTML(project, path) {
  const json = JSON.stringify(project).replace(/</g, "\\u003c");
  writeFileSync(path, readFileSync(tool, "utf8").replace(/(<script id="project" type="application\/json">)[\s\S]*?(<\/script>)/, (_, a, b) => a + json + b));
  return path;
}
// In-page helper: select [a, b) of the plain text inside a container.
export const SELECT_JS = `window.__select = (sel, a, b) => {
  const root = document.querySelector(sel), w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT); let n, pos = 0, s = null, e = null;
  while ((n = w.nextNode())) { const L = n.data.length;
    if (!s && a <= pos + L) s = [n, a - pos]; if (!e && b <= pos + L) e = [n, b - pos]; pos += L; }
  const r = document.createRange(); r.setStart(...s); r.setEnd(...e);
  const g = getSelection(); g.removeAllRanges(); g.addRange(r);
  root.dispatchEvent(new MouseEvent("mouseup", { bubbles: true }));
};`;
