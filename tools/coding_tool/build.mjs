// Builds coding_tool.html: page.html + style.css + every module, inlined.
// Modules are ES modules for node tests; here their import lines and the
// `export` keyword are stripped and they share one module scope, so every
// top-level name must be unique across files (checked below).
import { readFileSync, writeFileSync, existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = dirname(fileURLToPath(import.meta.url));
const src = p => join(root, "src", p);
export const ORDER = ["core/text", "core/csv", "core/zip", "core/office", "core/project", "core/marks", "core/passages",
  "core/agreement", "core/exports", "ui/dom", "ui/autosave", "ui/shell", "ui/tab_project", "ui/tab_code",
  "ui/tab_adjudicate", "ui/import_external", "ui/main"];

const DECL = /^(?:export\s+)?(?:async\s+)?(?:function\*?|const|let|var|class)\s+([A-Za-z_$][\w$]*)/gm;
const seen = new Map();
const parts = [];
for (const name of ORDER) {
  const file = src(name + ".js");
  if (!existsSync(file)) continue;
  let code = readFileSync(file, "utf8");
  for (const m of code.matchAll(DECL)) {
    if (seen.has(m[1])) throw new Error(`top-level name "${m[1]}" declared in both ${seen.get(m[1])} and ${name}`);
    seen.set(m[1], name);
  }
  code = code.replace(/^\s*import\s[^;]*?from\s*["'][^"']+["'];?[ \t]*$/gms, "").replace(/^export\s+/gm, "");
  parts.push(`// ---- ${name} ----\n${code}`);
}
const js = parts.join("\n").replace(/<\/script/gi, "<\\/script");
const html = readFileSync(src("page.html"), "utf8")
  .replace("<!--CSS-->", () => `<style>\n${readFileSync(src("style.css"), "utf8")}</style>`)
  .replace("<!--JS-->", () => `<script type="module">\n${js}\n</script>`);
writeFileSync(join(root, "coding_tool.html"), html);
console.log(`coding_tool.html: ${(html.length / 1024).toFixed(0)} KB, ${parts.length} modules`);
