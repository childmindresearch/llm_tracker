// Runs every *.e2e.mjs file. Each exports default async ({ launch, fileUrl, assert }) => void.
import { readdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import assert from "node:assert/strict";
import { launch } from "./cdp.mjs";

const here = dirname(fileURLToPath(import.meta.url));
const fileUrl = pathToFileURL(join(here, "..", "..", "coding_tool.html")).href;
const only = process.argv[2];
let failed = 0;
for (const f of readdirSync(here).filter(f => f.endsWith(".e2e.mjs") && (!only || f.includes(only))).sort()) {
  const mod = await import(pathToFileURL(join(here, f)).href);
  const t0 = Date.now();
  try { await mod.default({ launch, fileUrl, assert }); console.log(`✔ ${f} (${Date.now() - t0} ms)`); }
  catch (e) { failed++; console.log(`✖ ${f}\n  ${String(e.stack || e).split("\n").slice(0, 6).join("\n  ")}`); }
}
console.log(failed ? `e2e: ${failed} failed` : "e2e: all passed");
process.exit(failed ? 1 : 0);
