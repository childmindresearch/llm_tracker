import { readZip } from "./zip.js";
// Text out of .docx and rows out of .xlsx, by scanning their XML.

const xmlDecode = s => s.replace(/&(#x[0-9a-f]+|#\d+|amp|lt|gt|quot|apos);/gi, (_, e) =>
  e[0] === "#" ? String.fromCodePoint(e[1] === "x" || e[1] === "X" ? parseInt(e.slice(2), 16) : +e.slice(1))
    : { amp: "&", lt: "<", gt: ">", quot: '"', apos: "'" }[e.toLowerCase()]);
const utf8 = bytes => new TextDecoder().decode(bytes);

export async function docxToText(buf) {
  const files = await readZip(buf), xml = files.get("word/document.xml");
  if (!xml) throw new Error("This .docx has no word/document.xml");
  const paras = []; let cur = null;
  const TOK = /<w:p(?:\s[^>]*)?\/>|<w:p(?:\s[^>]*)?>|<\/w:p>|<w:t(?:\s[^>]*)?>([^<]*)<\/w:t>|<w:tab\/>|<w:(?:br|cr)(?:\s[^>]*)?\/>/g;
  for (const m of utf8(xml).matchAll(TOK)) {
    const t = m[0];
    if (t.endsWith("/>") && t.startsWith("<w:p")) paras.push("");
    else if (t.startsWith("<w:p")) cur = "";
    else if (t === "</w:p>") { paras.push(cur ?? ""); cur = null; }
    else if (cur == null) continue;
    else if (t === "<w:tab/>") cur += "\t";
    else if (m[1] != null) cur += xmlDecode(m[1]);
    else cur += "\n";
  }
  return paras.join("\n");
}

const tTexts = s => [...s.matchAll(/<t(?:\s[^>]*)?>([^<]*)<\/t>/g)].map(m => xmlDecode(m[1])).join("");
const colIndex = ref => { let n = 0; for (const ch of ref.replace(/\d+$/, "")) n = n * 26 + ch.charCodeAt(0) - 64; return n - 1; };

export async function xlsxToRows(buf, { sheet = 0 } = {}) {
  const files = await readZip(buf), get = p => files.get(p) && utf8(files.get(p));
  const wb = get("xl/workbook.xml");
  if (!wb) throw new Error("This .xlsx has no workbook");
  const sheets = [...wb.matchAll(/<sheet\b[^>]*?r:id="([^"]+)"/g)].map(m => m[1]);
  const rels = Object.fromEntries([...(get("xl/_rels/workbook.xml.rels") || "").matchAll(/<Relationship\b[^>]*?Id="([^"]+)"[^>]*?Target="([^"]+)"/g)].map(m => [m[1], m[2]]));
  const target = rels[sheets[sheet]] || "worksheets/sheet1.xml";
  const path = target.startsWith("/") ? target.slice(1) : "xl/" + target;
  const xml = get(path);
  if (!xml) throw new Error("This .xlsx has no sheet " + (sheet + 1));
  const shared = [...(get("xl/sharedStrings.xml") || "").matchAll(/<si>([\s\S]*?)<\/si>/g)].map(m => tTexts(m[1]));
  const rows = [];
  let rowNo = 0;
  for (const rm of xml.matchAll(/<row\b([^>]*?)(?:\/>|>([\s\S]*?)<\/row>)/g)) {
    const rAttr = /\br="(\d+)"/.exec(rm[1]); rowNo = rAttr ? +rAttr[1] : rowNo + 1;
    const row = rows[rowNo - 1] = [];
    let ci = -1;
    for (const cm of (rm[2] || "").matchAll(/<c\b([^>]*?)(?:\/>|>([\s\S]*?)<\/c>)/g)) {
      const ref = /\br="([A-Z]+\d+)"/.exec(cm[1]), type = (/\bt="(\w+)"/.exec(cm[1]) || [])[1];
      ci = ref ? colIndex(ref[1]) : ci + 1;
      const body = cm[2] || "", v = (/<v>([^<]*)<\/v>/.exec(body) || [])[1];
      row[ci] = type === "s" ? (shared[+v] ?? "") : type === "inlineStr" ? tTexts(body) : v == null ? "" : xmlDecode(v);
    }
  }
  const width = Math.max(0, ...rows.map(r => (r || []).length));
  return Array.from(rows, r => Array.from({ length: width }, (_, i) => (r && r[i]) ?? ""));
}
