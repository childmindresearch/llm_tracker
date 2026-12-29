// Minimal zip writer for test fixtures (.docx / .xlsx). method 0 = stored, 8 = deflate.
import { deflateRawSync, crc32 } from "node:zlib";

export function makeZip(entries, { method = 8 } = {}) {
  const locals = [], centrals = []; let offset = 0;
  for (const [name, content] of Object.entries(entries)) {
    const raw = Buffer.from(content, "utf8"), nameB = Buffer.from(name, "utf8");
    const data = method === 8 ? deflateRawSync(raw) : raw, crc = crc32(raw);
    const lh = Buffer.alloc(30);
    lh.writeUInt32LE(0x04034b50, 0); lh.writeUInt16LE(20, 4); lh.writeUInt16LE(0x0800, 6); lh.writeUInt16LE(method, 8);
    lh.writeUInt32LE(crc, 14); lh.writeUInt32LE(data.length, 18); lh.writeUInt32LE(raw.length, 22); lh.writeUInt16LE(nameB.length, 26);
    const ch = Buffer.alloc(46);
    ch.writeUInt32LE(0x02014b50, 0); ch.writeUInt16LE(20, 4); ch.writeUInt16LE(20, 6); ch.writeUInt16LE(0x0800, 8); ch.writeUInt16LE(method, 10);
    ch.writeUInt32LE(crc, 16); ch.writeUInt32LE(data.length, 20); ch.writeUInt32LE(raw.length, 24); ch.writeUInt16LE(nameB.length, 28);
    ch.writeUInt32LE(offset, 42);
    locals.push(lh, nameB, data); centrals.push(ch, nameB);
    offset += lh.length + nameB.length + data.length;
  }
  const cd = Buffer.concat(centrals), eocd = Buffer.alloc(22);
  eocd.writeUInt32LE(0x06054b50, 0); eocd.writeUInt16LE(Object.keys(entries).length, 8); eocd.writeUInt16LE(Object.keys(entries).length, 10);
  eocd.writeUInt32LE(cd.length, 12); eocd.writeUInt32LE(offset, 16);
  return Buffer.concat([...locals, cd, eocd]);
}

const W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"';
export const docxFixture = paragraphsXml => ({
  "[Content_Types].xml": "<Types/>",
  "word/document.xml": `<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document ${W}><w:body>${paragraphsXml}<w:sectPr/></w:body></w:document>`,
});

const S = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"';
const R = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"';
// rows: array of arrays of cell specs; a string = shared string, {inline: "x"}, a number, or null (gap).
export function xlsxFixture(rows) {
  const shared = [], cells = [];
  const col = i => String.fromCharCode(65 + i);
  rows.forEach((r, ri) => {
    const cs = r.map((v, ci) => {
      const ref = col(ci) + (ri + 1);
      if (v == null) return "";
      if (typeof v === "number") return `<c r="${ref}"><v>${v}</v></c>`;
      if (typeof v === "object") return `<c r="${ref}" t="inlineStr"><is><t>${v.inline}</t></is></c>`;
      shared.push(v); return `<c r="${ref}" t="s"><v>${shared.length - 1}</v></c>`;
    }).join("");
    cells.push(`<row r="${ri + 1}">${cs}</row>`);
  });
  const esc = s => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
  return {
    "[Content_Types].xml": "<Types/>",
    "xl/workbook.xml": `<workbook ${S} ${R}><sheets><sheet name="Codes" sheetId="1" r:id="rId1"/></sheets></workbook>`,
    "xl/_rels/workbook.xml.rels": `<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="worksheet" Target="worksheets/sheet1.xml"/></Relationships>`,
    "xl/sharedStrings.xml": `<sst ${S}>${shared.map(s => `<si><t xml:space="preserve">${esc(s)}</t></si>`).join("")}</sst>`,
    "xl/worksheets/sheet1.xml": `<worksheet ${S}><sheetData>${cells.join("")}</sheetData></worksheet>`,
  };
}
