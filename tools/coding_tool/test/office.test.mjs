import { test } from "node:test";
import assert from "node:assert/strict";
import { makeZip, docxFixture, xlsxFixture } from "./helpers/makezip.mjs";
import { readZip, writeZip } from "../src/core/zip.js";
import { docxToText, xlsxToRows } from "../src/core/office.js";

const ab = buf => buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
const DOC = docxFixture(
  '<w:p><w:r><w:t>Hola </w:t></w:r><w:r><w:t xml:space="preserve">mundo &amp; co</w:t></w:r><w:r><w:tab/><w:t>x</w:t></w:r></w:p>' +
  '<w:p><w:pPr><w:jc w:val="left"/></w:pPr><w:r><w:t>Seg</w:t><w:br/><w:t>undo</w:t></w:r></w:p>');

test("readZip reads stored and deflated entries", async () => {
  for (const method of [0, 8]) {
    const files = await readZip(ab(makeZip({ "a.txt": "hola 😀" }, { method })));
    assert.equal(new TextDecoder().decode(files.get("a.txt")), "hola 😀");
  }
});
test("docxToText joins runs, decodes entities, tabs and breaks, one paragraph per line", async () => {
  for (const method of [0, 8]) assert.equal(await docxToText(ab(makeZip(DOC, { method }))), "Hola mundo & co\tx\nSeg\nundo");
});
test("xlsxToRows resolves shared and inline strings, numbers and gaps", async () => {
  const x = xlsxFixture([["doc", "coder", "quote"], ["p1", "Noa", null, { inline: "extra" }], [7, "a & b"]]);
  assert.deepEqual(await xlsxToRows(ab(makeZip(x))), [["doc", "coder", "quote", ""], ["p1", "Noa", "", "extra"], ["7", "a & b", "", ""]]);
});
test("a buffer that is not a zip is rejected", async () => {
  await assert.rejects(readZip(ab(Buffer.from("just text, not a zip file at all"))), /not a zip/i);
});

test("writeZip makes a zip that readZip (and the zip format) can read", async () => {
  const z = writeZip({ "a.csv": "x,y\r\n1,😀\r\n", "b/new.csv": "" });
  const files = await readZip(z.buffer);
  assert.equal(new TextDecoder().decode(files.get("a.csv")), "x,y\r\n1,😀\r\n");
  assert.equal(files.get("b/new.csv").length, 0);
  const { crc32 } = await import("node:zlib");
  assert.equal(new DataView(z.buffer).getUint32(14, true), crc32(Buffer.from("x,y\r\n1,😀\r\n")), "the CRC is right");
});
