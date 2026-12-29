import { test } from "node:test";
import assert from "node:assert/strict";
import { parseCSV, toCSV, rowsToObjects } from "../src/core/csv.js";

test("parseCSV handles quotes, escaped quotes, embedded newlines and CRLF", () => {
  assert.deepEqual(parseCSV('a,b\r\n"x,""y""\nz",2\n'), [["a", "b"], ['x,"y"\nz', "2"]]);
});
test("parseCSV strips a BOM and ignores the trailing empty line", () => {
  assert.deepEqual(parseCSV("\uFEFFa\n1\n"), [["a"], ["1"]]);
});
test("toCSV round-trips awkward cells", () => {
  const rows = [["id", "q"], ["1", 'a, "b"\nc'], ["2", "hola 😀"], ["3", ""]];
  assert.deepEqual(parseCSV(toCSV(rows)), rows);
});
test("toCSV writes a BOM by default and CRLF rows", () => {
  assert.ok(toCSV([["a"]]).startsWith("\uFEFF"));
  assert.equal(toCSV([["a"], ["b"]], { bom: false }), "a\r\nb\r\n");
});
test("rowsToObjects uses the first row as headers", () => {
  assert.deepEqual(rowsToObjects([["a", "b"], ["1", "2"], ["3"]]), [{ a: "1", b: "2" }, { a: "3", b: "" }]);
});
