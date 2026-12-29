import { test } from "node:test";
import assert from "node:assert/strict";
import { normalizeText, cyrb53, wordWiden } from "../src/core/text.js";

test("normalizeText strips BOM and unifies line endings", () => {
  assert.equal(normalizeText("\uFEFFa\r\nb\rc"), "a\nb\nc");
});
test("normalizeText applies NFC", () => {
  assert.equal(normalizeText("e\u0301"), "é");
});
test("cyrb53 is deterministic, sensitive and 16 hex chars", () => {
  assert.equal(cyrb53("abc"), cyrb53("abc"));
  assert.notEqual(cyrb53("abc"), cyrb53("abd"));
  assert.match(cyrb53("x"), /^[0-9a-f]{16}$/);
});
test("wordWiden extends to whole words", () => {
  assert.deepEqual(wordWiden("I can do this now", 2, 11), [2, 13]);
  assert.deepEqual(wordWiden("señal", 1, 3), [0, 5]);
});
test("wordWiden never splits a surrogate pair", () => {
  const t = "hola 😀 mundo";
  const [a, b] = wordWiden(t, 5, 6);
  assert.equal(t.slice(a, b), "😀");
  const [c, d] = wordWiden(t, 6, 7);
  assert.equal(t.slice(c, d), "😀");
});
