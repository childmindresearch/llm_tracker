// Text primitives shared by every part of the tool. Offsets everywhere are
// JS string (UTF-16) indices into text normalized by normalizeText.

export function normalizeText(s) {
  let t = String(s ?? "");
  if (t.charCodeAt(0) === 0xfeff) t = t.slice(1);
  t = t.replace(/\r\n?/g, "\n").normalize("NFC");
  return t;
}

// cyrb53 (public domain, bryc), seed 0 -> 16 hex chars.
export function cyrb53(str, seed = 0) {
  let h1 = 0xdeadbeef ^ seed, h2 = 0x41c6ce57 ^ seed;
  for (let i = 0; i < str.length; i++) {
    const ch = str.charCodeAt(i);
    h1 = Math.imul(h1 ^ ch, 2654435761);
    h2 = Math.imul(h2 ^ ch, 1597334677);
  }
  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909);
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909);
  return (h2 >>> 0).toString(16).padStart(8, "0") + (h1 >>> 0).toString(16).padStart(8, "0");
}

const WORDCHAR = /[\p{L}\p{N}\p{M}]/u;
const isWord = (t, i) => i >= 0 && i < t.length && WORDCHAR.test(t[i]);
const isLow = c => c >= 0xdc00 && c <= 0xdfff;
const isHigh = c => c >= 0xd800 && c <= 0xdbff;

// Widen [start, end) to whole words and never split a surrogate pair.
export function wordWiden(text, start, end) {
  let a = Math.max(0, start), b = Math.min(text.length, end);
  if (a > 0 && isLow(text.charCodeAt(a))) a--;
  if (b > 0 && b < text.length && isHigh(text.charCodeAt(b - 1))) b++;
  while (a > 0 && isWord(text, a - 1)) a--;
  while (b < text.length && isWord(text, b)) b++;
  return [a, b];
}
