// Passages: for each construct in a document, the coders' overlapping spans
// merged into one unit that is judged on its own. Generalizes passages() from
// an earlier page builder to any number of coders.

export function buildPassages(doc, codings, eligibleSlots) {
  const eligible = new Set(eligibleSlots), single = eligible.size === 1;
  const statusOf = by => single ? "single" : eligibleSlots.every(s => by.includes(s)) ? "agreed" : "disagreement";
  const byConstruct = new Map();
  for (const c of codings) {
    if (c.docId !== doc.id || !eligible.has(c.slot)) continue;
    (byConstruct.get(c.construct) || byConstruct.set(c.construct, []).get(c.construct)).push(c);
  }
  const out = [];
  for (const [construct, cs] of byConstruct) {
    const seen = new Set(), located = [], unlocated = [];
    for (const c of cs) {
      const key = c.start == null ? `${c.slot}\u0000q${c.quote}` : `${c.slot}\u0000${c.start}-${c.end}`;
      if (seen.has(key)) continue;
      seen.add(key);
      (c.start == null ? unlocated : located).push(c);
    }
    located.sort((a, b) => a.start - b.start || a.end - b.end || a.slot - b.slot);
    const merged = [];
    for (const c of located) {
      const cur = merged[merged.length - 1];
      if (cur && c.start < cur.end) {
        cur.end = Math.max(cur.end, c.end);
        (cur.excerpts[c.slot] ||= []).push(c.quote);
      } else merged.push({ construct, start: c.start, end: c.end, excerpts: { [c.slot]: [c.quote] } });
    }
    for (const p of merged) {
      const by = Object.keys(p.excerpts).map(Number).sort((a, b) => a - b);
      out.push({ id: `${construct}|${p.start}`, construct, start: p.start, end: p.end, quote: doc.text.slice(p.start, p.end), by, excerpts: p.excerpts, status: statusOf(by) });
    }
    unlocated.forEach((c, i) => out.push({ id: `${construct}|u${i}`, construct, start: null, end: null, quote: c.quote,
      by: [c.slot], excerpts: { [c.slot]: [c.quote] }, status: single ? "single" : "disagreement" }));
  }
  return out.sort((a, b) => (a.start == null) - (b.start == null) || (a.start ?? 0) - (b.start ?? 0) || a.construct.localeCompare(b.construct));
}
