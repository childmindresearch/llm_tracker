# Coding and adjudication tool in a single HTML file

Date: 2026-12-23 · Status: approved

## Why

An adjudication page built for one study (two coders, each with their own
spreadsheet format) worked well enough
that an external researcher wanted it for other studies. That page depended on
a Python step that normalized each assistant's files and searched their quotes
in the texts; some quotes could not be found and others ended mid-word.

This tool covers the whole cycle: import the texts, let each coder code inside
the tool, adjudicate, and export in the format each team needs. Since marks are
made in the tool, each one is stored as an exact position in the text.

## Decided

- One HTML file that each person opens on their own computer, with no server.
- Three tabs: **Project**, **Code**, **Adjudicate**.
- Auto-save to a file with the File System Access API (Chrome/Edge), with the
  file remembered in IndexedDB.
- The coordinator assigns documents: they choose how many coders there are and
  give each one a range "from document N to M" in import order. Ranges may
  overlap; the overlap is where agreement is measured.

## Goals

- Project: import texts from a CSV (choose id, text, optional title and context
  columns) or a folder of `.txt` / `.docx` (id = file name); import a codebook
  from a CSV (`name, definition[, examples]`) or pasted text; assign ranges and
  see a summary (documents per coder, shared documents and by whom, unassigned);
  download the project page (this same file with texts, codebook and
  assignment inside).
- Code: pick your name; select a passage and choose its construct with a
  search box; change, comment or delete marks; a note and "done" per document;
  progress kept in the browser and auto-saved to the coder's CSV.
- Adjudicate: load the coders' CSVs; an agreement table per construct at the
  document × construct level (Cohen with 2 coders, Fleiss with more, PABAK,
  percent agreement, prevalence); passage-by-passage adjudication as in the
  original page (disagreements first in text order, agreements apart for
  optional review, adding constructs and passages, by-document and
  by-construct views, auto-save).
- Export: marks (long), document × construct 0/1 matrix, JSON; from
  Adjudicate, the final codes with their source in the same formats.

## Non-goals

- No server, accounts or real-time collaboration.
- Auto-save need not work in Safari or Firefox (manual download there).
- No `.doc`, PDF or images.

## Anti-goals (a failure even if it works)

- Data leaving the computer: no CDN, remote fonts or network requests;
  everything is inside the HTML.
- A coder losing work on a new version of the page, a reload, closing the
  browser or a full localStorage.
- A mark pointing at a different text: offsets are only valid for the exact
  project text, so a coding file that does not belong to the project is
  rejected, never adjudicated silently.
- Requiring Python or any installation.

## Constraints

- Self-contained file; `.docx` read with the native `DecompressionStream` and
  the XML of `word/document.xml`, no libraries; folders via `webkitdirectory`.
- Texts normalized once at import (line endings to `\n`, Unicode NFC, one
  paragraph per line for `.docx`); each document stored with its hash; offsets
  count characters of that normalized text.
- Project identity = a random id created once with the project and kept when
  texts or the codebook are edited. It keys localStorage and is written on
  every row of a coder's CSV; each document also carries the hash of its text,
  so a fixed text invalidates only that document.

## Approaches considered

- **A. One HTML with three tabs (chosen):** one file to maintain; coders import
  nothing; one coding format shared by the three steps.
- **B. Two HTML files (code / adjudicate):** reuses the old page faster, but two
  tools must agree on a format and can drift apart.
- **C. Only coding, adjudication stays in Python:** smallest, but makes the
  researcher run scripts, which is what they want to avoid.

## Calls made by the builder (correctable)

- External codings: Adjudicate also imports a CSV/xlsx with quotes instead of
  offsets, with a column mapper (long: document, construct, quote, optional
  coder; wide: one column per construct). Quotes are located like the original
  page builder did (exact, any case; else the same words with any separators;
  widened to whole words); quotes not found are kept as unlocated passages at
  the end.
- More than two coders: a passage is the union of overlapping marks of one
  construct; "agreed" if every coder who finished the document marked it,
  otherwise a disagreement.
- Coders can add constructs outside the codebook (tagged "new") and describe
  them on the final screen; the descriptions travel in their coding file
  (`kind = construct` rows) and in a separate `new_constructs` CSV, both
  downloaded together as a zip. The adjudicator can add constructs too.
- Auto-save starts from the click that picks the coder's name (browsers only
  open the save dialog from a click), and resumes with that same click on
  reopening.
- Blinding: coders appear as Coder A, B, C… in Adjudicate; real names only in
  exports.
- One project page for every coder: each picks their slot on opening and sees
  only their range.
- Agreement only over documents finished by two or more coders; method Cohen
  (2 coders), Fleiss (more, all shared documents with the same number of
  coders), else the mean of pairwise Cohen.
- Documents seen by one coder are accepted unreviewed (source "single coder"),
  with an option to review them.
- An unfinished document is missing, not 0, for agreement and the matrix.
- Changing the project mid-study: each document has its own hash and
  constructs are identified by name. A coder file is rejected only if it
  belongs to another project; documents whose text changed are skipped; a
  renamed construct shows up as "not in the codebook".
- A new version of the tool: export the project file and open it in the newer
  page; progress is keyed by project, not by tool version.
- Context columns are shown to coders but not markable; a title can be put
  before the text at import.
