# Coding tool

A single HTML file for human coding studies: set up a project, have each coder
mark passages with the constructs of a codebook, measure their agreement, and
adjudicate passage by passage. It runs in the browser from your own computer:
no server, no installation, and **no data leaves the computer** (the page makes
no network requests).

Download [`coding_tool.html`](coding_tool.html) and open it in Chrome or Edge.

## Workflow

1. **Project** (the coordinator)
   - Load the texts: a CSV with one row per document (pick the id and text
     columns, optional context columns shown to coders, and an optional title to
     put before the text), or a folder of `.txt` / `.docx` files (one document
     per file; the file name is the id).
   - Load the codebook: a CSV with `name`, `definition` and optionally
     `examples`, or one construct per line as `Name: definition`.
   - Say how many coders there are and give each one a range of documents,
     "from document N to M". Overlapping ranges are coded by more than one
     coder; agreement is measured there.
   - Click **Download project page** and send that `.html` file to every coder.
2. **Code** (each coder)
   - Open the project page and pick your name. You see only your documents.
     In Chrome/Edge, picking your name also asks where to keep your work, and
     the page saves to that file after every change (reopening the page
     resumes it with the same click).
   - Select a passage, type the construct, press <kbd>Enter</kbd>. If no
     construct of the codebook fits, type a new one: it is tagged **new**. A
     mark can be changed, commented on or deleted; each document can carry a
     note.
   - Click **Done, next document**. Only finished documents count.
   - After the last document, a final screen lists the new constructs to
     describe and downloads everything in one file
     (`coding_<name>_<date>.zip`: the coding and `new_constructs_…csv`; just
     the CSV when there are no new constructs). Send that file to the
     coordinator. **Continue from my coding file**
     (in the instructions) loads that file back, for example in another browser.
3. **Adjudicate** (the coordinator or an adjudicator, in the project page)
   - Add the coders' files (the `.zip` or `.csv` from the Code tab). New
     constructs show the coders' descriptions. Files from another project are rejected;
     documents whose text changed are skipped and named.
   - Read the agreement table, then adjudicate. Overlapping marks of the same
     construct are merged into one passage. Passages marked by some coders but
     not all are the disagreements to decide; passages marked by all coders are
     listed apart for optional review. Coders are shown as Coder A, B, C…;
     their names stay hidden unless you click **Show the coders' names**.
   - If a coder's file is replaced or another coder is added after you decided
     a document, and its passages change, that document is reopened.
   - Export the **adjudication sheet** (every decision, to continue later or to
     archive) and the **final codes**.

Codings made outside the tool (for example a spreadsheet per research
assistant) can be imported in the Adjudicate tab: one row per coding
(document, construct, quote) or one column per construct (cells with quotes,
or 1/0). Quotes are located in the text and widened to whole words; quotes
that cannot be found are kept and listed last.

## Files

| File | Columns |
| --- | --- |
| Coder's coding (Code tab) | `project_id, doc_id, doc_hash, coder_slot, coder, kind, construct, start, end, quote, comment, doc_done, doc_note, marked_at`. One `doc` row per assigned document, one `mark` row per mark. |
| Marks export | `doc_id, coder, construct, start, end, quote, comment` |
| Matrix export | `doc_id, coder,` one 0/1 column per construct (finished documents only) |
| Adjudication sheet | `doc_id, construct, quote, entry, marked_by, final, decided, doc_done, marked_text, comment, adjudicator, decided_at` |
| Final codes | `doc_id, construct, start, end, quote, source`; or a document × construct 0/1 matrix; or JSON |
| Agreement table | `construct, method, n, prevalence, percent_agreement, pabak, kappa` |

`start` and `end` are character offsets (JavaScript string indices) into the
document text after normalization (line endings to `\n`, Unicode NFC), and
`quote` is always `text[start:end]`. `source` in the final codes is
`all coders`, `adjudicated`, `single coder` (documents only one coder saw,
accepted unless reviewed), `pending: ceiling` (not decided yet: kept), `added`
or `new construct`.

## Agreement

Units are document × construct pairs over the documents that two or more
coders finished. A coder scores 1 for a construct in a document if they marked
it at least once there.

- Two coders: Cohen's kappa, PABAK (2·p<sub>o</sub> − 1) and percent agreement.
- More coders, all shared documents with the same number of coders: Fleiss'
  kappa; percent agreement is Fleiss' P̄.
- Otherwise: the mean over coder pairs of Cohen's kappa, percent agreement and
  PABAK.

Kappa is shown as "—" when chance agreement is 1 (for example, nobody used the
construct).

## Browsers and storage

Progress is kept in the browser (localStorage). In Chrome and Edge,
**Auto-save to a file** writes the work to a file after every change and
resumes after reopening the page. If the file holds work the page does not
have (for example, the browser's storage was full), the page does not
overwrite it: it offers **Load it and resume**. If the coordinator fixes a
text in a newer project page, marks on that document follow their quote and
the document goes back to "not done". Safari and Firefox lack that API: use the
download buttons often. A newer copy of the tool can take an existing project
with **Export project file** / **Open a project file**.

## Development

The page is built from `src/` (no dependencies; Node 22+):

```bash
cd tools/coding_tool
node build.mjs                      # writes coding_tool.html
node --test "test/*.test.mjs"       # unit tests
node test/e2e/run.mjs               # end-to-end tests in headless Chrome (set CHROME to its path if needed)
```

`src/core/` holds the logic (tested in Node); `src/ui/` the three tabs. The
build concatenates the modules into one script, so top-level names must be
unique across files (the build checks). Design notes: [`docs/design.md`](docs/design.md).
