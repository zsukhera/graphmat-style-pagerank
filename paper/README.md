# Research paper, first draft

`draft/manuscript.md` is the paper and the only file to edit. `GraphMat_PageRank_Paper_Draft1.pdf` is a two-column rendering of it for reading.

The draft is not ready for submission. No source and no claim has been verified by a human author yet, and the checks below fail on purpose until that is done.

## How the draft was made

Two tools were used.

- **claude-scientific-writer** (`scientific-writing` skill). It supplied the workspace in `draft/`, the rule that every factual or numeric statement carries a claim marker tied to evidence, and the local checks.
- **paper-orchestra**. Its pipeline (outline, plots, literature, section writing, refinement) needs a Gemini or OpenAI API key and none was available, so its stages were followed by hand. `raw_materials/` holds the two input files it expects and `outline.json` is the outline in its format.

Reference metadata was checked against Crossref (21 DOIs) and arXiv (3 records) on 21 December 2026. That confirms the entries exist as cited. It does not confirm that each source says what the paper claims it says; a human has to open the source for that.

## Files

| Path | What it is |
|---|---|
| `draft/manuscript.md` | The paper, with claim and evidence markers |
| `draft/source_manifest.json` | The 49 sources (E ids): 31 papers, software and web pages, and 18 project files (results, logs, code) |
| `draft/claims.csv` | One row per claim (C ids), written by `tools/registry.py` |
| `draft/authorship.json`, `draft/manuscript_manifest.json` | Authorship and declaration records, to be completed by the authors |
| `draft/consistency_manifest.json`, `draft/reporting_coverage.json` | Left as the skill scaffolded them; not filled in |
| `raw_materials/idea_sparse.md`, `raw_materials/experimental_log.md` | paper-orchestra inputs |
| `outline.json` | Outline in paper-orchestra's format |
| `tools/registry.py` | Numbers new claims, rebuilds the reference list and `claims.csv` |
| `tools/render.py`, `tools/docgen.py` | Markdown to .docx (python-docx) |

## Editing

1. Edit `draft/manuscript.md`. Keep each paragraph on one line. End a new factual or numeric paragraph with `[claim:C000] [evidence:E031]` (the ids of the sources that support it); cite literature as `[@E001]`.
2. From `paper/`, run `python tools/registry.py`, then `python tools/render.py`, then convert the .docx to PDF with LibreOffice: `soffice --headless --convert-to pdf GraphMat_PageRank_Paper_Draft1.docx`.

## Checks

Run from `paper/draft/`, with `S` set to the skill's `scripts` folder:

```
python $S/validate_manifest.py source_manifest.json --kind source
python $S/check_references.py source_manifest.json
python $S/audit_claims.py manuscript.md claims.csv source_manifest.json
python $S/lint_manuscript.py manuscript.md --manifest manuscript_manifest.json
python $S/validate_authorship.py authorship.json
```

State on 21 December 2026: the first two pass. `audit_claims` reports no structural problem (every numeric line is tagged, every claim has registered evidence) and fails only because sources and claims are unverified. The linter fails only on the confidentiality and policy review, and the authorship check on approvals, CRediT roles and declarations. All of these are for the authors to complete.

On 31 December 2026 section 7, on BFS and SSSP, was added from the lab result files, with five new project sources (E045 to E049) and 19 new claims (13 in the text, 6 for tables and figures). The checks were run again with the same outcome.

## To verify a claim

Open the source named in `source_manifest.json`, confirm it supports the statement, set that source's `verification` to `verified` with your name and the date, and set the claim's `verification_status` in `claims.csv` to `verified`. `registry.py` resets a claim to `unverified` when its text changes.

## Known gaps

- The roofline in section 6.6 uses a theoretical bandwidth roof (89.6 GB/s). `bench/bandwidth.cpp` measures the real one and has not been run on the lab machine.
- Funding, competing interests and ethics statements are not written.
- No target venue has been chosen, so no venue template or page limit has been applied.
- `outline.json` and `raw_materials/` describe the PageRank study only. They were not updated for the BFS and SSSP section.
- The BFS and SSSP lines of the author-contribution statement come from the commit history. The authors have not agreed them yet.

## Running paper-orchestra itself

With an API key in `paper-orchestra/.env`:

```
python paper_writing_cli.py --raw_materials_dir <repo>/paper/raw_materials --latex_template_dir templates/cvpr2025 --output_dir <somewhere>
```

It writes LaTeX; a LaTeX installation is needed to compile it. Its literature stage adds citations found by web search, which need the same human verification as the ones here.
