# pipeline — modular paper pipeline for the interest experiments

Part of the radar_backend repository since 2026-12-18 (before: ~/bioxplorer_eval/pipeline). The backend's cold-start
mode (`rag_lib/coldstart.py`) imports it from the repository root, or from `RADAR_PIPELINE_SRC` if set. The encoders
are in `encoders.py` (a copy of the separability study's `embed.py`).

Development phase: PubMed only (`config.SOURCES = ["pubmed"]`). Adding bioRxiv/medRxiv later = one module in
`sources/` with the same interface + its name in `config.SOURCES`; no other module changes.

| module | job | knows about |
|---|---|---|
| `config.py` | data root, enabled sources | nothing |
| `http.py` | every HTTP request: per-site spacing, bulk vs interactive profile, NotFound vs FetchError, no URL in errors | nothing |
| `paper.py` | the paper record; DOI/PMID/title normalisation (done once, when a record is made) | nothing |
| `sources/` | one module per source: `fetch_day`, `count_day`, `lookup`, `keep`; `sources.get(name)` checks the interface | http, paper |
| `store/papers.py` | daily store `papers/daily/<date>/<source>.jsonl.gz` + meta; validates on write and read | paper |
| `ingest.py` | fills the store from the enabled sources (backfill / daily, recheck, shortfall rule) | sources, store |
| `store/interests.py` | (module 3) `users/<user>/interests/<interest>/seeds.json`, `labels.jsonl` | paper |
| `versions.py` | (module 2) all identifiers of one work (OpenAlex), called when a seed is saved | http, paper |
| `dedupe.py` | (module 3) exclusion index from seeds + labels; used when recommending | paper |
| `embed.py`, `snapshot.py` | (module 4) vectors with text-hash cache; frozen snapshot with full re-embed check | store, paper |
| `engine.py`, `app.py`, `page.html` | (module 5) sessions and the labelling page; read only the snapshot and interest store | snapshot, store, dedupe |

Data: `$PIPELINE_DATA` (default `/bigtemp/nkw3mr/radar_deployment/eval_data/pipeline`).
Tests: `PIPELINE_DATA=<scratch under /bigtemp> python -m pipeline.tests.test_module1` (offline; real PubMed replies in `tests/fixtures`).
