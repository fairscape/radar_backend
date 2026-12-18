"""Fill the daily paper store from the enabled sources.

  python -m pipeline.ingest backfill --from 2026-12-02 --to 2026-12-11
  python -m pipeline.ingest daily        # each enabled source, every missing day up to LAG days ago (UTC)

A day is complete when the source's fetch was complete. An incomplete day is fetched again on every run, and the
source is given the papers already stored so it downloads only what is still missing.
A small, stable gap is accepted (flagged accepted_deficit): the same deficit on MAX_SAME_SHORT runs in a row, each run
clean (no request failed), something stored, and at most ACCEPT_SHARE of the expected records missing. A large gap or a
gap seen with request failures is never accepted (user 12-14). A failed day (any error) is reported and left for the
next run; it never stops the run.
Daily mode first re-counts the last RECHECK complete days and refetches a day whose count changed (late records)."""
import argparse, datetime as dt, json, sys, time
from . import http, sources
from .store import papers as store

LAG = 2                      # PubMed's Entrez day is US Eastern; leave the last 2 days for the next run
RECHECK = 7
MAX_SAME_SHORT = 3
ACCEPT_SHARE = 0.01

def settle(src, d, meta, stored):
    try: prev = store.read_meta(src, d) or {}
    except store.StoreError: prev = {}
    # a run that had request failures breaks the streak: its deficit may be caused by the failures
    mark = json.dumps(meta["deficit"], sort_keys=True) if meta["clean"] else "unclean"
    hist = [h for h in (prev.get("deficit_history") or []) if isinstance(h, str)] + [mark]
    meta["deficit_history"] = hist[-10:]; meta["attempts"] = prev.get("attempts", 0) + 1
    meta["complete"] = bool(meta["fetch_complete"])
    gap = meta["expected"] - stored
    if (not meta["complete"] and stored > 0 and meta["clean"] and 0 < gap <= max(1, ACCEPT_SHARE * meta["expected"])
            and len(hist) >= MAX_SAME_SHORT and len(set(hist[-MAX_SAME_SHORT:])) == 1):
        meta["complete"] = True; meta["accepted_deficit"] = meta["deficit"]
    return meta

def recheck(src, d1, log=print):
    for k in range(RECHECK):
        d = d1 - dt.timedelta(days=k)
        if not store.is_complete(src.NAME, d): continue
        m = store.read_meta(src.NAME, d)
        try:
            now = src.count_day(d)
            if now != m["expected"]:
                m["complete"] = False; m["recheck"] = {"was": m["expected"], "now": now}
                m["deficit_history"] = []; m["attempts"] = 0     # the old history was about the old count
                store.write_day(src.NAME, d, store.read_day(src.NAME, d), m)
                log(f"{src.NAME} {d} count {m['recheck']['was']} -> {now}: refetch")
        except Exception as e:                             # any problem with one day only skips that day
            log(f"{src.NAME} {d} recheck failed: {type(e).__name__}: {e}")

def run(srcs, d0, d1, log=print):
    failed = []
    for src in srcs:
        d = d0
        while d <= d1:
            if not store.is_complete(src.NAME, d):
                t = time.time()
                try:
                    previous = []
                    try:                                                  # an incomplete day: keep what is stored
                        if store.read_meta(src.NAME, d) is not None: previous = store.read_day(src.NAME, d)
                    except store.StoreError as e: log(f"{src.NAME} {d} stored day unreadable, fetching all: {e}")
                    papers, meta = src.fetch_day(d, previous=previous)
                    missing = [k for k in sources.META_KEYS if k not in meta]
                    if missing: raise TypeError(f"source {src.NAME} breaks the interface: meta lacks {missing}")
                    meta = store.write_day(src.NAME, d, papers, settle(src.NAME, d, meta, len(papers)))
                except Exception as e:                     # H4: any error only fails this day; the next run retries it
                    failed.append((src.NAME, d)); log(f"{src.NAME} {d} FAILED: {type(e).__name__}: {e}")
                    d += dt.timedelta(days=1); continue
                log(f"{src.NAME} {d} stored {meta['stored']} / expected {meta['expected']} complete {meta['complete']} "
                    f"({time.time() - t:.0f}s) requests {http.COUNT}")
            d += dt.timedelta(days=1)
    return failed

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["backfill", "daily"])
    ap.add_argument("--from", dest="d0"); ap.add_argument("--to", dest="d1")
    a = ap.parse_args(argv)
    last = dt.datetime.now(dt.timezone.utc).date() - dt.timedelta(days=LAG)
    srcs = sources.enabled()
    with store.writer_lock():
        if a.mode == "backfill":
            d0 = dt.date.fromisoformat(a.d0); d1 = min(dt.date.fromisoformat(a.d1), last) if a.d1 else last
        else:
            known = [d for s in srcs for d in store.days(s.NAME)]
            d0, d1 = (min(known) if known else last), last
            for s in srcs: recheck(s, d1)
        failed = run(srcs, d0, d1)
    print("done", http.COUNT, "failed days:", failed)
    return 1 if failed else 0

if __name__ == "__main__":
    sys.exit(main())
