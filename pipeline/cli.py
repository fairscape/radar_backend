"""Small tool for looking at module 1 by hand.

  python -m pipeline.cli days                       which days are in the store, counts, completeness
  python -m pipeline.cli day 2026-12-11             one day: counts by keep rule, publication types
  python -m pipeline.cli show 43172874 [2026-12-11] one stored record (searches the store if no day given)
  python -m pipeline.cli lookup 43172874 10.1021/acs.jcim.6c02173 ...   ask PubMed now (seed lookup path)"""
import collections, datetime as dt, json, sys
from . import sources
from .paper import norm_doi, norm_pmid
from .store import papers as store

def main(cmd, *args):
    pm = sources.get("pubmed")
    if cmd == "days":
        for d in store.days("pubmed"):
            m = store.read_meta("pubmed", d)
            print(d, f"stored {m['stored']:>5}  expected {m['expected']:>5}  books {m.get('book_records', '-')}  complete {m['complete']}")
    elif cmd == "day":
        ps = store.read_day("pubmed", dt.date.fromisoformat(args[0]))
        kept = [p for p in ps if pm.keep(p)]
        print(f"stored {len(ps)}  kept by rule {len(kept)}  no abstract {sum(1 for p in ps if not p['abstract'])}  "
              f"preprint records {sum(1 for p in ps if 'Preprint' in p['types'])}  with version links "
              f"{sum(1 for p in ps if any(l['type'] in ('UpdateIn', 'UpdateOf') for l in p['links']))}")
        print("top types:", collections.Counter(t for p in ps for t in p["types"]).most_common(10))
    elif cmd == "show":
        days = [dt.date.fromisoformat(args[1])] if len(args) > 1 else store.days("pubmed")
        for d in days:
            for p in store.read_day("pubmed", d):
                if p["ids"].get("pmid") == args[0]:
                    print(json.dumps(p, ensure_ascii=False, indent=1)); return
        print("not in the store")
    elif cmd == "lookup":
        pmids = [a for a in args if norm_pmid(a)]; dois = [norm_doi(a) for a in args if not norm_pmid(a)]
        bad = [a for a in args if not norm_pmid(a) and not norm_doi(a)]
        r = pm.lookup(pmids=pmids, dois=[d for d in dois if d])
        for p in r["found"]: print("found  ", p["ids"].get("pmid"), p["ids"].get("doi", ""), p["types"], p["title"][:80])
        for x in r["missing"]: print("missing", x)
        for x, e in r["errors"]: print("error  ", x, e)
        for x in bad: print("not an id", x)
    else: print(__doc__)

if __name__ == "__main__":
    main(*(sys.argv[1:] or ["help"]))
