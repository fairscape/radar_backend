"""Real-path check of module 1: the new PubMed module's store vs the old ingest corpus, day by day.
Same PMIDs? Same title/abstract/journal/types/langs? DOI the same after normalisation? Same keep decision?
Differences are expected only where PubMed changed since the old fetch (late records, edited records); they are listed.
  python -m pipeline.tests.compare_old_corpus 2026-12-02 2026-12-11"""
import datetime as dt, gzip, json, sys
from ..paper import norm_doi
from ..sources import pubmed
from ..store import papers as store
OLD_DROP_PT = {"Erratum", "Published Erratum", "Comment", "Editorial", "Letter", "News", "Retraction of Publication",
               "Retraction Notice", "Expression of Concern", "Biography", "Portrait", "Obituary", "Interview"}   # the old corpus rule

OLD = "/bigtemp/nkw3mr/radar_deployment/corpus/pubmed/{y}/{d}.jsonl.gz"
DROP_PT = OLD_DROP_PT
def old_keep(r): return bool(r["abstract"]) and not (set(r["types"]) & DROP_PT) and (not r["langs"] or "eng" in r["langs"])

def main(a, b):
    d, end = dt.date.fromisoformat(a), dt.date.fromisoformat(b)
    tot = {"old": 0, "new": 0, "both": 0, "field_diff": 0, "keep_diff": 0}
    while d <= end:
        old = {r["pmid"]: r for r in (json.loads(l) for l in gzip.open(OLD.format(y=d.year, d=d), "rt", encoding="utf-8"))}
        new = {p["ids"]["pmid"]: p for p in store.read_day("pubmed", d)}
        both = old.keys() & new.keys(); diffs = {}
        for k in both:
            o, n = old[k], new[k]
            for f, ov, nv in [("title", o["title"], n["title"]), ("abstract", o["abstract"], n["abstract"]),
                              ("journal", o["journal"], n["journal"]), ("types", sorted(o["types"]), n["types"]),
                              ("langs", sorted(o["langs"]), n["langs"]), ("doi", norm_doi(o["doi"]), n["ids"].get("doi", ""))]:
                if ov != nv: diffs.setdefault(f, []).append(k)
        kd = [k for k in both if old_keep(old[k]) != pubmed.keep(new[k])]
        m = store.read_meta("pubmed", d)
        print(f"{d} old {len(old)} new {len(new)} (expected {m['expected']}, complete {m['complete']}) "
              f"only_old {len(old.keys() - new.keys())} only_new {len(new.keys() - old.keys())} "
              f"field diffs {({f: len(v) for f, v in diffs.items()})} keep diffs {len(kd)} added_date_differs {m['added_date_differs']}")
        for f, v in diffs.items():
            k = v[0]; print(f"   e.g. {f} PMID {k}: old {str(old[k].get(f, old[k].get('doi')))[:90]!r} | new {str(new[k].get(f, new[k]['ids'].get('doi')))[:90]!r}")
        if old.keys() - new.keys(): print("   only in old e.g.", sorted(old.keys() - new.keys())[:5])
        tot["old"] += len(old); tot["new"] += len(new); tot["both"] += len(both)
        tot["field_diff"] += len({k for v in diffs.values() for k in v}); tot["keep_diff"] += len(kd)
        d += dt.timedelta(days=1)
    print("TOTAL", tot)

if __name__ == "__main__":
    main(*sys.argv[1:3])
