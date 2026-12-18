"""Data for the module-1 inspection page: per-day counts, a fixed sample of stored papers per day,
and every paper whose text/types changed between the old corpus fetch and the new module's fetch.
  python -m pipeline.viz.module1_data OUT_DIR"""
import collections, datetime as dt, gzip, json, os, random, sys
from ..paper import norm_doi
from ..sources import pubmed
from ..store import papers as store
OLD_DROP_PT = {"Erratum", "Published Erratum", "Comment", "Editorial", "Letter", "News", "Retraction of Publication",
               "Retraction Notice", "Expression of Concern", "Biography", "Portrait", "Obituary", "Interview"}   # the old corpus rule

OLD = "/bigtemp/nkw3mr/radar_deployment/corpus/pubmed/{y}/{d}.jsonl.gz"
NONPAPER = {"Published Erratum", "Erratum", "Retraction Notice", "Retraction of Publication", "Expression of Concern"}
CUT = 700

def flags(p):
    f = []
    if not p["abstract"]: f.append("无摘要")
    if p["langs"] and "eng" not in p["langs"]: f.append("非英文")
    if not pubmed.keep(p): f.append("不进候选池（勘误/撤稿类）")
    elif set(p["types"]) & OLD_DROP_PT: f.append("社论/信件/评论类")
    if "Preprint" in p["types"]: f.append("预印本记录")
    if "doi" not in p["ids"]: f.append("无 DOI")
    if any(l["type"] in ("UpdateIn", "UpdateOf") for l in p["links"]): f.append("有版本链接")
    if p["status"] == "book": f.append("书籍类")
    return f

def slim(p):
    return {"pmid": p["ids"]["pmid"], "doi": p["ids"].get("doi", ""), "title": p["title"], "abstract": p["abstract"][:CUT],
            "abstract_len": len(p["abstract"]), "journal": p["journal"], "types": p["types"], "langs": p["langs"], "online_date": p["online_date"],
            "links": [f"{l['type']} {l['pmid']}" for l in p["links"]], "flags": flags(p)}

def main(out):
    days, sample, diffs = [], [], []
    for d in store.days("pubmed"):
        m = store.read_meta("pubmed", d); ps = store.read_day("pubmed", d)
        fc = collections.Counter(f for p in ps for f in flags(p))
        days.append({"date": d.isoformat(), "expected": m["expected"], "stored": m["stored"], "books": m.get("book_records", 0), "pool": sum(1 for p in ps if pubmed.keep(p)), "missing": m["deficit"]["missing"] + m["deficit"]["unreadable"], "accepted": "accepted_deficit" in m,
                     "complete": m["complete"], "flags": dict(fc)})
        rnd = random.Random(f"module1|{d}")
        pick = rnd.sample(ps, min(200, len(ps)))
        flagged = [p for p in ps if set(flags(p)) & {"不进候选池（勘误/撤稿类）", "预印本记录", "有版本链接", "无 DOI", "书籍类"}]
        seen = set()
        for p in pick + flagged:
            if p["key"] in seen: continue
            seen.add(p["key"]); sample.append(dict(slim(p), date=d.isoformat(), sampled=p in pick))
        old = {r["pmid"]: r for r in (json.loads(l) for l in gzip.open(OLD.format(y=d.year, d=d), "rt", encoding="utf-8"))}
        for p in ps:
            o = old.get(p["ids"]["pmid"])
            if not o: continue
            ch = [f for f, a, b in [("标题", o["title"], p["title"]), ("摘要", o["abstract"], p["abstract"]),
                                    ("类型", sorted(o["types"]), p["types"]), ("DOI", norm_doi(o["doi"]), p["ids"].get("doi", ""))] if a != b]
            if ch:
                diffs.append({"date": d.isoformat(), "pmid": p["ids"]["pmid"], "changed": ch,
                              "old": {"title": o["title"], "abstract": o["abstract"][:CUT], "types": sorted(o["types"]), "doi": norm_doi(o["doi"])},
                              "new": {"title": p["title"], "abstract": p["abstract"][:CUT], "types": p["types"], "doi": p["ids"].get("doi", "")}})
    os.makedirs(out, exist_ok=True)
    json.dump({"days": days, "papers": sample, "diffs": diffs, "abstract_cut": CUT}, open(f"{out}/data.json", "w"), ensure_ascii=False)
    print("days", len(days), "papers", len(sample), "diffs", len(diffs), "bytes", os.path.getsize(f"{out}/data.json"))

if __name__ == "__main__":
    main(sys.argv[1])
