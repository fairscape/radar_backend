"""Offline tests for modules 3-5 (seed input, interest store, dedupe, cold-start session, web API).
No network, no GPU: lookup and the encoders are replaced by fakes. Run: run.sh tests.test_coldstart"""
import datetime as dt, json, os, sys, numpy as np
from .. import config, paper, sources, embed, seeds, dedupe, coldstart
from ..store import papers as store, interests

FAILS = []
def ok(c, msg):
    if not c: FAILS.append(msg); print("FAIL", msg)

def P(pmid, title, abstract="", doi="", types=()):
    return paper.make("pubmed", pmid, ids={"pmid": pmid, **({"doi": doi} if doi else {})}, title=title, abstract=abstract,
                      journal="J Test", date="2026-12-11", types=types)

# ---------------- input parsing (user 12-13) ----------------
pm, do, pr = seeds.parse("43172874\n43100673\n")
ok(pm == ["43172874", "43100673"] and not do and not pr, "all-numeric input = PMIDs")
pm, do, pr = seeds.parse("PMID 43172874\n10.1101/gr.282259.126\n43100673\npmid:12\nhttps://pubmed.ncbi.nlm.nih.gov/555/\nhello")
ok(pm == ["PMID 43172874", "pmid:12", "https://pubmed.ncbi.nlm.nih.gov/555/"] and do == ["10.1101/gr.282259.126"], f"mixed input {pm} {do}")
ok([l for l, _ in pr] == ["43100673", "hello"], f"a bare number in mixed input is not guessed {pr}")
ok(seeds.parse("PMID 0123")[2], "an invalid PMID after the prefix is reported")
ok(seeds.parse("\n".join(["1"] * 300))[2], "too many lines")
ok(seeds.parse("doi.org/10.1234/ABC")[1] == ["doi.org/10.1234/ABC"], "doi.org link")

# preview with a fake lookup: every line ends as a paper or a problem
A = P("43172874", "Diffusion models for gene regulation design", "abc", doi="10.1101/gr.282259.126")
B = P("43100673", "A preprint about single cell atlases", "def")
class FakeSrc:
    NAME = "pubmed"
    def lookup(self, pmids=(), dois=()):
        got = {"43172874": A, "43100673": B}
        found, resolved, missing, errors = [], {}, [], []
        for x in pmids:
            if x in got: found.append(got[x]); resolved[x] = x
            elif x == "999": errors.append([x, "查询失败，请重试"])
            else: missing.append(x)
        for x in dois:
            if paper.norm_doi(x) == "10.1101/gr.282259.126": found.append(A); resolved[x] = "43172874"
            else: missing.append(x)
        return {"found": found, "resolved": resolved, "missing": missing, "errors": errors}
    def keep(self, p): return not (set(p["types"]) & {"Published Erratum"})
real_enabled = sources.enabled
sources.enabled = lambda: [FakeSrc()]
r = seeds.preview("PMID 43172874\n10.1101/gr.282259.126\nPMID 43100673\nPMID 777\nPMID 999")
ok([p["key"] for p in r["papers"]] == ["pubmed:43172874", "pubmed:43100673"], "same paper by PMID and DOI listed once")
ok(sorted(l for l, _ in r["problems"]) == ["PMID 777", "PMID 999"], f"missing and failed lines reported as typed {r['problems']}")

# ---------------- interest store ----------------
U = 7
slug = interests.create(U, "Gene regulation design", [A, B, A])
ok(slug == "gene-regulation-design" and len(interests.seeds(U, slug)) == 2, "seeds unique by key")
for bad in [("", [A]), ("x", []), ("Gene regulation design", [A]), ("糖尿病 2", [A]), ("CRISPR 筛选", [A]), ("2", [A])]:
    try: interests.create(U, *bad); ok(False, f"create should refuse {bad[0]!r}")
    except interests.InterestError: pass
ok(interests.list_all(8) == [], "another user sees nothing")
ok(interests.slugify("x" * 45 + " alpha") != interests.slugify("x" * 45 + " beta"), "long names that share 40 characters stay distinct")
for bad_slug in ["../x", "A", ""]:
    try: interests.get(U, bad_slug); ok(False, f"bad slug {bad_slug!r}")
    except interests.InterestError: pass
try: interests.seeds(0, slug); ok(False, "user id 0")
except interests.InterestError: pass

# ---------------- dedupe ----------------
ix = dedupe.Index([A])
ok(ix.why(A) == "same record", "same record")
ok(ix.why(P("1", "Other title entirely different here", doi="10.1101/gr.282259.126")) == "same doi", "other record, same DOI")
ok(ix.why(P("2", "Diffusion Models for Gene-Regulation Design!")) == "same title", "same title, different record")
ok(ix.why(P("3", "Correction")) is None and dedupe.Index([P("4", "Correction")]).why(P("3", "Correction")) is None, "short titles never match")
ok(ix.why(B) is None, "unrelated paper passes")

# ---------------- cold-start session (fake day + fake encoder) ----------------
d = dt.date(2026, 12, 11)
day_papers = [P(str(43300000 + i), f"Candidate paper number {i} on some topic", f"abs {i}") for i in range(30)]
day_papers.append(P("43172874", "Diffusion models for gene regulation design", "abc", doi="10.1101/gr.282259.126"))  # a seed again
day_papers.append(P("43399999", "Correction to: something about candidate papers", "x", types=["Published Erratum"]))
store.write_day("pubmed", d, day_papers, {"source": "pubmed", "date": d.isoformat(), "expected": len(day_papers), "complete": True,
                                          "fetch_complete": True, "deficit": {}, "clean": True})
def fake_encode(model, papers):
    """deterministic: seeds A,B map to axis 0; candidate i gets cos = 1 - i/40 to axis 0 (model-dependent shift)"""
    out = []
    for p in papers:
        v = np.zeros(embed.DIMS[model], np.float32)
        if p["ids"]["pmid"] in ("43172874", "43100673"): v[0] = 1
        else:
            i = int(p["ids"]["pmid"]) - 43300000
            c = max(-1.0, min(1.0, 1 - i / 40 - (0.02 if model == "medcpt" else 0)))
            v[0] = c; v[1] = np.sqrt(1 - c * c)
        out.append(v)
    return np.stack(out) if out else np.zeros((0, embed.DIMS[model]), np.float32)
embed._encode = fake_encode
TH = {m: 0.89 for m in embed.MODELS}      # off the exact score values (float32)
try: coldstart.session(U, slug, d, TH); ok(False, "H1: the page must not compute a day's vectors")
except embed.NotReady: pass
# H1: several threads asking for the same new day -> one computation, no error
import threading
calls = []; errs = []
embed._encode = lambda m, ps: (calls.append((m, len(ps))), fake_encode(m, ps))[1]
def grab():
    try: embed.day_vectors("specter2", "pubmed", d)
    except Exception as e: errs.append(repr(e))
ts = [threading.Thread(target=grab) for _ in range(4)]; [t.start() for t in ts]; [t.join() for t in ts]
ok(not errs and [c for c in calls if c[0] == "specter2"] == [("specter2", len(day_papers))], f"H1: one computation per day, no error {calls} {errs}")
embed._encode = fake_encode
for m in embed.MODELS: embed.day_vectors(m, "pubmed", d)           # what update.py does after ingest
s = coldstart.session(U, slug, d, TH)
keys = [x["key"] for x in s["items"]]
ok("pubmed:43172874" not in keys, "a seed in the day is never recommended")
ok("pubmed:43399999" not in keys, "an erratum is never a candidate")
ok(all(s["stats"][m]["picked"] is None for m in embed.MODELS), "M2: per-encoder counts hidden before everything is labeled")
pk = coldstart._compute(U, slug, d, {"specter2": 0.89, "medcpt": 0.89, "gte_large": 0.96})[0]
ok([len(pk[m]) for m in embed.MODELS] == [5, 4, 2], f"each encoder uses its own threshold {[len(pk[m]) for m in embed.MODELS]}")
ok(len(keys) == 5 and len(set(keys)) == 5, "union of encoders, each paper once")
ok(all("score" not in x and "model" not in x for x in s["items"]), "blind: no score or encoder per paper")
ok(keys == [x["key"] for x in coldstart.session(U, slug, d, TH)["items"]], "the shuffled order is stable")
ok(not s["done"] and s["results"] is None, "results hidden until everything is labeled")
ok(os.path.exists(os.path.join(config.DATA, "emb", "specter2", d.isoformat(), "pubmed.npz")), "day vectors cached on disk")
calls = []
embed._encode = lambda m, ps: (calls.append(len(ps)), fake_encode(m, ps))[1]
coldstart._CACHE.clear(); coldstart.session(U, slug, d, TH)
ok(sum(calls) == 2 * len(embed.MODELS), f"reload embeds only the seeds, not the day again {calls}")
try: coldstart.label(U, slug, d, "pubmed:43300020", 1, TH); ok(False, "M2: a paper not on the current list cannot be labeled")
except interests.InterestError: pass
by_rank = sorted(keys)                       # candidate i has PMID 43300000+i, so sorted keys = rank order
coldstart.label(U, slug, d, by_rank[0], 1, TH)
sl = coldstart.session(U, slug, d, {m: 0.5 for m in embed.MODELS})
ok(sl["locked"] and [x["key"] for x in sl["items"]] == keys and sl["stats"]["specter2"]["threshold"] == 0.89, "M2: after the first label the day's thresholds and list are locked")
try: coldstart.label(U, slug, d, "pubmed:43300008", 1, {m: 0.5 for m in embed.MODELS}); ok(False, "M2: other thresholds cannot add a paper to a locked day")
except interests.InterestError: pass
for k in by_rank[1:]: coldstart.label(U, slug, d, k, 1 if k in by_rank[:2] else 0, TH)   # ranks 0,1 interested
s2 = coldstart.session(U, slug, d, TH)
R = s2["results"]
ok(s2["done"] and R["specter2"] == {"shown": 5, "interested": 2, "precision": 0.4} and R["medcpt"] == {"shown": 4, "interested": 2, "precision": 0.5},
   f"results once all labeled {R}")
ok(s2["stats"]["specter2"]["picked"] == 5 and s2["stats"]["medcpt"]["picked"] == 4, "per-encoder counts shown when done")
ok(all(x["label"] is not None for x in s2["items"]), "labels shown on the same day")
try: coldstart.label(U, slug, d, "pubmed:1", 1, TH); ok(False, "label outside the day's candidates")
except interests.InterestError: pass
# the candidate list is frozen at first open: a record added to the day later never shows up (review 4 M1)
store.write_day("pubmed", d, day_papers + [P("43300100", "Late paper nearly identical to the seeds", "z")],
                {"source": "pubmed", "date": d.isoformat(), "expected": len(day_papers) + 1, "complete": True,
                 "fetch_complete": True, "deficit": {}, "clean": True})
def late_enc(model, papers):
    v = fake_encode(model, [p for p in papers if p["ids"]["pmid"] != "43300100"])
    return np.concatenate([v, np.eye(1, embed.DIMS[model], dtype=np.float32)]) if any(p["ids"]["pmid"] == "43300100" for p in papers) else v
embed._encode = late_enc; coldstart._CACHE.clear()
for m in embed.MODELS: embed.day_vectors(m, "pubmed", d)
s2b = coldstart.session(U, slug, d, TH)
ok("pubmed:43300100" not in [x["key"] for x in s2b["items"]] and s2b["done"], "a late record never enters a frozen day; results unchanged")
ok(s2b["results"] == s2["results"], "results identical after the day changed in the store")
embed._encode = fake_encode
# labeled on another day -> skipped there, and does not take a slot
d2 = dt.date(2026, 12, 10)
store.write_day("pubmed", d2, [dict(p, date=d2.isoformat()) for p in day_papers[:10]],
                {"source": "pubmed", "date": d2.isoformat(), "expected": 10, "complete": True, "fetch_complete": True, "deficit": {}, "clean": True})
for m in embed.MODELS: embed.day_vectors(m, "pubmed", d2)
p3 = coldstart._compute(U, slug, d2, {m: 0.79 for m in embed.MODELS})[0]   # candidates 0-8 pass; 0-4 were labeled on 12-11
ok(not set(keys) & set(p3["specter2"]) and len(p3["specter2"]) == 4, f"papers labeled on another day skipped, slots refilled {p3['specter2']}")
try: coldstart.label(U, slug, d2, keys[0], 1, {m: 0.5 for m in embed.MODELS}); ok(False, "a paper labeled on 12-11 cannot be labeled on 12-10")
except interests.InterestError: pass
twin = P("43399998", "Diffusion models for gene regulation design", "other text")   # a seed's title under another PMID
store.write_day("pubmed", d2, [dict(p, date=d2.isoformat()) for p in day_papers[:10] + [twin]],
                {"source": "pubmed", "date": d2.isoformat(), "expected": 11, "complete": True, "fetch_complete": True, "deficit": {}, "clean": True})
import shutil; shutil.rmtree(os.path.join(config.DATA, "coldstart", "frozen")); coldstart._CACHE.clear()
embed._encode = lambda m, ps: np.stack([np.eye(1, embed.DIMS[m], dtype=np.float32)[0] if p["ids"]["pmid"] == "43399998" else fake_encode(m, [p])[0] for p in ps])
for m in embed.MODELS: embed.day_vectors(m, "pubmed", d2)
ok("pubmed:43399998" not in coldstart._compute(U, slug, d2, {m: 0.5 for m in embed.MODELS})[2], "a seed's title twin with another PMID is skipped in the session")
# freeze without any lock: a record added to 12-10 after it was first opened stays out
late2 = P("43399997", "Late arrival on the tenth that matches the seeds", "q")
store.write_day("pubmed", d2, [dict(p, date=d2.isoformat()) for p in day_papers[:10] + [twin, late2]],
                {"source": "pubmed", "date": d2.isoformat(), "expected": 12, "complete": True, "fetch_complete": True, "deficit": {}, "clean": True})
embed._encode = lambda m, ps: np.stack([np.eye(1, embed.DIMS[m], dtype=np.float32)[0] if p["ids"]["pmid"] in ("43399998", "43399997") else fake_encode(m, [p])[0] for p in ps])
for m in embed.MODELS: embed.day_vectors(m, "pubmed", d2)
coldstart._CACHE.clear()
ok("pubmed:43399997" not in coldstart._compute(U, slug, d2, {m: 0.5 for m in embed.MODELS})[2], "M1: frozen day ignores a later record (no lock involved)")
# a locked day keeps its list even when a later label elsewhere would now exclude one of its papers
tw = P("43399996", day_papers[0]["title"], "same title as a paper labeled on 12-11")
store.write_day("pubmed", d2, [dict(p, date=d2.isoformat()) for p in day_papers[:10] + [twin, late2, tw]],
                {"source": "pubmed", "date": d2.isoformat(), "expected": 13, "complete": True, "fetch_complete": True, "deficit": {}, "clean": True})
for m in embed.MODELS: embed.day_vectors(m, "pubmed", d2)
shutil.rmtree(os.path.join(config.DATA, "coldstart", "frozen", "2026-12-10.json"), ignore_errors=True)
os.remove(os.path.join(config.DATA, "coldstart", "frozen", "2026-12-10.json")); coldstart._CACHE.clear()
before = [x["key"] for x in coldstart.session(U, slug, d, TH)["items"]]
interests.set_label(U, slug, dict(day_papers[0], key="pubmed:43399995", ids={"pmid": "43399995"}, title=day_papers[0]["title"]), 0, "2026-12-01")
ok([x["key"] for x in coldstart.session(U, slug, d, TH)["items"]] == before, "M2: a locked day keeps its list after a later label elsewhere")
embed._encode = fake_encode
embed._encode = fake_encode
ok([x.isoformat() for x in coldstart.days()] == ["2026-12-11", "2026-12-10"], "days newest first")

# ---------------- web API (TestClient, fake identity) ----------------
from fastapi.testclient import TestClient
from ..web import app as web
web.user_id = lambda req: U if req.headers.get("cookie") == "s=1" else (_ for _ in ()).throw(web.HTTPException(401, "请先在测试站登录"))
web.app.dependency_overrides = {}
c = TestClient(web.app, base_url="http://127.0.0.1:8051")
ok(c.get("/coldstart/").status_code == 200 and "冷启动推荐" in c.get("/coldstart/").text, "page served")
ok(c.get("/coldstart/api/interests").status_code == 401, "no login -> 401")
h = {"cookie": "s=1"}
ok(c.get("/coldstart/api/interests", headers=h).json()[0]["slug"] == slug, "list interests")
ok(c.post("/coldstart/api/label", headers=h, json={"slug": slug, "day": "2026-12-11", "key": keys[0], "label": 1}).status_code == 403, "write without Origin refused")
ho = dict(h, origin="http://127.0.0.1:8051")
ok(c.post("/coldstart/api/label", headers=ho, json={"slug": slug, "day": "2026-12-11", "key": keys[0], "label": 1, "thresholds": TH}).status_code == 200, "write from the page")
d3 = dt.date(2026, 12, 9)
store.write_day("pubmed", d3, [dict(p, date=d3.isoformat()) for p in day_papers[:3]],
                {"source": "pubmed", "date": d3.isoformat(), "expected": 3, "complete": True, "fetch_complete": True, "deficit": {}, "clean": True})
ok(c.post("/coldstart/api/session", headers=h, json={"slug": slug, "day": "2026-12-09"}).status_code == 503, "H1: a day without vectors -> 503, not computed by the page")
ok(c.post("/coldstart/api/label", headers=ho, json={"slug": slug, "day": "2026-12-11", "key": keys[0], "label": 2}).status_code == 400, "bad label")
ok(c.post("/coldstart/api/session", headers=h, json={"slug": slug, "day": "2026-12-01"}).status_code == 400, "a day without data")
ok(c.post("/coldstart/api/session", headers=h, json={"slug": "nope", "day": "2026-12-11"}).status_code == 400, "unknown interest")
ok(c.post("/coldstart/api/session", headers=h, json={"slug": slug, "day": "2026-12-11", "thresholds": {"specter2": "x"}}).status_code == 400, "bad threshold")
r = c.post("/coldstart/api/session", headers=h, json={"slug": slug, "day": "2026-12-10"}).json()
ok(all(r["stats"][m]["threshold"] == 0.95 for m in embed.MODELS), "default threshold 0.95 on a day not yet locked")
r = c.post("/coldstart/api/session", headers=h, json={"slug": slug, "day": "2026-12-11", "thresholds": {m: 0.5 for m in embed.MODELS}}).json()
ok(r["locked"] and r["stats"]["specter2"]["threshold"] == 0.89, "a locked day keeps its thresholds through the API")
r = c.post("/coldstart/api/interests", headers=ho, json={"name": "Second", "text": "PMID 43100673\nPMID 777"})
ok(r.status_code == 400 and "777" in r.json()["detail"], "save refused while a line is unresolved")
r = c.post("/coldstart/api/interests", headers=ho, json={"name": "Second", "text": "PMID 43100673"})
ok(r.status_code == 200 and r.json()["slug"] == "second", "save from the page")

sources.enabled = real_enabled
print("cold start: ALL CHECKS PASSED" if not FAILS else f"cold start: {len(FAILS)} FAILED"); sys.exit(1 if FAILS else 0)
