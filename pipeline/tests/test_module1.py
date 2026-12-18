"""Module 1 (paper format, PubMed source, daily store, ingest runner, http) - offline.
Real PubMed replies recorded in fixtures/ (articles, a book chapter, an <eFetchResult><ERROR> reply, an empty reply);
the network is never used (eutils is replaced; http is tested on a local server).
Run:  pipeline/run.sh tests.test_module1"""
import datetime as dt, gzip, http.server, json, os, re, sys, threading, xml.etree.ElementTree as ET
assert os.environ.get("PIPELINE_DATA", "").startswith("/bigtemp/"), "set PIPELINE_DATA to a scratch dir under /bigtemp"
from .. import config, http as H, paper, sources, ingest
from ..sources import pubmed
from ..store import papers as store

FX = os.path.join(os.path.dirname(__file__), "fixtures")
def fx(name): return open(f"{FX}/{name}", "rb").read()
N = [0]
def ok(cond, what):
    N[0] += 1
    if not cond: print("FAIL", what); sys.exit(1)
def raises(exc, f, what):
    try: f()
    except exc: ok(True, what); return
    except Exception as e: ok(False, f"{what}: raised {type(e).__name__}: {e}")
    ok(False, f"{what}: did not raise")

ART = {k: re.search(rb"<PubmedArticle>.*</PubmedArticle>", fx(f"efetch_{k}.xml"), re.S).group(0) for k in ("43100673", "43146497", "43172874")}
BOOK = re.search(rb"<PubmedBookArticle>.*</PubmedBookArticle>", fx("efetch_book_20301295.xml"), re.S).group(0)
def el(xml): return ET.fromstring(xml)
def wrap(*xs): return b'<?xml version="1.0"?><PubmedArticleSet>' + b"".join(xs) + b"</PubmedArticleSet>"
def synth(pmid):
    """a distinct article: the DiffEvol record with another PMID and DOI"""
    return ART["43172874"].replace(b">43172874<", f">{pmid}<".encode()).replace(b"10.1101/gr.282259.126", f"10.1234/t{pmid}".encode())

# ---------------- paper.py ----------------
for raw, want in [("doi: 10.1101/2025.11.27.25341118", "10.1101/2025.11.27.25341118"),
                  ("https://doi.org/10.64898/2026.03.31.714140v2", "10.64898/2026.03.31.714140"),
                  ("https://www.doi.org/10.1021/ACS.JCIM.6C02173", "10.1021/acs.jcim.6c02173"),
                  ("10.1021%2Facs.jcim.6c02173", "10.1021/acs.jcim.6c02173"),              # whole DOI with "/" encoded
                  ("https://doi.org/10.1021%2Facs.jcim.6c02173", "10.1021/acs.jcim.6c02173"),
                  ("10.1234/a%2541", "10.1234/a%2541"),                                      # M4: a real "%" is kept
                  ("https://doi.org/10.1234/a%2541", "10.1234/a%41"),                         # a link is decoded once
                  ("(10.1101/gr.282259.126).", "10.1101/gr.282259.126"),                     # CSHL journal DOI: no version strip
                  ("dx.doi.org/10.1016/j.biopsych.2026.03.354", "10.1016/j.biopsych.2026.03.354"),
                  ("10.1101/2024.12.10.24318788v3", "10.1101/2024.12.10.24318788"),
                  ("10.1101/123456v2", "10.1101/123456"),                                    # L3: old bioRxiv form
                  ("2024", ""), ("10.12/x", ""), ("", ""), (None, "")]:
    got = paper.norm_doi(raw)
    ok(got == want, f"norm_doi {raw!r} -> {got!r}, want {want!r}")
    ok(paper.norm_doi(got) == got, f"M4: norm_doi is idempotent on {got!r}")
ok(paper.norm_pmid(43172874) == "43172874" and paper.norm_doi(12) == "", "LOW: non-string inputs do not crash")
for raw, want in [("43172874", "43172874"), (" 39484409 ", "39484409"), ("0123", ""), ("１２３", ""), ("12a", ""), ("1234567890", "")]:
    ok(paper.norm_pmid(raw) == want, f"norm_pmid {raw!r}")
ok(paper.norm_title("Müller <i>β</i>-cells &amp; X") == paper.norm_title("Muller β-cells & X"), "norm_title accents/html")
good = paper.make("pubmed", "1", ids={"pmid": "1", "doi": "10.1234/x"}, title="T", abstract="A")
for bad in [dict(good, extra=1), dict(good, key="biorxiv:1"), dict(good, date="12/02/2026"), dict(good, online_date="2026-1-5"),
            dict(good, ids={"doi": "DOI:10.1234/X"}), dict(good, title="changed")]:
    raises(ValueError, lambda: paper.validate(bad), "validate rejects a malformed record")

# ---------------- parse: articles, book, broken record ----------------
p, added = pubmed.parse(el(ART["43100673"]))
ok("Preprint" in p["types"] and p["ids"]["doi"] == "10.64898/2026.11.17.767434", "preprint record ids/types")
ok({"type": "UpdateIn", "pmid": "43146497"} in p["links"], "preprint UpdateIn link")
ok(p["online_date"] == "2026-11-25", f"online date from ArticleDate: {p['online_date']}")
q, _ = pubmed.parse(el(ART["43146497"]))
ok({"type": "UpdateOf", "pmid": "43100673"} in q["links"] and "Preprint" not in q["types"], "journal UpdateOf link")
g, added = pubmed.parse(el(ART["43172874"]))
ok(g["ids"]["doi"] == "10.1101/gr.282259.126" and g["types"] == ["Journal Article"], "DiffEvol is a journal article")
ok(added == "2026-12-11" and g["date"] == "2026-12-11", "added date from History (pubmed status)")
ok("pubmed" not in g["ids"] and g["ids"]["pmid"] == "43172874", "ids: pmid kept, duplicate 'pubmed' id dropped")
ok(pubmed.parse(el(ART["43172874"]), date="2026-12-10")[0]["date"] == "2026-12-10", "fetch day overrides added date")
xh = re.sub(rb'<PubMedPubDate PubStatus="pubmed">.*?</PubMedPubDate>', b"", ART["43172874"], flags=re.S)
xh = re.sub(rb'(<PubMedPubDate PubStatus="entrez"><Year>2026</Year><Month>12</Month><Day>)11', rb"\g<1>10", xh)
ok(pubmed.parse(el(xh))[1] == "2026-12-10", "falls back to the entrez date when there is no pubmed date")
x = ART["43172874"].decode()
x_noid = re.sub(r'<ArticleId IdType="doi">[^<]*</ArticleId>', "", x)
eloc = re.search(r'<ELocationID EIdType="doi"[^>]*>[^<]*</ELocationID>', x_noid)
ok(eloc is not None, "fixture has an ELocationID DOI")
ok(pubmed.parse(el(x_noid.encode()))[0]["ids"].get("doi") == "10.1101/gr.282259.126", "DOI from ELocationID")
x_bad = x_noid.replace(eloc.group(0), re.sub(r'\s*ValidYN="[YN]"', '', eloc.group(0)).replace('EIdType="doi"', 'EIdType="doi" ValidYN="N"', 1))
ok("doi" not in pubmed.parse(el(x_bad.encode()))[0]["ids"], "ELocationID ValidYN=N ignored")
x_mal = x.replace('<ArticleId IdType="doi">10.1101/gr.282259.126</ArticleId>', '<ArticleId IdType="doi">not a doi</ArticleId>')
ok(pubmed.parse(el(x_mal.encode()))[0]["ids"].get("doi") == "10.1101/gr.282259.126", "L1: malformed ArticleId DOI falls back to ELocationID")
b, badded = pubmed.parse(el(BOOK))
ok(b["status"] == "book" and b["ids"]["pmid"] == "20301295" and b["ids"].get("bookaccession") == "NBK1116", "book record parsed")
ok(b["journal"].startswith("GeneReviews") and b["title"] and badded == "1993-01-01", f"book title/journal/date {b['title'][:40]!r} {badded}")
broken = re.sub(rb"<Article[ >].*</Article>", b"", ART["43172874"], flags=re.S)
try: pubmed.parse(el(broken)); ok(False, "broken record parsed")
except ValueError as e: ok("43172874" in str(e), f"H4: a broken record is a ValueError that names the PMID: {e}")
ok(pubmed.record_pmid(el(broken)) == "43172874" and pubmed.record_pmid(el(BOOK)) == "20301295", "record_pmid works on broken/book")

# ---------------- keep rule (user 12-13: everything except notices) ----------------
ok(pubmed.keep(g) and pubmed.keep(p) and pubmed.keep(b), "keep article, preprint record, book")
ok(pubmed.keep(dict(g, abstract="")) and pubmed.keep(dict(g, langs=["ger"])) and pubmed.keep(dict(g, types=["Letter"])), "keep no-abstract, non-English, letter")
ok(pubmed.keep(dict(g, types=["Journal Article", "Retracted Publication"])), "keep a retracted paper itself")
for t in ("Published Erratum", "Retraction Notice", "Expression of Concern", "Retraction of Publication", "Erratum"):
    ok(not pubmed.keep(dict(g, types=["Journal Article", t])), f"drop {t}")

# ---------------- source registry ----------------
ok(sources.get("pubmed") is pubmed, "registry gives pubmed")
raises(KeyError, lambda: sources.get("biorxiv"), "biorxiv is not enabled")

# ---------------- fake E-utilities ----------------
def es_reply(count, idlist=(), qk="1", **extra):
    r = {"count": str(count), "webenv": "W", "querykey": qk, "idlist": list(idlist)}; r.update(extra)
    return json.dumps({"esearchresult": r}).encode()
ERRBODY = fx("efetch_error.xml"); EMPTY = fx("efetch_absent.xml")
real_eutils = pubmed.eutils
LOG = []
def fake(script):
    def f(tool, profile="bulk", **p):
        LOG.append((tool, dict(p)))
        r = script(tool, p)
        if isinstance(r, Exception): raise r
        return r
    pubmed.eutils = f

class Day:
    """a fake PubMed day. esearch: count + PMID list (honours [uid] ranges and the LIMIT like PubMed's retmax);
    efetch by id: the records asked for, except PMIDs in `never` (PubMed does not return them) and batches that
    `fail(ids)` turns into an error reply. `count_extra` inflates the top-level count (the day changed meanwhile)."""
    def __init__(self, recs, never=(), fail=None, count_extra=0):
        self.recs = recs; self.never = set(never); self.fail = fail; self.count_extra = count_extra; self.asked = []
    def __call__(self, tool, p):
        if tool == "esearch":
            ids = list(self.recs)
            for lo, hi in re.findall(r"(\d+):(\d+)\[uid\]", p["term"]): ids = [x for x in ids if int(lo) <= int(x) <= int(hi)]
            n = len(ids) + (self.count_extra if "[uid]" not in p["term"] else 0)
            return es_reply(n, ids[:int(p.get("retmax", 0))])
        ids = p["id"].split(","); self.asked.append(ids)
        if self.fail and self.fail(ids): return ERRBODY
        return wrap(*[self.recs[x] for x in ids if x in self.recs and x not in self.never])

def recs_of(n, start=43200000, extra=()):
    r = {str(start + i): synth(start + i) for i in range(n)}
    for k, v in extra: r[k] = v
    return r

day = dt.date(2026, 12, 11)
pubmed.BATCH = 4
pubmed.time.sleep = lambda s: None
THREE = {"43100673": ART["43100673"], "43146497": ART["43146497"], "43172874": ART["43172874"]}
fake(Day(THREE))
papers, meta = pubmed.fetch_day(day)
ok(len(papers) == 3 and meta["fetch_complete"] and meta["clean"] and meta["deficit"]["missing"] == [], f"simple day complete {meta['deficit']}")
ok(all(x["date"] == "2026-12-11" for x in papers), "fetch_day dates")
ok(meta["added_date_differs"] == 2, f"added_date_differs {meta['added_date_differs']}")

D11 = Day(recs_of(10, extra=[("20301295", BOOK)])); fake(D11)
papers, meta = pubmed.fetch_day(day)
ok(len(papers) == 11 and meta["fetch_complete"] and meta["book_records"] == 1, f"batches + book stored {len(papers)}")
ok([len(x) for x in D11.asked] == [4, 4, 3], f"downloads by PMID in batches of BATCH {D11.asked}")
ok(next(x for x in papers if x["status"] == "book")["date"] == "2026-12-11", "book record dated the fetch day")

# a day above LIMIT: split by PMID range, never overlapping (M-2)
pubmed.LIMIT = 10
fake(Day(recs_of(25)))
papers, meta = pubmed.fetch_day(day)
ok(len(papers) == 25 and meta["fetch_complete"] and meta["parts_add_up"] and len(meta["parts"]) >= 3, f">LIMIT split by PMID range {meta['parts']}")
ok(len({p["key"] for p in papers}) == 25, "no PMID twice")
fake(Day(recs_of(25), count_extra=1))       # the day grew between the list calls: the parts do not add up
papers, meta = pubmed.fetch_day(day)
ok(not meta["parts_add_up"] and not meta["fetch_complete"] and not meta["clean"], "parts that do not add up -> incomplete, not clean")
pubmed.LIMIT = 10000

# an error reply (HTTP 200 + <ERROR>) for one batch on the first pass only -> asked again in the same run, complete
first = [True]
def once(ids):
    if first[0] and "43200004" in ids: first[0] = False; return True
fake(Day(recs_of(10), fail=once))
papers, meta = pubmed.fetch_day(day)
ok(len(papers) == 10 and meta["fetch_complete"] and meta["request_errors"] == 1 and not meta["clean"], "H1: an <ERROR> batch is retried in the run")
# every batch an error -> nothing stored, deficit names every PMID
fake(Day(recs_of(10), fail=lambda ids: True))
papers, meta = pubmed.fetch_day(day)
ok(papers == [] and not meta["fetch_complete"] and len(meta["deficit"]["missing"]) == 10 and not meta["clean"], "whole day failing -> 0 stored, all missing")
# an unreadable record -> named in the deficit, the rest stored
R = recs_of(5); R["43200002"] = broken.replace(b">43172874<", b">43200002<")
fake(Day(R))
papers, meta = pubmed.fetch_day(day)
ok(len(papers) == 4 and meta["deficit"]["unreadable"] == ["43200002"] and meta["clean"], f"unreadable named {meta['deficit']}")
# a rerun downloads only what is missing
D = Day(recs_of(10), never={"43200003", "43200007"}); fake(D)
papers, meta = pubmed.fetch_day(day)
ok(len(papers) == 8 and meta["deficit"]["missing"] == ["43200003", "43200007"], "two PMIDs PubMed does not return")
D2 = Day(recs_of(10)); fake(D2)
papers2, meta2 = pubmed.fetch_day(day, previous=papers)
ok(sorted(x for b in D2.asked for x in b) == ["43200003", "43200007"], f"rerun asks only for the missing PMIDs {D2.asked}")
ok(len(papers2) == 10 and meta2["fetch_complete"] and meta2["kept_from_previous"] == 8 and meta2["downloaded_now"] == 2, "rerun completes the day")
ok([p["key"] for p in papers2] == [f"pubmed:{43200000 + i}" for i in range(10)], "papers kept in PubMed's list order")
fake(lambda tool, p: Day(recs_of(3))(tool, p) if tool == "esearch" else
     wrap(*[synth(int(x)) for x in p["id"].split(",")], synth(43299999)))          # PubMed also sends one we did not ask for
papers4, _ = pubmed.fetch_day(day)
ok(sorted(p["ids"]["pmid"] for p in papers4) == ["43200000", "43200001", "43200002"], "a record we did not ask for is not stored")
old = [dict(papers[0], key="pubmed:1", ids={"pmid": "1"})]
fake(Day(recs_of(3)))
papers3, meta3 = pubmed.fetch_day(day, previous=old)
ok(meta3["dropped_not_listed"] == 1 and all(p["key"] != "pubmed:1" for p in papers3), "a stored paper no longer listed for the day is dropped")

for reply in [b"<html>proxy</html>", json.dumps({"esearchresult": {"ERROR": "backend down", "count": "0"}}).encode(),
              json.dumps({"esearchresult": {"count": "3"}}).encode(), json.dumps({"esearchresult": {"count": "3", "idlist": ["1"]}}).encode(),
              json.dumps([1, 2]).encode(), json.dumps({}).encode()]:
    fake(lambda tool, p, r=reply: r)
    raises(H.FetchError, lambda: pubmed.fetch_day(day), f"H4: esearch reply {reply[:50]!r} -> FetchError")
fake(Day({}))
ok(not pubmed.fetch_day(day)[1]["fetch_complete"], "a day of 0 records is never complete")
fake(lambda tool, p: json.dumps({"esearchresult": {"count": "0", "idlist": []}}).encode())
ok(pubmed.count_day(day) == 0, "M4: a 0-hit esearch (no webenv needed) is fine")

# ---------------- lookup ----------------
def lookup_script(tool, p):
    if tool == "esearch":
        term = p["term"]
        if "10.1101/gr.282259.126" in term: return es_reply(1, ["43172874"])
        if "10.1234/two" in term: return es_reply(2, ["1", "2"])
        if "10.1234/down" in term: return H.FetchError("PubMed esearch: failed after 2 tries (timeout)")
        if "10.1234/wrong" in term: return es_reply(1, ["43146497"])
        if "10.1234/gone" in term: return es_reply(1, ["43999999"])
        if "10.1234/html" in term: return b"<html>"
        if "10.1234/absent" in term:     # PubMed's real reply for a DOI it does not have (recorded 12-13)
            return json.dumps({"esearchresult": {"count": "0", "idlist": [], "warninglist": {"phrasesignored": [],
                   "quotedphrasesnotfound": ['"10.1234/absent"[aid]'], "outputmessages": ["No items found."]}}}).encode()
        return es_reply(0)
    out = []
    for i in p["id"].split(","):
        if i in ART: out.append(ART[i])
        if i == "20301295": out.append(BOOK)
        if i == "43555555": out.append(broken.replace(b">43172874<", b">43555555<"))
    return wrap(*out)
fake(lookup_script)
r = pubmed.lookup(pmids=["43100673", "99999999", " 20301295 ", "43555555", "abc", "43172874"],
                  dois=["10.1101/GR.282259.126", "https://doi.org/10.1234/none", "10.1234/two", "10.1234/down", "10.1234/wrong",
                        "10.1234/absent", "10.1234/gone", "10.1234/html", "not-a-doi"])
found = sorted(x["ids"]["pmid"] for x in r["found"]); errs = dict(r["errors"])
ok(found == ["20301295", "43100673", "43172874"], f"found {found}")
ok(r["resolved"].get("10.1101/GR.282259.126") == "43172874" and r["resolved"].get("43172874") == "43172874",
   f"M2/M3: two inputs for one PMID both resolved, upper-case DOI normalised {r['resolved']}")
ok(r["resolved"].get(" 20301295 ") == "20301295", "M3 + H2: PMID with spaces normalised; a book record is found")
ok(sorted(r["missing"]) == sorted(["99999999", "https://doi.org/10.1234/none", "10.1234/absent"]), f"missing {r['missing']}")
ok(set(errs) == {"43555555", "abc", "10.1234/two", "10.1234/down", "10.1234/wrong", "10.1234/gone", "10.1234/html", "not-a-doi"}, f"errors {sorted(errs)}")
ok("无法读取" in errs["43555555"], "H2: an unreadable record is an error, not missing")
ok("取不到" in errs["10.1234/gone"], "a DOI PubMed resolved but efetch did not return -> error, not missing")
ok("重试" in errs["10.1234/down"] and "重试" in errs["10.1234/html"], "failures say try again")
r = pubmed.lookup(pmids=["99999999", "99999999", "43100673", "43100673"])
ok(r["missing"] == ["99999999"] and list(r["resolved"]) == ["43100673"], f"LOW: an input typed twice is reported once {r}")
def cut(tool, p):                    # a batch reply cut short: only the first record; single-ID asks answer properly
    ids = p["id"].split(",")
    if len(ids) > 1: return wrap(ART[ids[0]])
    return wrap(ART[ids[0]]) if ids[0] in ART else EMPTY
fake(cut)
r = pubmed.lookup(pmids=["43100673", "43146497", "43172874", "99999999"])
ok(sorted(r["resolved"].values()) == ["43100673", "43146497", "43172874"] and r["missing"] == ["99999999"], f"M3: cut-short batch re-asked one by one {r['missing']}")
fake(lambda tool, p: wrap(ART["43100673"]) if "," in p["id"] else ERRBODY)
r = pubmed.lookup(pmids=["43100673", "43146497"])
ok(r["missing"] == [] and dict(r["errors"]).get("43146497") == "查询失败，请重试", "M3: a failed single re-ask is an error, not missing")
fake(lambda tool, p: ERRBODY)
r = pubmed.lookup(pmids=["43100673"])
ok(r["missing"] == [] and r["errors"] and r["errors"][0][0] == "43100673", "H1: an <ERROR> reply is an error, never missing")
fake(lambda tool, p: EMPTY)
r = pubmed.lookup(pmids=["43100673"])
ok(r["missing"] == ["43100673"] and not r["errors"], "an empty <PubmedArticleSet> means missing")
fake(lambda tool, p: H.FetchError("PubMed efetch: failed"))
r = pubmed.lookup(pmids=["43100673"])
ok(r["missing"] == [] and r["errors"], "efetch failure is an error, never missing")
pubmed.eutils = real_eutils

# ---------------- store ----------------
config.DATA = os.environ["PIPELINE_DATA"]
d = dt.date(2026, 12, 11)
fake(Day(THREE))
papers, meta = pubmed.fetch_day(d)
m = store.write_day("pubmed", d, papers, dict(meta, complete=True))
ok(store.read_day("pubmed", d) == papers and m["stored"] == 3 and store.is_complete("pubmed", d), "store round trip")
ok(store.days("pubmed") == [d], "store days")
for bad, why in [(papers + papers[:1], "duplicate"), ([dict(papers[0], date="2026-12-10")], "wrong date")]:
    raises(store.StoreError, lambda: store.write_day("pubmed", dt.date(2026, 12, 9), bad, {}), f"store rejects {why}")
f, _ = store._paths("pubmed", d)
with gzip.open(f, "wt") as gz:
    for x in papers[:2]: gz.write(json.dumps(x) + "\n")
raises(store.StoreError, lambda: store.read_day("pubmed", d), "truncated file")
with open(f, "wb") as fh: fh.write(b"not gzip")
raises(store.StoreError, lambda: store.read_day("pubmed", d), "L2: garbage file -> StoreError")
os.remove(f); ok(not store.is_complete("pubmed", d), "L2: data file gone -> not complete")
store.write_day("pubmed", d, papers, dict(meta, complete=True)); ok(store.is_complete("pubmed", d), "rewritten day complete")
with open(f, "ab") as fh: fh.write(b"x")
ok(not store.is_complete("pubmed", d), "LOW: a data file that changed size after the meta -> not complete (refetched)")
raises(store.StoreError, lambda: store.read_day("pubmed", dt.date(2026, 1, 1)), "missing day")
with store.writer_lock():
    raises(store.StoreError, lambda: store.writer_lock().__enter__(), "second writer")

# ---------------- ingest runner (with the real fetch_day against a fake PubMed) ----------------
quiet = lambda *a: None
class Src:
    """the real PubMed source, against a fake that can change between runs"""
    NAME = "pubmed"
    def __init__(self, fakes): self.fakes = fakes
    def fetch_day(self, d, previous=()):
        f = self.fakes[d]
        if isinstance(f, Exception): raise f
        fake(f); return pubmed.fetch_day(d, previous=previous)
    def count_day(self, d): return 3
d1, d2, d3, d4 = (dt.date(2026, 12, k) for k in (1, 2, 3, 4))
fakes = {d1: H.FetchError("down"), d2: Day(THREE), d3: KeyError("querykey"), d4: Day(THREE)}
failed = ingest.run([Src(fakes)], d1, d4, log=quiet)
ok(failed == [("pubmed", d1), ("pubmed", d3)] and store.read_meta("pubmed", d1) is None, f"H4: failed days reported, run continues {failed}")
ok(store.is_complete("pubmed", d2) and store.is_complete("pubmed", d4), "the days around failures are fetched")

def runs(d, f, n):
    for _ in range(n): ingest.run([Src({d: f})], d, d, log=quiet)
    return store.read_meta("pubmed", d)
# M-1: a day where every request fails is never accepted, however often it is run
dA = dt.date(2026, 11, 20)
m = runs(dA, Day(recs_of(200), fail=lambda ids: True), 5)
ok(not m["complete"] and m["stored"] == 0 and m["attempts"] == 5, "M-1: an all-error day is never accepted")
# a large stable gap (PubMed never returns 30 of 200) is never accepted; reruns ask only for those 30
dB = dt.date(2026, 11, 21); never = {str(43200000 + i) for i in range(30)}
m = runs(dB, Day(recs_of(200), never=never), 4)
ok(not m["complete"] and m["stored"] == 170, "large stable gap (15%) never accepted")
DB = Day(recs_of(200), never=never); runs(dB, DB, 1)
ok({x for b in DB.asked for x in b} == never, f"a rerun of an incomplete day asks only for the missing PMIDs ({len(DB.asked)} requests)")
# a small stable gap with clean runs is accepted on the third run and names the PMIDs
dC = dt.date(2026, 11, 22)
m = runs(dC, Day(recs_of(200), never={"43200007"}), 2)
ok(not m["complete"], "small gap not accepted after 2 runs")
m = runs(dC, Day(recs_of(200), never={"43200007"}), 1)
ok(m["complete"] and m["accepted_deficit"]["missing"] == ["43200007"] and m["stored"] == 199, f"small stable gap accepted on run 3 {m.get('accepted_deficit')}")
# a small gap is not accepted when a run had request failures (its gap may come from them)
dD = dt.date(2026, 11, 23); flaky = lambda ids: "43200100" in ids      # one batch of 4 always fails: gap 5 of 1000 (<1%)
m = runs(dD, Day(recs_of(1000), never={"43200007"}, fail=flaky), 4)
ok(not m["complete"] and m["stored"] == 996, f"a small gap seen with request failures is not accepted {m['stored']}")
m = runs(dD, Day(recs_of(1000), never={"43200007"}), 3)
ok(m["complete"] and m["stored"] == 999, "once runs are clean the small gap is accepted")
dG = dt.date(2026, 11, 26); only7 = lambda ids: "43200007" in ids   # the same 1-PMID gap, first seen in runs with failures
pubmed.BATCH = 1                                                     # so the failing request holds only that PMID
m = runs(dG, Day(recs_of(200), never={"43200007"}, fail=only7), 3)
ok(not m["complete"] and m["deficit"]["missing"] == ["43200007"] and not m["clean"], "same gap in unclean runs")
m = runs(dG, Day(recs_of(200), never={"43200007"}), 1)
ok(not m["complete"], "unclean runs do not count toward the 3-in-a-row streak")
m = runs(dG, Day(recs_of(200), never={"43200007"}), 2)
ok(m["complete"], "accepted after 3 clean runs")
pubmed.BATCH = 4
# a gap that changes between runs is not accepted
dE = dt.date(2026, 11, 24)
for k in range(4): ingest.run([Src({dE: Day(recs_of(200), never={str(43200010 + k)})})], dE, dE, log=quiet)
mE = store.read_meta("pubmed", dE)
ok(mE["complete"] and mE["stored"] == 200 and "accepted_deficit" not in mE and mE["attempts"] == 2, f"a changing gap fills itself in on the next run (not accepted) {mE['attempts']}")
# an unreadable record that stays unreadable is a small stable gap
dF = dt.date(2026, 11, 25); R = recs_of(200); R["43200005"] = broken.replace(b">43172874<", b">43200005<")
m = runs(dF, Day(R), 3)
ok(m["complete"] and m["accepted_deficit"]["unreadable"] == ["43200005"], "a persistently unreadable record is accepted as a named gap")
calls_before = len(LOG); ingest.run([Src({dF: Day(R)})], dF, dF, log=quiet)
ok(not [t for t, p in LOG[calls_before:]], "a complete day is not fetched again")
class Recount(Src):
    def count_day(self, d): return 99
ingest.recheck(Recount({}), d2, log=quiet)
mm = store.read_meta("pubmed", d2)
ok(not store.is_complete("pubmed", d2) and mm["recheck"]["now"] == 99 and mm["deficit_history"] == [] and mm["attempts"] == 0, "recheck reopens, history reset (L4)")
DR = Day(dict(THREE, **recs_of(2, start=43500000))); ingest.run([Src({d2: DR})], d2, d2, log=quiet)
ok(store.is_complete("pubmed", d2) and sorted(x for b in DR.asked for x in b) == ["43500000", "43500001"], "a reopened day downloads only the new PMIDs")
class BadCount(Src):
    def count_day(self, d): raise ValueError("odd reply")
ingest.recheck(BadCount({}), d4, log=quiet)
ok(store.is_complete("pubmed", d4), "H4: a recheck error leaves the day alone and does not stop")
class NoKeys(Src):
    def fetch_day(self, d, previous=()):
        ps, m = super().fetch_day(d, previous); m.pop("clean"); return ps, m
d5 = dt.date(2026, 12, 5)
failed = ingest.run([NoKeys({d5: Day(THREE)})], d5, d5, log=quiet)
ok(failed == [("pubmed", d5)] and store.read_meta("pubmed", d5) is None, "a source whose meta lacks interface keys fails that day clearly")
# review 3: a damaged or older-format meta never blocks a day or the run
dH, dI = dt.date(2026, 11, 27), dt.date(2026, 11, 28)
runs(dH, Day(THREE), 1); runs(dI, Day(THREE), 1)
open(store._paths("pubmed", dH)[1], "w").write("{trunc")
mI = store.read_meta("pubmed", dI); mI.pop("stored"); mI.pop("keys_sha1"); mI["complete"] = False; mI["deficit_history"] = [{"old": 1}]
json.dump(mI, open(store._paths("pubmed", dI)[1], "w"))
ok(not store.is_complete("pubmed", dH) and dH in store.days("pubmed"), "a damaged meta: day not complete but still listed")
failed = ingest.run([Src({dH: Day(THREE), dI: Day(THREE)})], dH, dI, log=quiet)
ok(failed == [] and store.is_complete("pubmed", dH) and store.is_complete("pubmed", dI), f"damaged / old meta -> day fetched again {failed}")
# a day under 100 records with one PMID that never comes back is accepted (gap <= max(1, 1%))
dJ = dt.date(2026, 11, 29)
m = runs(dJ, Day(recs_of(50), never={"43200001"}), 3)
ok(m["complete"] and m["stored"] == 49, "a 1-PMID gap on a small day is accepted after 3 clean runs")
pubmed.eutils = real_eutils

# ---------------- http (local server) ----------------
class Hd(http.server.BaseHTTPRequestHandler):
    hits = {}
    def do_GET(self):
        path = self.path.split("?")[0]; Hd.hits[path] = Hd.hits.get(path, 0) + 1
        self.send_response({"/ok": 200, "/nf": 404, "/bad": 400, "/err": 500, "/rate": 429}[path]); self.end_headers(); self.wfile.write(b"hello")
    def log_message(self, *a): pass
srv = http.server.HTTPServer(("127.0.0.1", 0), Hd); threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{srv.server_port}"
H.PROFILES["test"] = {"timeout": 5, "tries": 3, "backoff": 0}
ok(H.get(base + "/ok", profile="test", pause=0) == b"hello", "http ok")
for path, exc, tries in [("/nf", H.NotFound, 1), ("/bad", H.FetchError, 1), ("/err", H.FetchError, 3), ("/rate", H.FetchError, 3)]:
    try: H.get(f"{base}{path}?api_key=SECRET", profile="test", pause=0); ok(False, f"{path} no error")
    except exc as e:
        ok("SECRET" not in str(e) and "api_key" not in str(e), f"error text leaks the URL: {e}")
        ok(Hd.hits[path] == tries, f"{path}: {Hd.hits[path]} tries, want {tries}")
ok(not isinstance(H.FetchError("x"), H.NotFound), "a failure is never NotFound")
srv.shutdown()
# ---- read-time fixes (user 12-18): conference abstract supplements left out, "[Not Available]." titled ----
PH_DAY = dt.date(2031, 1, 2)
def _rec(i, title, abstract="A study of things. More text here.", journal="J"):
    return paper.make("pubmed", str(900000 + i), ids={"pmid": str(900000 + i)}, title=title, abstract=abstract,
                      journal=journal, date=PH_DAY.isoformat())
SM = paper.SUPPLEMENT_MIN
supp = [_rec(i, "Abstract Supplement: Biomarkers.", f"Plasma p-tau217 number {i} predicts decline. More.") for i in range(SM)]
normal = [_rec(100, "A normal paper title about tau"), _rec(101, "Correction.", ""), _rec(102, "Correction.", "A longer note on what was corrected. Yes.")]
na = [_rec(200, "[Not Available].", "Die Studie untersucht die Wirkung von Sport bei Demenz. Mehr."), _rec(201, "[Not Available].", "")]
ps = supp[:5] + normal + na + supp[5:]
before = [json.loads(json.dumps(x)) for x in ps]
out = paper.prepare_day(ps)
ok(ps == before, "prepare: the input records are not changed")
ok([x["key"] for x in out] == [x["key"] for x in [normal[0], normal[2]] + na], "prepare: the supplement left out, one of the identical titles kept, the rest in order")
ok(out[:2] == [normal[0], normal[2]], "prepare: of identical titles the one with the (longest) abstract is kept, unchanged")
out = out[:2] + [None] + out[2:]                                         # (the checks below index as before)
ok(out[3]["title"] == "Die Studie untersucht die Wirkung von Sport bei Demenz." and out[3]["text_sha"] == paper.text_sha(out[3]["title"], out[3]["abstract"]) and paper.validate(out[3]), "prepare: [Not Available]. gets its first sentence")
ok(out[4] == na[1], "prepare: [Not Available]. without an abstract stays")
ok([x["key"] for x in paper.prepare_day(supp[1:])] == [supp[10]["key"]], "prepare: one fewer than the bar: not a supplement, but identical titles: one kept (the first longest abstract)")
dup = [_rec(400, "Same Title Exactly", "Short abstract here. Yes."), _rec(401, "Same Title Exactly", "A much longer abstract of the same paper in another journal. Yes."),
       _rec(402, "Same title exactly", "Different capitals: not identical. Yes."), _rec(403, "  Same Title Exactly ", "Spaces around count as identical. Yes."),
       _rec(404, "Other", "Same abstract lengths tie. One."), _rec(405, "Other", "Same abstract lengths tie. Two.")]
ok([x["key"] for x in paper.prepare_day(dup)] == [dup[1]["key"], dup[2]["key"], dup[4]["key"]], "prepare: identical titles letter for letter: the longest abstract, else the first")
nas = [_rec(500 + i, "[Not Available].", f"Studie {i} zur Demenz bei alten Menschen. Mehr.") for i in range(3)]
ok(len(paper.prepare_day(nas)) == 3, "prepare: [Not Available]. papers are renamed first, so not taken as one")
ok(paper.prepare_day(supp) == [], "prepare: exactly the bar is a supplement")
ok(len(paper.prepare_day([_rec(300 + i, "[Not Available].", f"Studie {i} zur Demenz bei alten Menschen. Mehr.") for i in range(SM)])) == SM, "prepare: [Not Available]. is never a supplement")
fs = paper._first_sentence
ok(fs("Foundational work by Nobel laureate Dr. Smith showed X in mice. Then more.") == "Foundational work by Nobel laureate Dr. Smith showed X in mice.", "first sentence: Dr.")
ok(fs("As shown by Smith et al. In 2020 they found Y in many patients. Next.") == "As shown by Smith et al. In 2020 they found Y in many patients.", "first sentence: et al.")
ok(fs("Work by J. Smith found that tau spreads. Next.") == "Work by J. Smith found that tau spreads.", "first sentence: initial")
lg = fs("word " * 100); ok(lg.endswith("\u2026") and len(lg) <= 201, "first sentence: long one cut")
ok(fs("No full stop at all") == "No full stop at all", "first sentence: none")
store.write_day("pubmed", PH_DAY, ps, {"complete": True})
ok(store.read_day("pubmed", PH_DAY) == ps, "prepare: read_day is the stored record (ingest rewrites from it)")
ok(store.day_papers("pubmed", PH_DAY) == [x for x in out if x is not None], "prepare: day_papers applies it")
import shutil; shutil.rmtree(os.path.dirname(store._paths("pubmed", PH_DAY)[0]))

print(f"module 1: ALL {N[0]} CHECKS PASSED")

