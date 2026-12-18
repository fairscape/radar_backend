"""PubMed source: one day of new records (by Entrez date) and lookup of given PMIDs/DOIs (seeds).

Interface shared by every source module:
  NAME
  fetch_day(date, previous)  -> (papers, meta)   everything the source added that day; downloads only what previous lacks
  count_day(date)            -> int              how many records the source has for that day now
  lookup(pmids=(), dois=())  -> {"found": [papers], "missing": [ids], "errors": [[id, message]]}
  keep(paper)                -> bool             the rule for "goes into the candidate pool"
fetch_day meta must carry: expected (the source's own count), fetch_complete (bool), deficit (JSON value that
describes what is missing; equal deficits on repeated fetches let ingest accept a stable gap).
Everything is stored (journal articles and book records); keep() is applied when the papers are used.

Every reply is classified in one place as success / "no such record" / failure. A reply that is not what we
expect (HTML page, <eFetchResult><ERROR>, bad JSON, missing fields) is a failure (EutilsError), never "no record".
NCBI: no API key, requests spaced 0.4 s (<= 3/s), tool name only (no email)."""
import datetime as dt, json, re, time, xml.etree.ElementTree as ET
from .. import config, http
from ..paper import make, norm_doi, norm_pmid

NAME = "pubmed"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
PAUSE = 0.4

def eutils(tool, profile="bulk", **p):
    p["tool"] = config.NCBI_TOOL
    return http.get(f"{EUTILS}{tool}.fcgi", data=p, profile=profile, pause=PAUSE, label=f"PubMed {tool}")   # POST: long id lists are fine

class EutilsError(http.FetchError): pass       # PubMed answered, but not with what we asked for: a failure

def esearch_json(what, profile="bulk", **p):
    raw = eutils("esearch", profile=profile, **p)
    try: j = json.loads(raw)
    except ValueError: raise EutilsError(f"{what}: esearch reply is not JSON") from None
    if not isinstance(j, dict): raise EutilsError(f"{what}: esearch reply is not a JSON object")
    return j

def efetch_xml(what, profile="bulk", **p):
    """the <PubmedArticleSet> root, or EutilsError. NCBI reports some errors as HTTP 200 with <eFetchResult><ERROR>."""
    raw = eutils("efetch", profile=profile, retmode="xml", **p)
    try: root = ET.fromstring(raw)
    except ET.ParseError: raise EutilsError(f"{what}: efetch reply is not complete XML") from None
    if root.tag != "PubmedArticleSet" or root.find("ERROR") is not None:
        msg = (root.findtext("ERROR") or root.tag)[:120]
        raise EutilsError(f"{what}: efetch error ({msg})")
    return root

# ---------------- parsing ----------------
def _t(e): return "".join(e.itertext()).strip() if e is not None else ""

def _date(pd):
    try: return dt.date(int(pd.findtext("Year")), int(pd.findtext("Month")), int(pd.findtext("Day"))).isoformat()
    except Exception: return ""

def record_pmid(el):
    """PMID of a <PubmedArticle> or <PubmedBookArticle>, even when the rest cannot be parsed"""
    return norm_pmid(el.findtext("MedlineCitation/PMID") or el.findtext("BookDocument/PMID"))

def _ids(id_elems, pmid):
    ids = {}
    for i in id_elems:
        k = (i.get("IdType") or "").lower(); v = (i.text or "").strip()
        if k and v and k not in ids: ids[k] = v
    ids["doi"] = norm_doi(ids.get("doi")); ids["pubmed"] = ""      # "pubmed" ArticleId repeats the PMID
    ids["pmid"] = pmid
    return ids

def _added(hist_elems):
    hist = {x.get("PubStatus"): _date(x) for x in hist_elems}
    return hist.get("pubmed") or hist.get("entrez") or ""     # the [edat] day search matches the "pubmed" history date
                                                              # ("entrez" is often the day before, early UTC)

def parse(el, date=None):
    """<PubmedArticle> or <PubmedBookArticle> -> (paper, the day PubMed added it); date: the day it was fetched for.
    Any problem in the record -> ValueError (the caller counts it; it never looks like "no record")."""
    try:
        if el.tag == "PubmedBookArticle": return _parse_book(el, date)
        return _parse_article(el, date)
    except ValueError: raise
    except Exception as e: raise ValueError(f"PMID {record_pmid(el) or '?'}: {type(e).__name__}") from None

def _parse_article(a, date):
    mc = a.find("MedlineCitation"); art = mc.find("Article")
    pmid = norm_pmid(mc.findtext("PMID"))
    if not pmid: raise ValueError("record without a valid PMID")
    ids = _ids(a.iterfind("PubmedData/ArticleIdList/ArticleId"), pmid)
    if not ids["doi"]:                                        # in-process records may carry the DOI only here
        el = [norm_doi(e.text) for e in art.iterfind("ELocationID") if e.get("EIdType") == "doi" and e.get("ValidYN", "Y") == "Y"]
        ids["doi"] = next((x for x in el if x), "")
    pd = art.find("Journal/JournalIssue/PubDate")
    year = _t(pd.find("Year")) if pd is not None else ""
    if not year and pd is not None: year = _t(pd.find("MedlineDate"))[:4]
    if not year: year = _t(art.find("ArticleDate/Year"))     # electronic date as last resort
    online = next((_date(x) for x in art.iterfind("ArticleDate") if x.get("DateType", "Electronic") == "Electronic"), "")
    added = _added(a.iterfind("PubmedData/History/PubMedPubDate"))
    links = [{"type": c.get("RefType"), "pmid": norm_pmid(c.findtext("PMID"))}
             for c in mc.iterfind("CommentsCorrectionsList/CommentsCorrections") if norm_pmid(c.findtext("PMID"))]
    return make(NAME, pmid, ids=ids, title=_t(art.find("ArticleTitle")),
                abstract=" ".join(_t(x) for x in art.iter("AbstractText")),        # section labels dropped (same rule as eval)
                journal=_t(art.find("Journal/Title")), date=date or added, online_date=online, pub_year=year,
                types=[_t(p) for p in art.iter("PublicationType")], langs=[_t(l) for l in art.iter("Language")],
                links=links, status=mc.get("Status", "")), added

def _parse_book(b, date):
    bd = b.find("BookDocument")
    pmid = norm_pmid(bd.findtext("PMID"))
    if not pmid: raise ValueError("book record without a valid PMID")
    ids = _ids(list(bd.iterfind("ArticleIdList/ArticleId")) + list(b.iterfind("PubmedBookData/ArticleIdList/ArticleId")), pmid)
    book = bd.find("Book")
    title = _t(bd.find("ArticleTitle")) or _t(book.find("BookTitle"))     # a chapter has its own title; a whole book does not
    added = _added(b.iterfind("PubmedBookData/History/PubMedPubDate"))
    return make(NAME, pmid, ids=ids, title=title, abstract=" ".join(_t(x) for x in bd.iterfind("Abstract/AbstractText")),
                journal=_t(book.find("BookTitle")), date=date or added, pub_year=_t(book.find("PubDate/Year")),
                types=[_t(p) for p in bd.iter("PublicationType")], langs=[_t(l) for l in bd.iter("Language")],
                status="book"), added

# ---------------- one day ----------------
# The day is fetched from its full PMID list: esearch gives up to LIMIT ids per query without paging; a larger day is
# split by PMID range ([uid] ranges never overlap). Records are then downloaded by PMID in batches. A rerun of an
# incomplete day gets the stored papers as `previous` and downloads only the PMIDs still missing.
LIMIT = 10000          # esearch hands out at most this many ids per query (module constants so tests can lower them)
BATCH = 500            # PMIDs per efetch request
PASSES = 3             # download passes over still-missing PMIDs within one run

def _check(j, what, lookup=False):
    """E-utilities may answer count 0 with an error on backend trouble; raise instead of trusting it.
    Also raise when PubMed ignored part of the term (split parts would no longer be disjoint/exhaustive)."""
    r = j.get("esearchresult")
    if not isinstance(r, dict): raise EutilsError(f"{what}: esearch reply without esearchresult")
    if "ERROR" in j or "ERROR" in r or any((r.get("errorlist") or {}).values()):
        raise EutilsError(f"{what}: esearch error {r.get('ERROR') or j.get('ERROR') or r.get('errorlist')}")
    w = r.get("warninglist") or {}
    if lookup and w.get("quotedphrasesnotfound") and not w.get("phrasesignored") and str(r.get("count")) == "0":
        return {"count": "0", "idlist": []}            # lookup of one quoted DOI: PubMed's way of saying "no such record"
    if w.get("phrasesignored") or w.get("quotedphrasesnotfound"):
        raise EutilsError(f"{what}: esearch ignored part of the query {w}")
    try: int(r["count"])
    except (KeyError, TypeError, ValueError): raise EutilsError(f"{what}: esearch reply without a count") from None
    return r

def list_ids(term, ds):
    """(count, PMIDs) of one query on one Entrez day; the list must be complete (count < LIMIT)"""
    what = f"{ds} {term!r}"
    r = _check(esearch_json(what, db="pubmed", datetype="edat", mindate=ds, maxdate=ds, term=term,
                            retmax=LIMIT, retmode="json"), what)
    n = int(r["count"]); ids = r.get("idlist")
    if not isinstance(ids, list): raise EutilsError(f"{what}: esearch reply without idlist")
    ids = [norm_pmid(x) for x in ids]
    if n < LIMIT and (len(ids) != n or not all(ids) or len(set(ids)) != n):
        raise EutilsError(f"{what}: esearch gave {len(ids)} ids for count {n}")
    return n, ids

def day_ids(d):
    """the day's PMIDs and whether the split parts added up; raises on any failure"""
    ds = d.strftime("%Y/%m/%d"); total, ids = list_ids("all[sb]", ds)
    if total < LIMIT: return total, ids, []
    parts = []
    def split(lo, hi, depth=0):
        if depth > 40: raise EutilsError(f"{ds}: cannot split PMID range {lo}:{hi}")
        n, got = list_ids(f"all[sb] AND {lo}:{hi}[uid]", ds)
        if n < LIMIT: parts.append([f"{lo}:{hi}", n]); return got
        mid = (lo + hi) // 2
        return split(lo, mid, depth + 1) + split(mid + 1, hi, depth + 1)
    ids = split(1, 999999999)
    return total, ids, parts

def count_day(d):
    return list_ids("all[sb]", d.strftime("%Y/%m/%d"))[0]

def _download(pmids, date):
    """PMIDs -> ({pmid: paper}, {pmid: why unreadable}, request errors, records PubMed dates to another day).
    Asks only for these PMIDs."""
    got, unreadable, errors, other_day = {}, {}, 0, 0
    want = set(pmids)
    for i in range(0, len(pmids), BATCH):
        chunk = pmids[i:i + BATCH]
        try: root = efetch_xml(f"{date} batch", db="pubmed", id=",".join(chunk))
        except http.FetchError: errors += 1; continue
        for el in list(root.iter("PubmedArticle")) + list(root.iter("PubmedBookArticle")):
            x = record_pmid(el)
            if x not in want: continue                    # never store a record we did not ask for
            try:
                p, added = parse(el, date=date); got[x] = p; unreadable.pop(x, None)
                if added != date: other_day += 1
            except ValueError as e:
                if x not in got: unreadable[x] = str(e)
    return got, unreadable, errors, other_day

def fetch_day(d, previous=()):
    """all records PubMed added on day d. previous: papers already stored for d (a rerun downloads only the rest).
    meta: expected, fetch_complete, deficit (the PMIDs still missing or unreadable), clean (no request failed)."""
    ds = d.isoformat()
    total, ids, parts = day_ids(d)
    listed = set(ids)
    have = {p["ids"]["pmid"]: p for p in previous if p["ids"].get("pmid") in listed}
    dropped = sum(1 for p in previous if p["ids"].get("pmid") not in listed)   # no longer listed for this day
    need = [x for x in ids if x not in have]
    asked = len(need); unreadable, request_errors, other_day = {}, 0, 0
    for _ in range(PASSES):
        if not need: break
        got, bad, errs, od = _download(need, ds)
        have.update(got); request_errors += errs; other_day += od
        unreadable.update(bad)
        for x in got: unreadable.pop(x, None)
        need = [x for x in need if x not in have]
        if not errs and set(need) <= set(bad): break       # nothing left that asking again could fix this run
    missing = [x for x in ids if x not in have]
    papers = [have[x] for x in ids if x in have]
    parts_ok = total == len(ids)
    deficit = {"missing": [x for x in missing if x not in unreadable], "unreadable": sorted(x for x in missing if x in unreadable),
               "parts_add_up": parts_ok}
    meta = {"source": NAME, "date": ds, "expected": total, "listed": len(ids), "parts": parts, "parts_add_up": parts_ok,
            "records": len(papers), "book_records": sum(1 for p in papers if p["status"] == "book"),
            "kept_from_previous": len(papers) - (asked - len(missing)), "downloaded_now": asked - len(missing),
            "dropped_not_listed": dropped, "unreadable": {x: unreadable[x] for x in deficit["unreadable"][:20]},
            "request_errors": request_errors, "added_date_differs": other_day,
            "fetch_complete": total > 0 and parts_ok and not missing,     # 0 records is never a full day
            "deficit": deficit, "clean": request_errors == 0 and parts_ok,
            "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    return papers, meta

# ---------------- lookup (seeds; a person is waiting) ----------------
def lookup(pmids=(), dois=()):
    """PMIDs and DOIs (as typed; normalised here) -> papers.
    Returns {"found": [papers], "resolved": {input: pmid}, "missing": [inputs], "errors": [[input, message]]}.
    'missing' only when PubMed answered and has no such record; everything else that is not found is an error.
    A DOI is resolved through PubMed's [aid] index and the record must carry that DOI."""
    found, resolved, missing, errors = {}, {}, [], []
    pmids = list(dict.fromkeys(pmids)); dois = list(dict.fromkeys(dois))       # an input typed twice is reported once
    asked = {}                                        # pmid -> [(input as typed, doi it must carry or None)]
    for raw in pmids:
        p = norm_pmid(raw)
        if not p: errors.append([raw, "不是有效的 PMID"]); continue
        asked.setdefault(p, []).append((raw, None))
    for raw in dois:
        doi = norm_doi(raw)
        if not doi: errors.append([raw, "不是有效的 DOI"]); continue
        try:
            r = _check(esearch_json(doi, profile="interactive", db="pubmed", term=f'"{doi}"[aid]', retmode="json"), doi, lookup=True)
            idl = r.get("idlist") or []
            if int(r["count"]) == 0 and not idl: missing.append(raw)
            elif len(idl) != 1: errors.append([raw, f"PubMed 有 {r['count']} 条记录用这个 DOI，请改填 PMID"])
            else: asked.setdefault(idl[0], []).append((raw, doi))
        except http.FetchError as e: errors.append([raw, f"查询失败，请重试（{e}）"])
    ids = list(asked)
    for i in range(0, len(ids), 200):
        chunk = ids[i:i + 200]
        try: root = efetch_xml("lookup", profile="interactive", db="pubmed", id=",".join(chunk))
        except http.FetchError as e:
            errors += [[raw, f"查询失败，请重试（{e}）"] for x in chunk for raw, _ in asked[x]]; continue
        got, unreadable, unsure = {}, {}, set()
        def take(root):
            for el in list(root.iter("PubmedArticle")) + list(root.iter("PubmedBookArticle")):
                try: p, _ = parse(el); got[p["ids"]["pmid"]] = p
                except ValueError as e: unreadable[record_pmid(el)] = str(e)
        take(root)
        absent = [x for x in chunk if x not in got and x not in unreadable]
        if len(chunk) > 1 and absent:                # M3: a batch reply may be cut short; ask each absent PMID alone
            for x in absent:
                try: take(efetch_xml("lookup", profile="interactive", db="pubmed", id=x))
                except http.FetchError: unsure.add(x)
        for x in chunk:
            for raw, doi in asked[x]:
                if x in unreadable: errors.append([raw, f"PubMed 有这条记录（PMID {x}），但无法读取"])
                elif x in unsure: errors.append([raw, "查询失败，请重试"])
                elif x not in got:
                    if doi: errors.append([raw, f"PubMed 检索说 PMID {x} 用这个 DOI，但取不到这条记录，请重试"])
                    else: missing.append(raw)
                elif doi and got[x]["ids"].get("doi") != doi:
                    errors.append([raw, f"PubMed 返回的 PMID {x} 的 DOI 是 {got[x]['ids'].get('doi') or '空'}，与输入不一致"])
                else: found[x] = got[x]; resolved[raw] = x
    return {"found": list(found.values()), "resolved": resolved, "missing": missing, "errors": errors}

# ---------------- keep rule ----------------
# user 12-13: every new record goes into the candidate pool, except notices that are not papers
NOT_A_PAPER = {"Published Erratum", "Erratum", "Retraction Notice", "Retraction of Publication", "Expression of Concern"}
def keep(p):
    """everything (no abstract, any language, preprint records, book records) except errata/retraction/concern notices.
    A retracted paper itself ("Retracted Publication") stays."""
    return not (set(p["types"]) & NOT_A_PAPER)
