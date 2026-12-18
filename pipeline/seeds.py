"""Module 3 input: seed IDs as the user types them -> papers to preview and save.

One ID per line. A line is
  - a DOI: 10.xxxx/..., doi:10..., https://doi.org/10...
  - a PMID: "PMID 123" / "PMID: 123" / a pubmed.ncbi.nlm.nih.gov/<n> link,
    or a bare number when every non-empty line of the input is a bare number (user 12-13).
A bare number mixed with other kinds of lines is not guessed: it is reported back.
Lookup goes through the enabled sources (PubMed now); titles are shown so the user can confirm."""
import re
from . import sources
from .paper import norm_doi, norm_pmid

MAX_LINES = 200
_PMID_PREFIX = re.compile(r"^pmid\s*:?\s*(\S+)$", re.I)
_PUBMED_URL = re.compile(r"^(?:https?://)?pubmed\.ncbi\.nlm\.nih\.gov/(\d+)/?(?:[?#].*)?$", re.I)

def parse(text):
    """-> (pmids, dois, problems[[line, message]])"""
    lines = [l.strip() for l in (text or "").splitlines() if l.strip()]
    if len(lines) > MAX_LINES: return [], [], [["", f"一次最多 {MAX_LINES} 行"]]
    all_numbers = bool(lines) and all(re.fullmatch(r"\d+", l) for l in lines)
    pmids, dois, problems = [], [], []
    for l in lines:
        m = _PMID_PREFIX.match(l) or _PUBMED_URL.match(l)
        if m:
            if norm_pmid(m.group(1)): pmids.append(l)
            else: problems.append([l, "不是有效的 PMID"])
            continue
        if re.fullmatch(r"\d+", l):
            if all_numbers: pmids.append(l)
            else: problems.append([l, "纯数字请写成 \"PMID 123\"，或整段只填 PMID"])
            continue
        if norm_doi(l): dois.append(l)
        else: problems.append([l, "认不出是 PMID 还是 DOI"])
    return pmids, dois, problems

def _pmid_of(line):
    m = _PMID_PREFIX.match(line) or _PUBMED_URL.match(line)
    return m.group(1) if m else line

def preview(text):
    """-> {"papers": [...], "problems": [[line, message]]}; every line is either a paper or a problem"""
    pmids, dois, problems = parse(text)
    papers, seen = [], set()
    for src in sources.enabled():
        r = src.lookup(pmids=[_pmid_of(l) for l in pmids], dois=dois)
        back = {}
        for l in pmids: back.setdefault(_pmid_of(l), []).append(l)       # every line typed is reported (review 4 L5)
        for p in r["found"]:
            if p["key"] not in seen: seen.add(p["key"]); papers.append(p)
        problems += [[l, "PubMed 没有这条记录"] for x in r["missing"] for l in back.get(x, [x])]
        problems += [[l, msg] for x, msg in r["errors"] for l in back.get(x, [x])]
    return {"papers": papers, "problems": problems}
