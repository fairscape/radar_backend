"""The paper record every module uses, and identifier/title normalisation.

Identifiers are normalised here, when a record is made (the earliest entry point); nothing downstream re-normalises.

A paper is a plain dict:
  key        "<source>:<native id>", e.g. "pubmed:43172874"  (unique within the store)
  source     "pubmed"
  ids        {"pmid": "...", "doi": "...", "pmc": "...", ...}  every identifier the source gave, normalised
  title, abstract, journal
  date       the day the source added it (PubMed: the day its record entered PubMed), YYYY-MM-DD; "" if unknown
  online_date  the day the paper was published online, if the source states it (PubMed ArticleDate Electronic); else ""
  pub_year   publication year as printed
  types      publication types (PubMed: "Journal Article", "Preprint", ...)
  langs      language codes
  links      [{"type": "UpdateIn", "pmid": "..."}]  links the source itself states (other versions, errata, ...)
  status     source-specific record status
  text_sha   sha1 of title + abstract: the text the encoders read (vector caches check it)
"""
import hashlib, html, re, unicodedata, urllib.parse

FIELDS = ("key", "source", "ids", "title", "abstract", "journal", "date", "online_date", "pub_year", "types", "langs", "links", "status", "text_sha")

_DOI_PREFIX = re.compile(r"^(?:doi\s*:\s*|https?://(?:dx\.|www\.)?doi\.org/|(?:dx\.|www\.)?doi\.org/)", re.I)
_PREPRINT_VERSION = re.compile(r"^(10\.(?:1101|64898)/(?:\d{4}\.\d{2}\.\d{2}\.\d+|\d{6}))v\d+$")   # new and old (2019-) bioRxiv forms

def norm_doi(s):
    """'' if s is not a DOI. Lower case; strips doi:/doi.org prefixes, URL encoding, trailing punctuation and a
    bioRxiv/medRxiv version suffix (…714140v2 -> …714140)."""
    s = "" if s is None else str(s).strip()
    # URL-decode only text that is URL-shaped, or a whole DOI whose "/" was encoded (every DOI has a "/").
    # A DOI that really contains "%" is left alone, so normalising twice gives the same result.
    if re.match(r"^(https?://|(dx\.|www\.)?doi\.org/)", s, re.I) or ("/" not in s and "%2f" in s.lower()):
        s = urllib.parse.unquote(s)
    s = _DOI_PREFIX.sub("", s.lstrip("([{<\"' ")).strip().rstrip(".,;)]}>\"'").lower()
    m = _PREPRINT_VERSION.match(s)
    if m: s = m.group(1)
    return s if re.match(r"^10\.\d{4,9}/\S+$", s) else ""

def norm_pmid(s):
    s = "" if s is None else str(s).strip()
    return s if re.fullmatch(r"[1-9][0-9]{0,8}", s) else ""

def norm_title(t):
    """for comparing titles: HTML tags/entities removed, accents folded (ö -> o), Greek letters kept as letters,
    everything except letters and digits dropped, lower case"""
    t = re.sub(r"<[^>]+>", "", html.unescape(t or ""))
    t = unicodedata.normalize("NFKD", t)
    t = "".join(c for c in t if not unicodedata.combining(c))
    return "".join(c for c in t.lower() if c.isalnum())

def text_sha(title, abstract):
    return hashlib.sha1(f"{title}\n{abstract}".encode("utf-8")).hexdigest()

SUPPLEMENT_MIN = 20      # a title shared by at least this many records of one source-day: a conference abstract supplement
NO_TITLE = {"notavailable"}             # PubMed's "[Not Available]." (no English title)

_ABBREV = {"dr", "mr", "mrs", "ms", "prof", "vs", "al", "fig", "figs", "eq", "approx", "ca", "no", "st", "e.g", "i.e", "etc", "inc", "ltd", "co", "jr", "sr"}

def _first_sentence(abstract, limit=200):
    s = " ".join((abstract or "").split())
    for m in re.finditer(r"(?<=[A-Za-z0-9)\]%])[.!?](?=\s+[A-Z(\[])", s):   # a sentence end: ". " then a capital
        word = s[:m.start()].rsplit(" ", 1)[-1].lower()
        if m.end() < 20 or word in _ABBREV or re.fullmatch(r"[a-z]", word): continue   # "Dr. Smith", "J. Smith"
        s = s[:m.end()]; break
    if len(s) > limit: s = s[:limit].rsplit(" ", 1)[0].rstrip(",;:") + "…"
    return s

def prepare_day(papers):
    """the read-time fixes of one source-day's records (store.papers.day_papers; never written back, the store keeps
    PubMed's record). Returns a new list.
    - Conference abstracts are left out (user 12-18): PubMed added AAIC abstracts (Alzheimer's & Dementia supplements)
      in bulk, 1,092 on 2026-12-04 and 1,816 on 2026-12-14, each its own abstract-only record whose title field is the
      supplement's section name ("Abstract Supplement: Biomarkers."). A title shared by SUPPLEMENT_MIN or more records
      of the day is taken as such a supplement, and its records are dropped: no candidate, no random negative, no vector.
      (Supplements PubMed indexes with each abstract's own title are not recognised.)
    - "[Not Available]." (no English title; a regular paper) with an abstract: the title becomes the abstract's first
      sentence, at any count, and the text hash follows.
    - Then records whose titles are identical letter for letter (after that renaming; surrounding spaces ignored) are
      one paper (user 12-18: the same paper in two journals, a duplicate record, one preprint on two servers, letters
      on one article): only one is kept, the one with an abstract, the longest abstract, else the first."""
    n = {}
    for p in papers:
        t = norm_title(p["title"])
        if t: n[t] = n.get(t, 0) + 1
    out = []
    for p in papers:
        t = norm_title(p["title"])
        if t in NO_TITLE:
            if p["abstract"]:
                title = _first_sentence(p["abstract"])
                p = {**p, "title": title, "text_sha": text_sha(title, p["abstract"])}
        elif n.get(t, 0) >= SUPPLEMENT_MIN:
            continue
        out.append(p)
    best = {}
    for i, p in enumerate(out):
        t = p["title"].strip()
        if not t: continue
        j = best.get(t)
        if j is None or len(p["abstract"]) > len(out[j]["abstract"]): best[t] = i
    return [p for i, p in enumerate(out) if not p["title"].strip() or best[p["title"].strip()] == i]

def make(source, native_id, *, ids, title, abstract, journal="", date="", online_date="", pub_year="", types=(), langs=(), links=(), status=""):
    p = {"key": f"{source}:{native_id}", "source": source,
         "ids": {k: v for k, v in ids.items() if v}, "title": title or "", "abstract": abstract or "",
         "journal": journal or "", "date": date or "", "online_date": online_date or "", "pub_year": pub_year or "",
         "types": sorted(set(types)), "langs": sorted(set(langs)), "links": list(links), "status": status or "",
         "text_sha": text_sha(title or "", abstract or "")}
    validate(p)
    return p

def validate(p):
    """raises ValueError on a malformed record (written and read records are both checked)"""
    if tuple(sorted(p)) != tuple(sorted(FIELDS)): raise ValueError(f"fields {sorted(p)}")
    src, _, nid = p["key"].partition(":")
    if src != p["source"] or not nid: raise ValueError(f"key {p['key']!r}")
    for f in ("date", "online_date"):
        if p[f] and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", p[f]): raise ValueError(f"{f} {p[f]!r}")
    if "doi" in p["ids"] and norm_doi(p["ids"]["doi"]) != p["ids"]["doi"]: raise ValueError(f"doi {p['ids']['doi']!r}")
    if "pmid" in p["ids"] and norm_pmid(p["ids"]["pmid"]) != p["ids"]["pmid"]: raise ValueError(f"pmid {p['ids']['pmid']!r}")
    if p["text_sha"] != text_sha(p["title"], p["abstract"]): raise ValueError("text_sha does not match the text")
    return p
