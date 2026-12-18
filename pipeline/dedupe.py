"""Module 3: what not to recommend to an interest (user 12-13/14). No global dedup across days: at recommendation
time a candidate is skipped when it is one of the interest's seeds or a paper labeled on another day, matched by
PMID, DOI or PMC id or by the normalised title. Skipped papers do not count toward what is shown.
Other versions found through OpenAlex (module 2) will be added to the same index when a seed is saved."""
from .paper import norm_title

MATCH_IDS = ("pmid", "doi", "pmc")   # publisher ids (pii, mid) can be short article numbers shared across journals
MIN_TITLE = 25          # a normalised title shorter than this ("editorial", "correction") is too generic to match on

class Index:
    def __init__(self, papers=()):
        self.ids, self.titles, self.keys = set(), set(), set()
        for p in papers: self.add(p)
    def add(self, p):
        self.keys.add(p["key"])
        for k, v in (p.get("ids") or {}).items():
            if v and k in MATCH_IDS: self.ids.add((k, v))
        t = norm_title(p.get("title"))
        if len(t) >= MIN_TITLE: self.titles.add(t)
    def why(self, p):
        """None, or the reason p matches something already in the index"""
        if p["key"] in self.keys: return "same record"
        for k, v in (p.get("ids") or {}).items():
            if v and k in MATCH_IDS and (k, v) in self.ids: return f"same {k}"
        t = norm_title(p.get("title"))
        if len(t) >= MIN_TITLE and t in self.titles: return "same title"
        return None

def for_interest(seeds, labels, day):
    """seeds + papers labeled on days other than `day` (labels of this day stay visible with their label)"""
    return Index(list(seeds) + [v["paper"] for v in labels.values() if v.get("day") != day])
