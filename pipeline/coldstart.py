"""Module 5 (first part): cold-start recommendation, Tim Clark's setting (one interest x one day of new PubMed records).

For each encoder, a paper's score is its cosine to the nearest seed (max over seeds). Each encoder recommends the
day's candidates whose score is at least that encoder's threshold (user 12-14: default 0.95, adjustable by the user),
at most CAP. The page shows the union of the encoders' picks shuffled, without encoder or score, and the user labels
each one interested (1) or not (0). Per-encoder results are shown once every paper on the list is labeled.

Candidates = the day's stored records that sources.keep() keeps, minus dedupe.for_interest (seeds, other days' labels).
"""
import datetime as dt, hashlib, json, os, threading, numpy as np
from . import config, sources, embed, dedupe
from .store import papers as store, interests

DEFAULT_THRESHOLD = 0.95
MAX_DAYS_CACHED = 9        # (model, day) entries kept in memory: 3 days x 3 encoders
CAP = 100                  # at most this many per encoder, whatever the threshold
_CACHE, _CLOCK = {}, threading.Lock()

def days():
    """complete days, newest first (a day is usable when every enabled source finished it)"""
    ds = set.intersection(*[set(d for d in store.days(s.NAME) if store.is_complete(s.NAME, d)) for s in sources.enabled()])
    return sorted(ds, reverse=True)

def _seed_vectors(uid, slug, model, seeds):
    h = hashlib.sha1("\n".join(f"{p['key']}:{p['text_sha']}" for p in seeds).encode()).hexdigest()
    k = ("seed", uid, slug, model, h)
    with _CLOCK:
        if k in _CACHE: return _CACHE[k]
    v = embed.encode(model, seeds)
    with _CLOCK: _CACHE[k] = v
    return v

_FLOCK = threading.Lock()

def frozen_keys(d):
    """the day's candidate keys, fixed the first time the day is opened (user 12-14, review 4 M1): records PubMed adds
    to the day later never enter it, so a finished day and its results stay as they were.
    DATA/coldstart/frozen/<date>.json"""
    path = os.path.join(config.DATA, "coldstart", "frozen", f"{d.isoformat()}.json")
    with _FLOCK:
        try:
            with open(path, encoding="utf-8") as f: return json.load(f)["keys"]
        except FileNotFoundError: pass
        keys = [p["key"] for s in sources.enabled() for p in store.day_papers(s.NAME, d) if s.keep(p)]
        os.makedirs(os.path.dirname(path), exist_ok=True); tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"day": d.isoformat(), "frozen_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                       "keys": keys}, f); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
        return keys

_LOAD_LOCKS = {}
def _day(model, d):
    """(papers, vecs) of the day's frozen candidates, all enabled sources. Only reads vectors (embed.NotReady if
    update.py has not computed them); one load per (model, day) at a time."""
    k = ("day", model, d)
    with _CLOCK:
        if k in _CACHE: return _CACHE[k]
        lk = _LOAD_LOCKS.setdefault(k, threading.Lock())
    with lk:
        with _CLOCK:
            if k in _CACHE: return _CACHE[k]
        papers, vecs = [], []
        want = set(frozen_keys(d))
        for s in sources.enabled():
            ps = store.day_papers(s.NAME, d)
            keys, v = embed.day_vectors(model, s.NAME, d, papers=ps, compute=False)
            assert keys == [p["key"] for p in ps]
            idx = [i for i, p in enumerate(ps) if p["key"] in want]      # a frozen key the store no longer has is dropped
            papers += [ps[i] for i in idx]; vecs.append(v[idx])
        out = (papers, np.concatenate(vecs) if vecs else np.zeros((0, embed.DIMS[model]), np.float32))
        with _CLOCK:
            days_cached = [x for x in _CACHE if x[0] == "day"]
            for old in days_cached[:max(0, len(days_cached) - MAX_DAYS_CACHED + 1)]: _CACHE.pop(old, None)   # review 4 L1
            _CACHE[k] = out
        return out

def scored(uid, slug, d, model):
    """[(score, paper)] for the day's candidates not excluded for this interest, best first"""
    seeds = interests.seeds(uid, slug); labels = interests.labels(uid, slug)
    papers, vecs = _day(model, d)
    s = (vecs @ _seed_vectors(uid, slug, model, seeds).T).max(axis=1) if len(papers) else np.zeros(0)
    ex = dedupe.for_interest(seeds, labels, d.isoformat())
    return [(float(s[i]), papers[i]) for i in np.argsort(-s) if ex.why(papers[i]) is None]

def _order(slug, day, key): return hashlib.sha1(f"{slug}|{day}|{key}".encode()).hexdigest()

def _thresholds(thresholds):
    return {m: float((thresholds or {}).get(m, DEFAULT_THRESHOLD)) for m in embed.MODELS}

def _compute(uid, slug, d, th):
    """per-encoder picks at these thresholds, the union in blind order, and the score summary"""
    picks, stats, union = {}, {}, {}
    for m in embed.MODELS:
        sc = scored(uid, slug, d, m)
        chosen = [p for s, p in sc if s >= th[m]][:CAP]
        picks[m] = [p["key"] for p in chosen]
        top = [round(s, 4) for s, _ in sc[:200]]
        stats[m] = {"threshold": th[m], "candidates": len(sc), "picked": len(chosen), "capped": sum(1 for s, _ in sc if s >= th[m]) > CAP,
                    "best": top[:1], "rank10": top[9:10], "rank50": top[49:50], "rank100": top[99:100], "rank200": top[199:200]}
        for p in chosen: union[p["key"]] = p
    items = sorted(union, key=lambda k: _order(slug, d.isoformat(), k))
    return picks, stats, items, union

def session(uid, slug, d, thresholds):
    """the blind list for the page. Once a paper of the day is labeled, the day's thresholds and list are locked
    (user 12-14, review 4 M2) and used whatever the request asks. Per-encoder counts only after everything is labeled."""
    labels = interests.labels(uid, slug); day = d.isoformat()
    lock = interests.locks(uid, slug).get(day)
    picks, stats, items, union = _compute(uid, slug, d, lock["thresholds"] if lock else _thresholds(thresholds))
    if lock:
        picks, items = lock["picks"], lock["items"]
        papers = {p["key"]: p for p in _day(embed.MODELS[0], d)[0]}
        union = {k: papers[k] for k in items if k in papers}
        items = [k for k in items if k in union]
    out = []
    for k in items:
        p = union[k]; lab = labels.get(k)
        out.append({"key": k, "title": p["title"], "abstract": p["abstract"], "journal": p["journal"], "types": p["types"],
                    "pmid": p["ids"].get("pmid"), "doi": p["ids"].get("doi"),
                    "label": lab["label"] if lab and lab.get("day") == day else None})
    done = bool(out) and all(x["label"] is not None for x in out)
    res = None
    if done:
        res = {}
        for m in embed.MODELS:
            ls = [labels[k]["label"] for k in picks[m] if k in labels]
            res[m] = {"shown": len(ls), "interested": sum(ls), "precision": round(sum(ls) / len(ls), 3) if ls else None}
    for m in embed.MODELS:                       # blind: how many each encoder picked is shown only when done
        if not done: stats[m]["picked"] = None; stats[m]["capped"] = None
        if lock: stats[m]["threshold"] = lock["thresholds"][m]
    return {"day": day, "items": out, "stats": stats, "done": done, "results": res, "locked": bool(lock)}

def label(uid, slug, d, key, value, thresholds=None):
    """label a paper shown on this day's list. The first label locks the day's thresholds and list."""
    day = d.isoformat()
    with interests.LOCK:
        lock = interests.locks(uid, slug).get(day)
        if lock is None:
            picks, _, items, _ = _compute(uid, slug, d, _thresholds(thresholds))
            if key not in items: raise interests.InterestError("这篇不在当前的推荐列表里，请先点“更新推荐”")
            lock = interests.lock_day(uid, slug, day, {"thresholds": _thresholds(thresholds), "picks": picks, "items": items})
        if key not in lock["items"]: raise interests.InterestError("这篇不在这一天已锁定的推荐列表里")
        p = next((x for x in _day(embed.MODELS[0], d)[0] if x["key"] == key), None)
        if p is None: raise interests.InterestError("这篇不在当天的候选里")
        old = interests.labels(uid, slug).get(key)
        if old and old.get("day") != day: raise interests.InterestError(f"这篇已在 {old.get('day')} 标过")   # review 4 L3
        interests.set_label(uid, slug, p, value, day)
