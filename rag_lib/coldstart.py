"""Cold-start mode (test site, user 2026-12-14; tests_func/records/47).

An interest is recommended ONE DAY of new PubMed records at a time (the records PubMed added that day, as stored by
the paper pipeline in this repository's pipeline/, or ``RADAR_PIPELINE_SRC``/pipeline), instead of OpenAlex topic searches:

* the encoders in use (``models()``: SPECTER2 only by default since 12-17; SPECTER2, MedCPT, GTE-Large before) each
  score a paper by its cosine to the nearest seed (title + abstract, the same text for seeds and candidates);
* each encoder recommends the day's ``day_n()`` highest-scoring papers (RADAR_COLDSTART_DAY_N, default 20; user 12-17:
  a ranking, no threshold, as in Tim Clark's review), until the interest has an LR model (below);
* the union is the day's list, stored as profile candidates in a fixed shuffled order with no score the feed could
  show (score_raw NULL; ``score`` is only the shuffle position), so the user labels blind with Save / Dismiss;
* the first Save or Dismiss of a day locks it: picks and list never change after that;
* a day's candidate pool is frozen the first time any interest opens it (pipeline/coldstart.frozen_keys);
* papers that are seeds of the interest or were labeled on another day are skipped and take no slot;
* the page never computes a day's vectors (the pipeline's update step does), only the seeds'.

Saving an interest recommends the latest complete day; "Scan now" the next newer day not yet recommended.

Feedback (Tim Clark's plan, user 12-16/17, records/47): once the interest has a saved paper and the night's training
has made a model, each new day is recommended by the logistic regression instead of the nearest-seed list:
* one model per interest, kept by version, trained at night (RADAR_COLDSTART_TRAIN_CRON, default 22:00 New York
  time, or at once with Train now): the model is retrained only if the interest's labels (seeds, saved and dismissed
  papers; user 12-17, dismissals too: they are negatives) changed since it was trained. Scan now recommends the next day with the latest trained model and never trains;
  while an interest's model is training, its Scan now is refused (409). Days already written are never re-scored with a newer
  model (a day need not be fully labeled to scan on);
* negatives = dismissed papers and random papers of the interest's days (user 12-17, Tim's design: the model must see
  ordinary papers, not only near ones), NEG_RATIO x positives in all, half each when both have enough;
* C = 1, balanced class weights. Once an interest has a model, its new days are the day's ``day_n()`` most probable
  papers INSTEAD of the nearest-seed list, which is for the cold start only (user 12-17: a ranking, no probability
  cutoff; 12-17 afternoon to evening it was p >= 0.5, at most 100, which picked 0 to thousands as C and balance moved);
* the encoders used are RADAR_COLDSTART_MODELS (default SPECTER2 only, user 12-17); a day written before keeps its
  lists, and its results show them;
* each list's results are shown once the day is fully labeled, with what its LR was trained on.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import sqlite3
import sys
import threading
import time

import numpy as np
import structlog

log = structlog.get_logger("rag_lib.coldstart")

MODELS = ("specter2", "medcpt", "gte_large")
DAY_N_DEFAULT = 20         # papers a list recommends a day: its N highest (user 12-17: top N, no threshold)
KEY_PREFIX = "pubmed:"     # a candidate's id (papers.openalex_id) is the pipeline's paper key
LR_PREFIX = "lr:"          # picks of an encoder's logistic-regression list: "lr:<encoder>"
LR_K = 10                  # the results' "first 10" share of each list (method review 12-16)
NEG_RATIO = 1.75           # negatives per positive in LR training (user 12-16: 10 saved -> 15-20 negatives)
LR_C = 1.0


class ColdstartError(ValueError):
    """Something the user can act on (shown as a 400 / a run error)."""


class DayLocked(ColdstartError):
    """The day has a label: its picks and list are fixed."""


def models() -> tuple[str, ...]:
    """the encoders in use (RADAR_COLDSTART_MODELS, comma-separated; default SPECTER2 only, user 12-17), in MODELS
    order; an unknown or empty value falls back to the default"""
    raw = os.environ.get("RADAR_COLDSTART_MODELS", "specter2")
    want = {x.strip().lower() for x in raw.split(",") if x.strip()}
    got = tuple(m for m in MODELS if m in want)
    return got or ("specter2",)


def day_n() -> int:
    """the papers each list recommends a day (RADAR_COLDSTART_DAY_N, 1 to 200; default DAY_N_DEFAULT)"""
    try:
        n = int(os.environ.get("RADAR_COLDSTART_DAY_N", "") or DAY_N_DEFAULT)
    except ValueError:
        n = DAY_N_DEFAULT
    return min(max(n, 1), 200)


def enabled() -> bool:
    return os.environ.get("RADAR_COLDSTART_ENABLED", "").strip().lower() in ("1", "true", "yes")


def _pipeline():
    # the pipeline is in this repository (pipeline/, since 12-18); RADAR_PIPELINE_SRC may point at another copy
    src = os.environ.get("RADAR_PIPELINE_SRC") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if src not in sys.path:
        sys.path.insert(0, src)
    from pipeline import coldstart as cs, dedupe, embed
    from pipeline.paper import norm_doi, text_sha
    return cs, dedupe, embed, norm_doi, text_sha


def days() -> list[str]:
    """complete pipeline days, newest first"""
    cs = _pipeline()[0]
    return [d.isoformat() for d in cs.days()]


def first_day(ds: list[str]) -> str:
    """the day a new interest starts on: the latest complete day, or (test site, RADAR_COLDSTART_START_BACK=n) the
    n-th before it, so "Scan now" can walk through the following days in one guest session"""
    try:
        back = max(0, int(os.environ.get("RADAR_COLDSTART_START_BACK", "0") or 0))
    except ValueError:
        back = 0
    return ds[min(back, len(ds) - 1)]


FEED_LIMIT = 100_000


def feed_limit() -> int:
    """the feed's limit in cold-start mode: in effect none. The feed shows one day per interest (day_keys), all of it:
    a day's blind list is done only when every paper on it is labeled."""
    return FEED_LIMIT


def _date(day: str) -> dt.date:
    return dt.date.fromisoformat(day)


# ---------------------------------------------------------------- seeds and scores
_SEED_CACHE: dict[tuple, np.ndarray] = {}
_SEED_LOCK = threading.Lock()


def _seeds(conn: sqlite3.Connection, profile_id: int) -> list[dict]:
    _, _, _, norm_doi, text_sha = _pipeline()
    rows = conn.execute(
        """SELECT ps.openalex_id, p.title, p.abstract, p.doi, v.canonical_openalex_id
           FROM profile_seeds ps JOIN papers p ON p.openalex_id = ps.openalex_id
           LEFT JOIN paper_versions v ON v.version_id = ps.openalex_id
           WHERE ps.profile_id = ? ORDER BY ps.openalex_id""",
        (profile_id,),
    ).fetchall()
    out = []
    for r in rows:
        oid = r["openalex_id"]
        ids = {"doi": norm_doi(r["doi"] or "")}
        if oid.startswith(KEY_PREFIX):
            ids["pmid"] = oid[len(KEY_PREFIX):]
        out.append({"key": oid, "ids": ids, "title": r["title"] or "", "abstract": r["abstract"] or "",
                    "text_sha": text_sha(r["title"] or "", r["abstract"] or "")})
    return out


def _seed_vectors(model: str, seeds: list[dict]) -> np.ndarray:
    embed = _pipeline()[2]
    k = (model, hashlib.sha1("\n".join(f"{s['key']}:{s['text_sha']}" for s in seeds).encode()).hexdigest())
    with _SEED_LOCK:
        if k in _SEED_CACHE:
            return _SEED_CACHE[k]
    v = embed.encode(model, seeds)
    with _SEED_LOCK:
        if len(_SEED_CACHE) > 200:
            _SEED_CACHE.clear()
        _SEED_CACHE[k] = v
    return v


def _labeled_elsewhere(conn: sqlite3.Connection, profile_id: int, day: str) -> list[dict]:
    """papers of this interest saved or dismissed on another cold-start day (or ever, outside one)"""
    _, _, _, norm_doi, _ = _pipeline()
    here = set(_day_items(conn, profile_id, day))
    rows = conn.execute(
        """SELECT pc.openalex_id, p.title, p.doi FROM profile_candidates pc JOIN papers p ON p.openalex_id = pc.openalex_id
           WHERE pc.profile_id = ? AND (pc.saved_at IS NOT NULL OR pc.dismissed_at IS NOT NULL)""",
        (profile_id,),
    ).fetchall()
    out = []
    for r in rows:
        if r["openalex_id"] in here:
            continue
        ids = {"doi": norm_doi(r["doi"] or "")}
        if r["openalex_id"].startswith(KEY_PREFIX):
            ids["pmid"] = r["openalex_id"][len(KEY_PREFIX):]
        out.append({"key": r["openalex_id"], "ids": ids, "title": r["title"] or ""})
    return out


def scored(conn: sqlite3.Connection, profile_id: int, day: str, *, vectors: bool = False):
    """(the day's candidates not excluded for this interest, their (n, 3) max-seed cosines)
    vectors=True: also {encoder: the candidates' (n, d) vectors}, for the LR lists"""
    cs, dedupe, embed, _, _ = _pipeline()
    seeds = _seeds(conn, profile_id)
    if not seeds:
        raise ColdstartError("This interest has no seed papers.")
    d = _date(day)
    papers, cols, vecs_by = None, [], {}
    for m in models():
        try:
            ps, vecs = cs._day(m, d)
        except embed.NotReady as exc:
            raise ColdstartError(f"The papers of {day} are not ready yet (vectors not computed).") from exc
        if papers is None:
            papers = ps
        elif [p["key"] for p in ps] != [p["key"] for p in papers]:
            raise RuntimeError(f"{day}: encoders disagree on the day's papers")
        cols.append((vecs @ _seed_vectors(m, seeds).T).max(axis=1) if len(ps) else np.zeros(0))
        vecs_by[m] = vecs
    ex = dedupe.Index(seeds + _labeled_elsewhere(conn, profile_id, day))
    keep = [i for i, p in enumerate(papers) if ex.why(p) is None]
    S = np.stack(cols, axis=1)[keep] if keep else np.zeros((0, len(models())))
    kept = [papers[i] for i in keep]
    if vectors:
        return kept, S, {m: v[keep] for m, v in vecs_by.items()}
    return kept, S


def _order(profile_id: int, day: str, key: str) -> str:
    return hashlib.sha1(f"{profile_id}|{day}|{key}".encode()).hexdigest()


def compute(papers: list[dict], S: np.ndarray, profile_id: int, day: str,
            lr: dict[str, np.ndarray] | None = None):
    """per-list picks (best first) and the union in blind order: each list is the day's day_n() best papers (user
    12-17: a ranking, no threshold or cutoff). With LR probabilities (the interest has a model): each encoder's LR list
    only, most probable first; without: each encoder's nearest-seed list, highest cosine first (the cold start)"""
    picks, n = {}, day_n()
    if lr:
        for m, prob in lr.items():
            idx = np.argsort(-prob, kind="stable")[:n] if len(papers) else []
            picks[LR_PREFIX + m] = [papers[int(i)]["key"] for i in idx]
    else:
        for j, m in enumerate(models()):
            idx = np.argsort(-S[:, j], kind="stable")[:n] if len(papers) else []
            picks[m] = [papers[int(i)]["key"] for i in idx]
    union = {k for ks in picks.values() for k in ks}
    items = sorted(union, key=lambda k: _order(profile_id, day, k))
    return picks, items


# ---------------------------------------------------------------- feedback: logistic regression
# One model per interest, kept with its version (user 12-16): at the night's training (or Train now) it is retrained
# only if the interest's labels (seeds, saved and dismissed papers, user 12-17) changed since it was trained; the next day is recommended with it. Days already
# written are never re-scored with a newer model. Negatives: the dismissed papers and random papers of the interest's
# days, NEG_RATIO times the positives in all (user 12-17, Tim's design; 12-16 to 12-17: papers listed but not saved).


def _stored_vectors(model: str, d: dt.date, keys: set[str]) -> dict[str, np.ndarray]:
    """{key: vector} of those keys among a day's stored vectors (all enabled sources); read-only, no cache"""
    cs, _, embed, _, _ = _pipeline()
    from pipeline import sources
    out = {}
    for s in sources.enabled():
        ks, _, v = embed._read(embed._path(model, s.NAME, d))
        if v is None:
            continue
        for i, k in enumerate(ks):
            if k in keys:
                out[str(k)] = v[i]
    return out


def _label_state(conn: sqlite3.Connection, profile_id: int) -> dict:
    """one snapshot of what the interest's model learns from: the listing day of each listed paper, saved and
    dismissed keys among them (seeds left out: a seed is a positive as a seed), and the seed keys"""
    seeds = {r[0] for r in conn.execute("SELECT openalex_id FROM profile_seeds WHERE profile_id = ?", (profile_id,))}
    # only papers the feed can show (the results' rule): a listed paper the feed hides as a seed (by DOI or upload)
    # is neither a label nor an unsaved negative (module check 12-17)
    from .db.repos import candidates as candidates_repo
    visible = candidates_repo.feed_visible(conn, profile_id, in_years=False)
    day_of: dict[str, str] = {}
    for r in conn.execute("SELECT day, items_json FROM coldstart_days WHERE profile_id = ? ORDER BY day", (profile_id,)):
        for k in json.loads(r["items_json"]):
            if k in visible:
                day_of.setdefault(k, r["day"])
    saved, dismissed = set(), set()
    for r in conn.execute("""SELECT openalex_id, saved_at, dismissed_at FROM profile_candidates WHERE profile_id = ?
                             AND (saved_at IS NOT NULL OR dismissed_at IS NOT NULL)""", (profile_id,)):
        k = r["openalex_id"]
        if k in day_of and k not in seeds:
            (saved if r["saved_at"] is not None else dismissed).add(k)
    days, listed = [], set()
    for r in conn.execute("SELECT day, items_json FROM coldstart_days WHERE profile_id = ? ORDER BY day", (profile_id,)):
        days.append(r["day"])
        listed.update(json.loads(r["items_json"]))
    # never a random negative: anything the interest listed (visible or not now) or labeled, anywhere (review 12-17 M1)
    listed.update(r[0] for r in conn.execute(
        "SELECT openalex_id FROM profile_candidates WHERE profile_id = ? AND (saved_at IS NOT NULL OR dismissed_at IS NOT NULL)",
        (profile_id,)))
    return {"day_of": day_of, "saved": saved, "dismissed": dismissed, "seeds": seeds, "days": days, "listed": listed}


NEG_METHOD = "dismissed+random"   # in the signature: a model trained with other negatives is retrained once (12-17)


def _labels_sig(st: dict) -> str:
    """what decides a retrain: the labels, seeds, saved and dismissed papers (user 12-17, review M2: a dismissal is a
    negative, so it changes the model; 12-16 to 12-17 the positives only); plus whether any negative exists at all (a
    written day always gives random ones), so a model that could not train for want of one is retried once one does;
    plus the negatives' method"""
    has_neg = bool(st["dismissed"]) or bool(st["days"])
    return hashlib.sha1(("seeds\n" + "\n".join(sorted(st["seeds"])) + "\nsaved\n" + "\n".join(sorted(st["saved"]))
                         + "\ndismissed\n" + "\n".join(sorted(st["dismissed"]))
                         + f"\nneg {int(has_neg)} {NEG_METHOD}").encode()).hexdigest()


def _legacy_sig(st: dict) -> str:
    """the signature of a model trained before 12-17's negatives (no method in it): same labels, so the page does not
    say "your labels changed" for it, though tonight retrains it once with the new negatives"""
    save_days = {st["day_of"][k] for k in st["saved"]}
    has_neg = bool(st["dismissed"]) or any(d in save_days and k not in st["saved"] | st["seeds"]
                                           for k, d in st["day_of"].items())
    return hashlib.sha1(("seeds\n" + "\n".join(sorted(st["seeds"])) + "\nsaved\n" + "\n".join(sorted(st["saved"]))
                         + f"\nneg {int(has_neg)}").encode()).hexdigest()


def current_model(conn: sqlite3.Connection, profile_id: int):
    return conn.execute("SELECT * FROM coldstart_models WHERE profile_id = ? ORDER BY version DESC LIMIT 1",
                        (profile_id,)).fetchone()


def model_version(conn: sqlite3.Connection, profile_id: int, version: int | None):
    if version is None:
        return None
    return conn.execute("SELECT * FROM coldstart_models WHERE profile_id = ? AND version = ?",
                        (profile_id, version)).fetchone()


PARTIAL = ":partial"   # a model trained while a day could not be read: retrained the next night (user 12-17)


def _random_pool(conn: sqlite3.Connection, profile_id: int, st: dict, skipped: list | None = None) -> dict[str, str]:
    """{key: day} of the papers a random negative may be drawn from: every paper of the interest's days (the frozen
    pools, as scored) that it never listed or labeled and that is no seed or labeled paper by key, DOI or another
    version (the dedupe rule the lists use, review 12-17 M1). A day that cannot be read is skipped and logged
    (review 12-17 M2): its papers are simply not drawn, and the day is added to ``skipped``."""
    cs, dedupe, embed, _, _ = _pipeline()
    m = models()[0]
    ex = dedupe.Index(_seeds(conn, profile_id) + _labeled_elsewhere(conn, profile_id, ""))
    pool: dict[str, str] = {}
    for d in st["days"]:
        try:
            ps, _ = cs._day(m, _date(d))
        except Exception as exc:  # noqa: BLE001 -- a broken day must not stop the interest's training
            log.warning("coldstart.random_day_skipped", profile_id=profile_id, day=d, error=f"{type(exc).__name__}: {exc}")
            if skipped is not None:
                skipped.append(d)
            continue
        for p in ps:
            k = str(p["key"])
            if k not in st["listed"] and k not in st["seeds"] and ex.why(p) is None:
                pool.setdefault(k, d)
    return pool


def _negatives(st: dict, profile_id: int, sig: str, n_pos: int, pool: dict[str, str]) -> tuple[list[str], dict[str, str]]:
    """(dismissed keys, {random key: its day}) to train on (user 12-17, Tim's design): NEG_RATIO x the positives in
    all, half dismissed and half random papers of the interest's days (each day's whole frozen candidate pool), the
    other filling in when one is short. A random paper is never one the interest listed (it may be interesting),
    labeled, or a seed (``pool``, _random_pool). Fixed per model (the order hashes the model's signature)."""
    want = int(round(NEG_RATIO * n_pos))
    order = lambda k: hashlib.sha1(f"{profile_id}|{sig}|{k}".encode()).hexdigest()  # noqa: E731
    dis_all = sorted(st["dismissed"], key=order)
    rnd_all = sorted(pool, key=order)
    n_dis = min(len(dis_all), max(want - want // 2, want - len(rnd_all)))
    n_rnd = min(len(rnd_all), want - n_dis)
    return dis_all[:n_dis], {k: pool[k] for k in rnd_all[:n_rnd]}


def retrain_if_changed(conn: sqlite3.Connection, profile_id: int):
    """the night's training (or Train now) of one interest: its current model, retrained first if its labels changed (None: no
    LR yet, until the first saved paper). Takes seconds; train_tonight holds the interest's scan lock meanwhile."""
    st = _label_state(conn, profile_id)
    sig = _labels_sig(st)
    cur = current_model(conn, profile_id)
    if cur is not None and cur["sig"] == sig:
        return cur                                        # (a PARTIAL model never matches: retrained each night)
    if cur is None and not st["saved"]:
        return None                                       # nothing learned yet: nearest-seed lists only
    from sklearn.linear_model import LogisticRegression
    seeds = _seeds(conn, profile_id)
    by_day: dict[str, set] = {}
    for k in st["day_of"]:
        by_day.setdefault(st["day_of"][k], set()).add(k)
    weights, train = {}, {}
    skipped: list[str] = []
    pool = _random_pool(conn, profile_id, st, skipped)
    for m in models():
        P = _seed_vectors(m, seeds)
        pos = sorted(st["saved"])
        n_pos = len(P) + len(pos)
        dis, rnd = _negatives(st, profile_id, sig, n_pos, pool)
        need = set(pos) | set(dis) | set(rnd)
        for k, d in rnd.items():
            by_day.setdefault(d, set()).add(k)
        vec = {}
        for d, ks in by_day.items():
            if ks & need:
                vec.update(_stored_vectors(m, _date(d), ks & need))
        rows = [(vec[k], 1) for k in pos if k in vec] + [(vec[k], 0) for k in dis + sorted(rnd) if k in vec]
        X = np.vstack([P] + [v[None, :] for v, _ in rows]) if len(P) or rows else np.zeros((0, 1))
        y = np.array([1] * len(P) + [yy for _, yy in rows])
        train[m] = {"seeds": len(P), "saved": sum(1 for k in pos if k in vec),
                    "dismissed": sum(1 for k in dis if k in vec), "random": sum(1 for k in rnd if k in vec),
                    "missing": len(need) - sum(1 for k in need if k in vec)}
        if not len(y) or y.min() == y.max():
            train[m]["skipped"] = True
            continue
        lr = LogisticRegression(C=LR_C, class_weight="balanced", max_iter=5000).fit(X, y)
        weights[m] = {"w": [float(x) for x in lr.coef_[0]], "b": float(lr.intercept_[0])}
    if skipped:
        # trained on every label, but without random papers of these days: kept, and retrained the next night
        for t in train.values():
            t["days_skipped"] = list(skipped)
    version = (cur["version"] + 1) if cur is not None else 1
    try:
        conn.execute("INSERT INTO coldstart_models (profile_id, version, sig, weights_json, train_json) VALUES (?, ?, ?, ?, ?)",
                     (profile_id, version, sig + (PARTIAL if skipped else ""), json.dumps(weights), json.dumps(train)))
        conn.commit()
    except sqlite3.IntegrityError:      # trained at the same time elsewhere (the CLI beside the server): keep theirs
        conn.rollback()
        return current_model(conn, profile_id)
    log.info("coldstart.lr_trained", profile_id=profile_id, version=version,
             positives=next(iter(train.values()))["seeds"] + next(iter(train.values()))["saved"],
             dismissed=next(iter(train.values()))["dismissed"])
    return current_model(conn, profile_id)


def pending(conn: sqlite3.Connection, profile_id: int) -> bool:
    """whether the user's labels changed since the current model (the page says tonight's training will use them); a
    model trained before 12-17's negatives with the same labels is retrained tonight too, but nothing changed for the
    user (user 12-17: shown after labeling, gone after training)"""
    st = _label_state(conn, profile_id)
    cur = current_model(conn, profile_id)
    if cur is None:
        return bool(st["saved"])
    # the pre-12-17 signature only knew whether a dismissal existed, not which (review 12-17 re-check): it is accepted
    # only while there is none, else a new dismissal would not show
    ok = {_labels_sig(st)} | ({_legacy_sig(st)} if not st["dismissed"] else set())
    return cur["sig"].removesuffix(PARTIAL) not in ok


# ---------------------------------------------------------------- the night's training
TRAIN_CRON_DEFAULT, TRAIN_TZ_DEFAULT = "0 22 * * *", "America/New_York"
TRAINING_BUSY = ("Skipped: this interest's model was being updated (the night's training or Train now). "
                 "Scan now is paused until it finishes; try again in a few minutes.")
# every interest of the night's run, from its start until its own training ends (queued ones too): Scan now is
# refused for all of them meanwhile (user 12-16)
_TRAINING: dict[int, int] = {}      # interest -> number of runs still to train it (review 17 L4)
_TRAINING_LOCK = threading.Lock()


def _training_add(pids) -> None:
    with _TRAINING_LOCK:
        for p in pids:
            _TRAINING[p] = _TRAINING.get(p, 0) + 1


def _training_done(pid: int) -> None:
    with _TRAINING_LOCK:
        n = _TRAINING.get(pid, 0) - 1
        if n > 0:
            _TRAINING[pid] = n
        else:
            _TRAINING.pop(pid, None)
_SCHEDULED = False          # whether the server registered the night's training (rag_lib.scheduler.runner)


def mark_scheduled(on: bool) -> None:
    global _SCHEDULED
    _SCHEDULED = on


def train_schedule() -> tuple[str, str]:
    return (os.environ.get("RADAR_COLDSTART_TRAIN_CRON") or TRAIN_CRON_DEFAULT,
            os.environ.get("RADAR_COLDSTART_TRAIN_TZ") or TRAIN_TZ_DEFAULT)


def next_training_at() -> str | None:
    """when the next night's training starts (ISO, UTC); None when no training job is registered (scheduler off, a
    bad schedule, the CLI): the page then promises no time (user 12-16)"""
    if not _SCHEDULED:
        return None
    from apscheduler.triggers.cron import CronTrigger
    cron, tz = train_schedule()
    try:
        t = CronTrigger.from_crontab(cron, timezone=tz).get_next_fire_time(None, dt.datetime.now(dt.timezone.utc))
    except Exception:  # noqa: BLE001 -- a bad cron or an unknown zone (a KeyError) is no time, never a 500
        return None
    return t.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if t else None


def training(profile_id: int) -> bool:
    with _TRAINING_LOCK:
        return _TRAINING.get(profile_id, 0) > 0


def _train_one(db_path: str, pid: int, done: dict) -> None:
    """one interest's training; its scan lock is already held, and is released here whatever happens"""
    try:
        from .db import connect             # inside try: an import error still releases below (review 18 L1)
        conn = connect(db_path)
        try:
            if conn.execute("SELECT 1 FROM profiles WHERE id = ?", (pid,)).fetchone() is None:
                done["unchanged"] += 1          # deleted meanwhile (review 17 L1)
                return
            before = current_model(conn, pid)
            after = retrain_if_changed(conn, pid)
        finally:
            conn.close()
        changed = after is not None and (before is None or after["version"] != before["version"])
        done["trained" if changed else "unchanged"] += 1
    except Exception:  # noqa: BLE001 -- one interest failing must not stop the others; logged
        done["failed"] += 1
        log.exception("coldstart.train_failed", profile_id=pid)
    finally:
        _training_done(pid)
        from .scheduler.jobs import release_scan_lock
        release_scan_lock(pid)


class TrainBusy(ColdstartError):
    """Train now refused: a scan of the interest, or its training, is running"""


def train_now(db_path: str, profile_id: int) -> dict:
    """Train now (user 12-17): this interest's model, right away, exactly as the night's training does it (all the
    labels; a new version only if they changed). Refused while a scan of it or its training runs: the same lock as the
    night's run, so Scan now is paused meanwhile. Returns {"trained": a new version was made, "model": model_status}."""
    from .scheduler.jobs import take_scan_lock
    holder = take_scan_lock(profile_id, "training")
    if holder is not None:
        raise TrainBusy({"training": "This interest's model is already being trained; try again in a moment.",
                         "scan": "A scan of this interest is running. Train when it has finished."}.get(
            holder, "This interest is being changed (deleted or edited) right now; try again in a moment."))
    _training_add([profile_id])
    done = {"trained": 0, "unchanged": 0, "failed": 0}
    _train_one(db_path, profile_id, done)              # releases the lock and the training mark, whatever happens
    if done["failed"]:
        raise ColdstartError("Training failed (logged). The current model is unchanged; try again, or wait for the night's training.")
    from .db import connect
    conn = connect(db_path)
    try:
        return {"trained": done["trained"] == 1, "model": model_status(conn, profile_id)}
    finally:
        conn.close()


TRAIN_MAX_WAIT_DEFAULT = 6 * 3600.0       # seconds the night's run waits for running scans (review 18 L2)


def train_max_wait() -> float:
    """RADAR_COLDSTART_TRAIN_MAX_WAIT (seconds); after it the run gives up on interests whose scan is still running:
    they are trained the next night (their labels stay pending) and their Scan now is freed"""
    try:
        v = float(os.environ.get("RADAR_COLDSTART_TRAIN_MAX_WAIT", "") or TRAIN_MAX_WAIT_DEFAULT)
    except ValueError:
        return TRAIN_MAX_WAIT_DEFAULT
    return max(0.0, v) if math.isfinite(v) else TRAIN_MAX_WAIT_DEFAULT      # nan / inf: the default


def train_tonight(db_path: str, *, poll: float = 1.0, max_wait: float | None = None) -> dict:
    """the night's training: every live cold-start interest whose labels changed gets a new model. From the run's
    start no Scan now of any of its interests begins (_TRAINING). An interest whose scan is still running is trained
    once that scan ends (user 12-16), after the others, so one scan holds no one else up; a scan still running after
    train_max_wait() is given up on (gave_up) so the run always ends and the next night's run is not skipped."""
    from .db import connect
    from .scheduler.jobs import take_scan_lock
    conn = connect(db_path)
    try:
        pids = [int(r[0]) for r in conn.execute(
            """SELECT DISTINCT d.profile_id FROM coldstart_days d JOIN profiles p ON p.id = d.profile_id
               WHERE p.is_draft = 0 ORDER BY d.profile_id""")]
    finally:
        conn.close()
    done = {"trained": 0, "unchanged": 0, "failed": 0, "waited": 0, "gave_up": 0}
    limit = train_max_wait() if max_wait is None else max_wait
    _training_add(pids)                     # queued: no Scan now from the run's start
    left = set(pids)                        # this run's interests not yet trained
    try:
        waiting = []
        for pid in pids:
            if take_scan_lock(pid, "training") is None:
                left.discard(pid)
                _train_one(db_path, pid, done)
            else:
                waiting.append(pid)         # its scan began just before the run: after the others
        # each round tries every interest still waiting and trains whichever scan has ended: one long scan holds
        # only its own interest up (review 17 M1)
        t0, said = time.monotonic(), 0.0
        while waiting:
            for pid in list(waiting):
                if take_scan_lock(pid, "training") is None:
                    waiting.remove(pid)
                    done["waited"] += 1
                    left.discard(pid)
                    _train_one(db_path, pid, done)
            if waiting and time.monotonic() - t0 >= limit:
                done["gave_up"] = len(waiting)          # left: their Scan now is freed in finally
                log.warning("coldstart.train_gave_up", profile_ids=waiting, seconds=int(time.monotonic() - t0))
                break
            if waiting:
                if time.monotonic() - t0 - said >= 600:
                    said = time.monotonic() - t0
                    log.warning("coldstart.train_still_waiting", profile_ids=waiting, seconds=int(said))
                time.sleep(poll)
    finally:                                # nothing of this run stays blocked, whatever happened
        for pid in left:
            _training_done(pid)
    log.info("coldstart.train_tonight", **done)
    return done


def model_status(conn: sqlite3.Connection, profile_id: int) -> dict:
    """for the page: the model the next Scan now uses, whether tonight's training will update it, and when"""
    cur = current_model(conn, profile_id)
    return {
        "version": int(cur["version"]) if cur is not None else None,
        # whether Scan now recommends with it: an encoder in use was trained (not skipped for one kind of example)
        "usable": cur is not None and any(m in models() for m in json.loads(cur["weights_json"] or "{}")),
        "trainedAt": cur["created_at"] if cur is not None else None,
        "train": json.loads(cur["train_json"]) if cur is not None else None,
        "pending": pending(conn, profile_id),
        "training": training(profile_id),
        "nextTrainingAt": next_training_at(),
    }


def apply_model(model_row, cand_vecs: dict[str, np.ndarray]):
    """(LR probabilities of the candidates per encoder, the model's training counts with its version), or
    (None, None) without a model or with no encoder trained"""
    if model_row is None:
        return None, None
    weights = json.loads(model_row["weights_json"])
    if not weights:
        return None, None
    probs = {}
    for m, wb in weights.items():
        if m not in models():
            continue                    # an encoder no longer in use (a model trained before 12-17)
        v = cand_vecs.get(m)
        if v is None or not len(v):
            probs[m] = np.zeros(0 if v is None else len(v))
            continue
        z = v @ np.asarray(wb["w"], dtype=np.float64) + wb["b"]
        probs[m] = 1.0 / (1.0 + np.exp(-z))
    if not probs:
        return None, None
    train = json.loads(model_row["train_json"])
    train = {m: {**t, "version": int(model_row["version"])} for m, t in train.items() if m in probs}
    return probs, train


# ---------------------------------------------------------------- days
def _day_row(conn, profile_id, day):
    return conn.execute("SELECT * FROM coldstart_days WHERE profile_id = ? AND day = ?", (profile_id, day)).fetchone()


def _newest_day(conn, profile_id):
    return conn.execute("SELECT * FROM coldstart_days WHERE profile_id = ? ORDER BY day DESC LIMIT 1", (profile_id,)).fetchone()


def _day_items(conn, profile_id, day) -> list[str]:
    r = _day_row(conn, profile_id, day)
    return json.loads(r["items_json"]) if r is not None else []


def day_keys(conn, profile_id, day: str | None) -> set[str]:
    """the papers the feed shows for an interest in cold-start mode: those listed on ``day``, or on its newest day"""
    r = _day_row(conn, profile_id, day) if day else _newest_day(conn, profile_id)
    return set(json.loads(r["items_json"])) if r is not None else set()


def _locked_msg(day: str) -> str:
    return f"{day} is locked: its first paper has been labeled."


def write_day(conn: sqlite3.Connection, profile_id: int, day: str, run_id: int | None, *, model=None) -> dict:
    """(re)compute an unlocked day's list and store it as the interest's candidates for that day

    Scoring takes seconds and runs outside any transaction; the write then happens under BEGIN IMMEDIATE, which a
    Save / Dismiss also takes (the lock is set in the label's own transaction, rag_lib/api/services/radar._set),
    and re-checks there that the day is still unlocked and none of its listed papers is labeled (review 5 M1).
    """
    row = _day_row(conn, profile_id, day)
    if row is not None and row["locked_at"] is not None:
        raise DayLocked(_locked_msg(day))
    papers, S, V = scored(conn, profile_id, day, vectors=True)
    probs, train = apply_model(model, V)
    picks, items = compute(papers, S, profile_id, day, probs)
    n = day_n()
    by_key = {p["key"]: p for p in papers}
    if conn.in_transaction:
        conn.commit()
    conn.execute("BEGIN IMMEDIATE")
    try:
        row = _day_row(conn, profile_id, day)
        if row is not None and row["locked_at"] is not None:
            raise DayLocked(_locked_msg(day))
        old = json.loads(row["items_json"]) if row is not None else []
        for k in old:
            c = conn.execute("SELECT 1 FROM profile_candidates WHERE profile_id = ? AND openalex_id = ?"
                             " AND (saved_at IS NOT NULL OR dismissed_at IS NOT NULL)", (profile_id, k)).fetchone()
            if c is not None:
                raise DayLocked(_locked_msg(day))
        # the previous list of this unlocked day had no label (a label locks the day): its rows go
        for k in old:
            if k not in items:
                conn.execute(
                    "DELETE FROM profile_candidates WHERE profile_id = ? AND openalex_id = ?"
                    " AND saved_at IS NULL AND dismissed_at IS NULL AND vaulted_at IS NULL",
                    (profile_id, k),
                )
        for pos, k in enumerate(items):
            p = by_key[k]
            conn.execute(
                """INSERT INTO papers (openalex_id, doi, title, abstract, year, venue, publication_date, source)
                   VALUES (?, ?, ?, ?, ?, ?, ?, 'pubmed')
                   ON CONFLICT(openalex_id) DO UPDATE SET doi = COALESCE(excluded.doi, doi),
                     title = COALESCE(NULLIF(excluded.title, ''), title),
                     abstract = COALESCE(NULLIF(excluded.abstract, ''), abstract), venue = excluded.venue""",
                (k, p["ids"].get("doi") or None, p["title"] or "(no title)", p["abstract"] or None,
                 int(p["pub_year"]) if str(p.get("pub_year") or "").isdigit() else None,
                 p.get("journal") or None, p.get("online_date") or p.get("date") or None),
            )
            # score = the blind position only (first card = highest); no cosine is stored where the feed shows it
            conn.execute(
                """INSERT INTO profile_candidates (profile_id, openalex_id, score, tier_used, gather_run_id,
                     score_raw, score_pct, score_blended)
                   VALUES (?, ?, ?, 'coldstart', ?, NULL, NULL, NULL)
                   ON CONFLICT(profile_id, openalex_id) DO UPDATE SET score = excluded.score,
                     gather_run_id = excluded.gather_run_id, tier_used = 'coldstart',
                     score_raw = NULL, score_pct = NULL, score_blended = NULL""",
                (profile_id, k, 1.0 - pos / max(1, len(items)), run_id),
            )
        cur = conn.execute(
            """INSERT INTO coldstart_days (profile_id, day, thresholds_json, picks_json, items_json, gather_run_id,
                 train_json, model_version)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(profile_id, day) DO UPDATE SET thresholds_json = excluded.thresholds_json,
                 picks_json = excluded.picks_json, items_json = excluded.items_json, train_json = excluded.train_json,
                 model_version = excluded.model_version
               WHERE coldstart_days.locked_at IS NULL""",
            # thresholds_json: the rule the lists were made with (days before 12-17 evening: per-encoder thresholds)
            (profile_id, day, json.dumps({"top": n}), json.dumps(picks), json.dumps(items), run_id,
             json.dumps(train) if train else None, int(model["version"]) if model is not None else None),
        )
        if cur.rowcount != 1:
            raise DayLocked(_locked_msg(day))
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    return {"day": day, "items": len(items)}


def scan(conn: sqlite3.Connection, profile_id: int, run_id: int | None, *, first: bool) -> dict:
    """the scan of a cold-start interest: its first day on its first scan, else the next newer day not yet done (the
    previous one need not be fully labeled), with the model trained last night"""
    ds = days()
    if not ds:
        raise ColdstartError("No complete PubMed day is available yet.")
    model = current_model(conn, profile_id)                # the latest trained model; Scan now never trains (user 12-16)
    newest = _newest_day(conn, profile_id)
    if first or newest is None:
        day = first_day(ds)
    else:
        # the oldest day not yet done after the interest's first one: normally the next newer day, but also a day
        # that became complete in the pipeline only after a newer one had been done (review 5 L9)
        done = {r["day"] for r in conn.execute("SELECT day FROM coldstart_days WHERE profile_id = ?", (profile_id,))}
        start = min(done)
        todo = sorted(d for d in ds if d > start and d not in done)
        if not todo:
            return {"day": None, "items": 0, "message": f"No new PubMed day yet: {newest['day']} is the latest."}
        day = todo[0]
    r = _day_row(conn, profile_id, day)
    if r is not None and r["locked_at"] is not None:
        return {"day": day, "items": len(json.loads(r["items_json"])), "message": f"{day} is already labeled."}
    try:
        out = write_day(conn, profile_id, day, run_id, model=model)
    except DayLocked:
        r = _day_row(conn, profile_id, day)
        return {"day": day, "items": len(json.loads(r["items_json"])), "message": f"{day} is already labeled."}
    out["message"] = f"{out['items']} papers from {day}."
    return out


def on_label(conn: sqlite3.Connection, profile_id: int, openalex_id: str) -> None:
    """a Save or Dismiss: the day(s) listing this paper are locked from now on

    Runs inside the label's own write transaction (candidates_repo.set_state's on_change); does not commit.
    """
    conn.execute(
        """UPDATE coldstart_days SET locked_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
           WHERE profile_id = ? AND locked_at IS NULL
             AND EXISTS (SELECT 1 FROM json_each(items_json) WHERE value = ?)""",
        (profile_id, openalex_id),
    )


def results(conn: sqlite3.Connection, profile_id: int) -> list[dict]:
    """per day, newest first: how far labeling is; per-encoder results only once every paper of the day is labeled"""
    out = []
    # only what the feed can show is counted, by the feed's own rules (a paper since made a seed, by key, DOI or upload,
    # leaves the feed and the count; no year range in cold-start mode), so a day shown in full can be finished
    from .db.repos import candidates as candidates_repo
    visible = candidates_repo.feed_visible(conn, profile_id, in_years=False)
    for r in conn.execute("SELECT * FROM coldstart_days WHERE profile_id = ? ORDER BY day DESC", (profile_id,)).fetchall():
        items = [k for k in json.loads(r["items_json"]) if k in visible]
        picks = {m: [k for k in ks if k in visible] for m, ks in json.loads(r["picks_json"]).items()}
        lab = {}
        for k in items:
            c = conn.execute("SELECT saved_at, dismissed_at FROM profile_candidates WHERE profile_id = ? AND openalex_id = ?",
                             (profile_id, k)).fetchone()
            if c is not None and c["saved_at"] is not None:
                lab[k] = 1
            elif c is not None and c["dismissed_at"] is not None:
                lab[k] = 0
        done = bool(items) and len(lab) == len(items)
        res = None
        if done:
            res = {}
            for m in picks:                 # the lists the day was written with (before 12-17: all three encoders)
                ls = [lab[k] for k in picks[m]]
                res[m] = {"shown": len(ls), "interested": sum(ls), "precision": round(sum(ls) / len(ls), 3) if ls else None}
                # the same size as an LR list, for a fair comparison (method review 12-16): picks are best first
                top = ls[:LR_K]
                res[m]["top"] = {"n": len(top), "interested": sum(top),
                                 "precision": round(sum(top) / len(top), 3) if top else None}
        train = json.loads(r["train_json"]) if r["train_json"] else None
        # a day of 12-17 afternoon the LR recommended none of, for which the user chose the nearest-seed list
        fallback = (train or {}).pop("fallback", None)
        train = train or None
        out.append({"fallback": fallback, "day": r["day"], "items": len(items), "labeled": len(lab), "done": done, "locked": r["locked_at"] is not None,
                    # {"top": n} since 12-17 evening; per-encoder thresholds before
                    "rule": json.loads(r["thresholds_json"]), "results": res,
                    "lr": any(k.startswith(LR_PREFIX) for k in picks), "train": train if done else None})
    return out


if __name__ == "__main__":       # test site / rehearsal: run the night's training now (python -m rag_lib.coldstart train)
    import sys as _sys
    if _sys.argv[1:] != ["train"]:
        raise SystemExit("usage: python -m rag_lib.coldstart train   (needs RADAR_DB_PATH; run with no scan going on)")
    print(json.dumps(train_tonight(os.environ["RADAR_DB_PATH"])))
