"""Cold-start mode (test site, 2026-12-14; rag_lib/coldstart.py, tests_func/records/47).

Runs the real API against a temp DB and a temp pipeline store holding two PubMed days whose vectors a fake encoder
made (no GPU, no network): save (first scan = latest day, each list its day's N best: RADAR_COLDSTART_DAY_N, 6 here)
-> blind feed -> first label locks the day -> results only when all labeled -> Scan now takes the next newer day,
skipping papers labeled before. The pipeline code itself is this repository's pipeline/ (or RADAR_PIPELINE_SRC/pipeline)."""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import os
import sys

import httpx
import numpy as np
import pytest

from rag_lib.api import settings as settings_module
from rag_lib.db import apply_migrations, connect
from rag_lib.db.repos import papers as papers_repo
from rag_lib.db.repos import profiles as profiles_repo
from rag_lib.db.repos import users as users_repo
from rag_lib.db.repos import embeddings as embeddings_repo

PIPELINE_SRC = os.environ.get("RADAR_PIPELINE_SRC") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(PIPELINE_SRC, "pipeline")), reason="pipeline code not here")

D1, D2 = dt.date(2026, 12, 10), dt.date(2026, 12, 11)
N = 40


def _pl():
    if PIPELINE_SRC not in sys.path:
        sys.path.insert(0, PIPELINE_SRC)
    from pipeline import config, embed, paper, coldstart as pcs
    from pipeline.store import papers as store
    return config, embed, paper, pcs, store


def _cand(paper, pmid, title, doi=""):
    return paper.make("pubmed", pmid, ids={"pmid": pmid, **({"doi": doi} if doi else {})}, title=title,
                      abstract=f"abstract of {title}", journal="J Test", date="2026-12-11", pub_year="2026")


def _vec(model, title):
    """seeds point along axis 0; 'cand <i> ...' has cosine 1 - i/50 to it (MedCPT a little lower)"""
    from pipeline import embed
    v = np.zeros(embed.DIMS[model], np.float32)
    if title.startswith("cand "):
        c = 1 - int(title.split()[1]) / 50 - (0.02 if model == "medcpt" else 0)
        v[0] = c; v[1] = np.sqrt(max(0.0, 1 - c * c))
    else:
        v[0] = 1
    return v


@pytest.fixture()
def env(tmp_path, monkeypatch):
    config, embed, paper, pcs, store = _pl()
    monkeypatch.setattr(config, "DATA", str(tmp_path / "pipeline"))
    monkeypatch.setattr(embed, "_encode", lambda m, ps: np.stack([_vec(m, p["title"]) for p in ps]) if ps else np.zeros((0, embed.DIMS[m]), np.float32))
    pcs._CACHE.clear()
    monkeypatch.setenv("RADAR_COLDSTART_ENABLED", "true")
    monkeypatch.setenv("RADAR_COLDSTART_DAY_N", "6")     # each list: the day's 6 best (user 12-17: top N, no threshold)
    monkeypatch.setenv("RADAR_PIPELINE_SRC", PIPELINE_SRC)
    for d, start in ((D1, 0), (D2, 0)):
        ps = [_cand(paper, str(43300000 + 1000 * (d == D2) + i), f"cand {i} on {d}", doi=f"10.5555/{d}.{i}") for i in range(start, N)]
        ps.append(_cand(paper, "43399990", "Correction to: cand stuff"))
        ps[-1]["types"] = ["Published Erratum"]
        ps = [dict(p, date=d.isoformat()) for p in ps]
        store.write_day("pubmed", d, ps, {"source": "pubmed", "date": d.isoformat(), "expected": len(ps), "complete": True,
                                          "fetch_complete": True, "deficit": {}, "clean": True})
        for m in embed.MODELS:
            embed.day_vectors(m, "pubmed", d)
    db = tmp_path / "radar.db"
    monkeypatch.setenv("RADAR_DB_PATH", str(db))
    monkeypatch.setenv("RADAR_VAULT_DIR", str(tmp_path / "vault"))
    monkeypatch.setenv("RADAR_CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("RADAR_LOG_JSON", "false")
    monkeypatch.setenv("RADAR_RERANKER_ENABLED", "false")
    settings_module.get_settings.cache_clear()
    conn = connect(db); apply_migrations(conn)
    users_repo.upsert(conn, "demo@example.com")
    conn.close()
    from rag_lib.api.app import create_app
    app = create_app()
    yield {"app": app, "db": db, "store": store, "embed": embed, "paper": paper}
    settings_module.get_settings.cache_clear()


def _req(app, method, path, **kw):
    async def run():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
                return await c.request(method, path, **kw)
    return asyncio.run(run())


def _draft_with_seeds(env, name="Gene regulation"):
    r = _req(env["app"], "POST", "/api/profiles/draft", json={"name": name, "embedding_model": "placeholder-v1"})
    assert r.status_code == 200, r.text
    slug = r.json()["slug"]
    conn = connect(env["db"])
    pid = int(conn.execute("SELECT id FROM profiles WHERE slug = ?", (slug,)).fetchone()["id"])
    for i in range(3):
        oa = f"W900000{i}"
        papers_repo.upsert(conn, {"openalex_id": oa, "title": f"seed paper {i}", "abstract": "seed abstract",
                                  "doi": "10.5555/2026-12-11.39" if i == 2 else None, "year": 2025, "source": "upload"})
        v = np.random.default_rng(i).standard_normal(64).astype("float32"); v /= np.linalg.norm(v)
        embeddings_repo.upsert(conn, oa, "placeholder-v1", v)
        profiles_repo.attach_seed(conn, pid, oa)
    conn.close()
    return slug, pid


def _db(env):
    return connect(env["db"])


def _rewrite(env, pid, day="2026-12-11"):
    """write an unlocked day again (as a repeated save's first scan does), with the model it was recommended with"""
    from rag_lib import coldstart
    conn = _db(env)
    try:
        row = coldstart._day_row(conn, pid, day)
        mv = coldstart.model_version(conn, pid, row["model_version"]) if row is not None and row["model_version"] else None
        return coldstart.write_day(conn, pid, day, None, model=mv)
    finally:
        conn.close()


def test_status_and_off_mode(env, monkeypatch):
    s = _req(env["app"], "GET", "/api/coldstart/status").json()
    assert s["enabled"] and s["latestDay"] == "2026-12-11" and s["days"] == ["2026-12-11", "2026-12-10"]
    monkeypatch.setenv("RADAR_COLDSTART_ENABLED", "false")
    assert _req(env["app"], "GET", "/api/coldstart/status").json() == {"enabled": False}
    assert _req(env["app"], "GET", "/api/coldstart/x/results").status_code == 404


def test_full_flow(env, monkeypatch):
    monkeypatch.setenv("RADAR_COLDSTART_MODELS", "specter2,medcpt,gte_large")    # the three-encoder machinery (kept)
    app = env["app"]
    slug, pid = _draft_with_seeds(env)
    # user 12-17: no threshold, so no wizard scoring and nothing to set: those routes are gone
    assert _req(app, "GET", f"/api/coldstart/{slug}/calibration").status_code in (404, 405)
    assert _req(app, "PUT", f"/api/coldstart/{slug}/thresholds", json={"thresholds": {"specter2": 0.9}}).status_code in (404, 405)
    assert _req(app, "GET", "/api/coldstart/status").json()["dayN"] == 6

    r = _req(app, "POST", "/api/profiles", json={"slug": slug, "threshold": 0.5, "selected_topic_ids": []})
    assert r.status_code == 200, r.text
    conn = _db(env)
    assert not conn.execute("SELECT is_draft FROM profiles WHERE id = ?", (pid,)).fetchone()["is_draft"]
    day = conn.execute("SELECT * FROM coldstart_days WHERE profile_id = ?", (pid,)).fetchall()
    assert [d["day"] for d in day] == ["2026-12-11"]
    picks = json.loads(day[0]["picks_json"]); items = json.loads(day[0]["items_json"])
    # each encoder's 6 highest (cos 1 - i/50; MedCPT the same order): i <= 5, best first; the erratum never, and the
    # paper whose DOI equals a seed's DOI is skipped
    assert [len(picks[m]) for m in ("specter2", "medcpt", "gte_large")] == [6, 6, 6]
    assert picks["specter2"] == [f"pubmed:{43301000 + i}" for i in range(6)]
    assert len(items) == 6 and set(items) == set().union(*map(set, picks.values()))
    assert json.loads(day[0]["thresholds_json"]) == {"top": 6}                     # the rule the day was made with
    assert set(picks) == {"specter2", "medcpt", "gte_large"} and day[0]["train_json"] is None   # no label yet: no LR
    assert items != sorted(items)                                                 # blind order, not by score
    conn.close()

    feed = _req(app, "GET", f"/api/radar/daily?profile={slug}").json()
    cards = feed["cards"]
    assert [x["id"] for x in cards] == items                                       # the feed shows the blind list
    assert all(x.get("similarity") is None for x in cards)                          # no cosine reaches the page

    res = _req(app, "GET", f"/api/coldstart/{slug}/results").json()
    assert res["days"][0]["labeled"] == 0 and not res["days"][0]["locked"] and res["days"][0]["results"] is None
    assert res["days"][0]["rule"] == {"top": 6} and res["dayN"] == 6

    # an unlocked day written again (a repeated save's first scan), now with 8 a day: rows replaced cleanly
    monkeypatch.setenv("RADAR_COLDSTART_DAY_N", "8")
    assert _rewrite(env, pid)["items"] == 8
    conn = _db(env)
    items2 = json.loads(conn.execute("SELECT items_json FROM coldstart_days WHERE profile_id = ?", (pid,)).fetchone()[0])
    n_rows = conn.execute("SELECT count(*) FROM profile_candidates WHERE profile_id = ?", (pid,)).fetchone()[0]
    conn.close()
    assert len(items2) == 8 and n_rows == 8          # i <= 7; no stale rows

    # the first label locks the day
    r = _req(app, "POST", "/api/radar/cards/save", json={"card_id": items2[0], "profile": slug})
    assert r.status_code == 200, r.text
    res = _req(app, "GET", f"/api/coldstart/{slug}/results").json()["days"][0]
    assert res["locked"] and res["labeled"] == 1 and res["results"] is None
    from rag_lib import coldstart
    with pytest.raises(coldstart.DayLocked):
        _rewrite(env, pid)                                                         # locked day unchanged
    conn = _db(env)
    assert json.loads(conn.execute("SELECT items_json FROM coldstart_days WHERE profile_id = ?", (pid,)).fetchone()[0]) == items2
    conn.close()

    # label the rest: rank 0 and 1 interested, others not
    ranked = sorted(items2)                         # PMID 43301000+i: sorted ids = rank order
    for k in items2[1:]:
        act = "save" if k in ranked[:2] else "dismiss"
        assert _req(app, "POST", f"/api/radar/cards/{act}", json={"card_id": k, "profile": slug, "on": True}).status_code == 200
    if items2[0] not in ranked[:2]:                  # the first save was a probe: make it a "not interested"
        _req(app, "POST", "/api/radar/cards/dismiss", json={"card_id": items2[0], "profile": slug, "on": True})
    res = _req(app, "GET", f"/api/coldstart/{slug}/results").json()["days"][0]
    assert res["done"]
    R = res["results"]
    assert R["specter2"]["shown"] == 8 and R["specter2"]["interested"] == 2 and R["specter2"]["precision"] == 0.25
    assert R["medcpt"]["shown"] == 8 and R["medcpt"]["interested"] == 2 and R["medcpt"]["precision"] == 0.25
    assert R["specter2"]["top"] == {"n": 8, "interested": 2, "precision": 0.25}

    # Scan now: no newer day than 12-11 -> nothing new, a clean run
    r = _req(app, "POST", f"/api/profiles/{slug}/gather-now")
    assert r.status_code in (200, 202), r.text


def test_scan_now_takes_next_day_and_skips_labeled(env):
    app = env["app"]
    slug, pid = _draft_with_seeds(env, "Second interest")
    # make 12-10 the latest the interest has: save on 12-10 by hiding 12-11 for the first scan
    from rag_lib import coldstart
    conn = _db(env)
    conn.execute("UPDATE profiles SET is_draft = 0 WHERE id = ?", (pid,)); conn.commit()
    coldstart.write_day(conn, pid, "2026-12-10", None)
    items10 = json.loads(conn.execute("SELECT items_json FROM coldstart_days WHERE profile_id = ?", (pid,)).fetchone()[0])
    conn.close()
    _req(app, "POST", "/api/radar/cards/dismiss", json={"card_id": items10[0], "profile": slug, "on": True})
    # 12-11 has a paper with the same title as one labeled on 12-10 under another PMID
    conn = _db(env)
    title = conn.execute("SELECT title FROM papers WHERE openalex_id = ?", (items10[0],)).fetchone()[0]
    conn.close()
    out = coldstart.scan(_db(env), pid, None, first=False)
    assert out["day"] == "2026-12-11" and out["items"] > 0
    conn = _db(env)
    items11 = json.loads(conn.execute("SELECT items_json FROM coldstart_days WHERE profile_id = ? AND day = '2026-12-11'", (pid,)).fetchone()[0])
    titles11 = [conn.execute("SELECT title FROM papers WHERE openalex_id = ?", (k,)).fetchone()[0] for k in items11]
    conn.close()
    assert title not in titles11
    assert coldstart.scan(_db(env), pid, None, first=False)["day"] is None        # nothing newer


def test_feed_cards_carry_no_score(env):
    app = env["app"]
    slug, pid = _draft_with_seeds(env, "Third")
    assert _req(app, "POST", "/api/profiles", json={"slug": slug, "threshold": 0.5, "selected_topic_ids": []}).status_code == 200
    cards = _req(app, "GET", f"/api/radar/daily?profile={slug}").json()["cards"]
    assert cards and all(x.get("similarity") is None and x["score"] == 0 and x["centroidCos"] == 0 for x in cards)
    assert len({x["bucket"] for x in cards}) == 1                                   # the bucket says nothing either
    conn = _db(env)
    rows = conn.execute("SELECT score_raw, score_pct, score_blended, score_reranker_raw FROM profile_candidates WHERE profile_id = ?", (pid,)).fetchall()
    conn.close()
    assert all(r["score_raw"] is None and r["score_pct"] is None and r["score_blended"] is None for r in rows)
    # nor any other place that lists a labeled paper (leak probe 12-16: the feedback list carried the blind position)
    first = max(cards, key=lambda x: x["id"])["id"]
    assert _req(app, "POST", "/api/radar/cards/save", json={"card_id": first, "profile": slug, "on": True}).status_code == 200
    assert _req(app, "POST", "/api/radar/cards/dismiss", json={"card_id": cards[0]["id"], "profile": slug, "on": True}).status_code == 200
    saved = _req(app, "GET", f"/api/profiles/{slug}/saved").json()
    events = _req(app, "GET", f"/api/profiles/{slug}/feedback").json()
    assert saved and all(x["score"] in (0, None) for x in saved)
    assert events and all(x["score"] in (0, None) for x in events)


def _save(env, name):
    slug, pid = _draft_with_seeds(env, name)
    assert _req(env["app"], "POST", "/api/profiles", json={"slug": slug, "threshold": 0.5, "selected_topic_ids": []}).status_code == 200
    return slug, pid


def _items(env, pid, day="2026-12-11"):
    conn = _db(env)
    try:
        return json.loads(conn.execute("SELECT items_json FROM coldstart_days WHERE profile_id = ? AND day = ?", (pid, day)).fetchone()[0])
    finally:
        conn.close()



def test_redo_removes_stale_rows_and_guards(env, monkeypatch):
    monkeypatch.setenv("RADAR_COLDSTART_MODELS", "specter2,medcpt,gte_large")    # the three-encoder machinery (kept)
    from rag_lib import coldstart
    from rag_lib.db.repos import profiles as profiles_repo
    from rag_lib.scoring.rescore import rescore_candidates
    app = env["app"]
    slug, pid = _save(env, "Redo")
    assert len(_items(env, pid)) == 6
    monkeypatch.setenv("RADAR_COLDSTART_DAY_N", "4")                  # written again with 4 a day: i <= 3
    assert _rewrite(env, pid)["items"] == 4
    items = _items(env, pid)
    conn = _db(env)
    rows = {x[0] for x in conn.execute("SELECT openalex_id FROM profile_candidates WHERE profile_id = ?", (pid,))}
    conn.close()
    assert len(items) == 4 and rows == set(items)                                  # the 2 dropped rows are gone
    assert [x["id"] for x in _req(app, "GET", f"/api/radar/daily?profile={slug}").json()["cards"]] == items

    # a failed write changes nothing (review 5 L5)
    conn = _db(env)
    conn.execute("DELETE FROM profile_seeds WHERE profile_id = ?", (pid,)); conn.commit(); conn.close()
    monkeypatch.setenv("RADAR_COLDSTART_DAY_N", "6")
    with pytest.raises(coldstart.ColdstartError):
        _rewrite(env, pid)
    assert _items(env, pid) == items
    conn = _db(env)
    for i in range(3):
        profiles_repo.attach_seed(conn, pid, f"W900000{i}")
    conn.close()

    # the old pool rescoring writes no score onto cold-start rows
    conn = _db(env)
    rescore_candidates(conn, pid)
    assert all(r[0] is None for r in conn.execute("SELECT score_raw FROM profile_candidates WHERE profile_id = ?", (pid,)))
    conn.close()

    # a label locks the day in its own transaction; a redo that started before it cannot rewrite the day (M1)
    r = _req(app, "POST", "/api/radar/cards/dismiss", json={"card_id": items[0], "profile": slug, "on": True})
    assert r.status_code == 200
    conn = _db(env)
    assert conn.execute("SELECT locked_at FROM coldstart_days WHERE profile_id = ?", (pid,)).fetchone()[0] is not None
    conn.execute("UPDATE coldstart_days SET locked_at = NULL WHERE profile_id = ?", (pid,)); conn.commit()  # as if read before the label
    with pytest.raises(coldstart.DayLocked):
        coldstart.write_day(conn, pid, "2026-12-11", None)
    conn.close()
    assert _items(env, pid) == items

    # a listed paper made a seed leaves the day's count (review 5 L9)
    conn = _db(env)
    profiles_repo.attach_seed(conn, pid, items[1])
    conn.close()
    assert _req(app, "GET", f"/api/coldstart/{slug}/results").json()["days"][0]["items"] == 3


def test_each_list_is_its_days_top_n(monkeypatch):
    """user 12-17 (Tim's review: a ranking, not a threshold): a list is its day's N best, most similar or most probable
    first, ties in the day's order; an LR that finds every paper unlikely still recommends its N most probable (no
    empty day, nothing to ask); N is RADAR_COLDSTART_DAY_N, 1 to 200"""
    from rag_lib import coldstart
    papers = [{"key": f"k{i}"} for i in range(10)]
    S = np.array([[0.5], [0.9], [0.7], [0.9], [0.1], [0.8], [0.2], [0.3], [0.6], [0.4]])
    monkeypatch.setenv("RADAR_COLDSTART_MODELS", "specter2")
    monkeypatch.setenv("RADAR_COLDSTART_DAY_N", "3")
    picks, items = coldstart.compute(papers, S, 1, "2026-12-11")
    assert picks == {"specter2": ["k1", "k3", "k5"]} and sorted(items) == ["k1", "k3", "k5"]
    low = {"specter2": np.array([0.01, 0.02, 0.03, 0.001, 0.0, 0.05, 0.04, 0.0, 0.0, 0.0])}
    picks, items = coldstart.compute(papers, S, 1, "2026-12-11", low)
    assert picks == {"lr:specter2": ["k5", "k6", "k2"]} and len(items) == 3
    monkeypatch.setenv("RADAR_COLDSTART_DAY_N", "50")                      # more than the day has: all of it
    assert len(coldstart.compute(papers, S, 1, "2026-12-11")[0]["specter2"]) == 10
    assert coldstart.compute([], np.zeros((0, 1)), 1, "2026-12-11") == ({"specter2": []}, [])
    for raw, n in (("0", 1), ("999", 200), ("x", 20), ("", 20)):
        monkeypatch.setenv("RADAR_COLDSTART_DAY_N", raw)
        assert coldstart.day_n() == n, raw
    assert not hasattr(coldstart, "LR_CUTOFF") and not hasattr(coldstart, "set_thresholds")



def test_lr_lists_learn_from_labels(env, monkeypatch):
    """Tim's feedback step (user 12-16): once the interest has labels, the next day adds one LR list per encoder,
    trained on seeds + saved (positive) and dismissed + papers listed but not saved on days with a save (negative,
    about NEG_RATIO x the positives). 12-10 is left partly unlabeled: Scan now does not wait for it."""
    from rag_lib import coldstart
    app = env["app"]
    slug, pid = _draft_with_seeds(env, "Feedback")
    monkeypatch.setenv("RADAR_COLDSTART_DAY_N", "200")                  # 12-10 lists every candidate
    conn = _db(env)
    conn.execute("UPDATE profiles SET is_draft = 0 WHERE id = ?", (pid,)); conn.commit()
    coldstart.write_day(conn, pid, "2026-12-10", None)
    conn.close()
    monkeypatch.setenv("RADAR_COLDSTART_DAY_N", "6")
    rank = lambda k: int(k[len("pubmed:"):]) - 43300000                 # cand i on 12-10 has PMID 43300000 + i
    rank11 = lambda k: int(k[len("pubmed:"):]) - 43301000
    # the user likes the papers FAR from the seeds and not the near ones: an LR must learn that, nearest-seed cannot
    conn = _db(env)
    items10 = json.loads(conn.execute("SELECT items_json FROM coldstart_days WHERE profile_id = ?", (pid,)).fetchone()[0])
    conn.close()
    assert len(items10) == N
    liked = [k for k in items10 if rank(k) >= 30]
    disliked = [k for k in items10 if rank(k) < 10]
    for k in liked:
        assert _req(app, "POST", "/api/radar/cards/save", json={"card_id": k, "profile": slug}).status_code == 200
    for k in disliked:
        assert _req(app, "POST", "/api/radar/cards/dismiss", json={"card_id": k, "profile": slug, "on": True}).status_code == 200

    assert coldstart.train_tonight(env["db"])["trained"] == 1           # the night after the labels (user 12-16)
    out = coldstart.scan(_db(env), pid, None, first=False)
    assert out["day"] == "2026-12-11"
    conn = _db(env)
    row = conn.execute("SELECT * FROM coldstart_days WHERE profile_id = ? AND day = '2026-12-11'", (pid,)).fetchone()
    conn.close()
    picks, items, train = json.loads(row["picks_json"]), json.loads(row["items_json"]), json.loads(row["train_json"])
    # user 12-17: SPECTER2 only, and once there is a model the day is the LR's list INSTEAD of the nearest-seed one: its
    # N most probable papers, most probable first (no cutoff)
    assert set(picks) == {"lr:specter2"}
    lr = picks["lr:specter2"]
    assert set(items) == set(lr) and len(set(items)) == len(items) == 6
    assert min(rank11(k) for k in lr) >= 10, lr                       # none of the near kind the user dismissed
    probs, _ = coldstart.apply_model(coldstart.current_model(_db(env), pid),
                                     coldstart.scored(_db(env), pid, "2026-12-11", vectors=True)[2])
    keys = [p["key"] for p in coldstart.scored(_db(env), pid, "2026-12-11")[0]]
    p_of = dict(zip(keys, probs["specter2"]))
    assert sorted(keys, key=lambda k: -p_of[k])[:6] == lr
    # 3 seeds + 10 saved = 13 positives -> round(1.75 * 13) = 23 negatives: the 10 dismissed and random papers of the
    # interest's days; 12-10 listed every candidate, so there is no unlisted paper to draw (the dismissed fill in)
    assert train == {"specter2": {"seeds": 3, "saved": 10, "dismissed": 10, "random": 0, "missing": 0, "version": 1}}
    # 12-11 lists papers already labeled on 12-10 under no form; the feed shows the list blind, without scores
    assert not set(items) & set(items10)
    cards = _req(app, "GET", f"/api/radar/daily?profile={slug}").json()["cards"]
    assert {c["id"] for c in cards} >= set(items)
    assert all(c.get("similarity") is None for c in cards if c["id"] in items)

    # writing the unlocked day again changes nothing on an LR day: the day keeps its model
    assert _rewrite(env, pid)["items"] == 6
    conn = _db(env)
    picks2 = json.loads(conn.execute("SELECT picks_json FROM coldstart_days WHERE profile_id = ? AND day = '2026-12-11'",
                                     (pid,)).fetchone()[0])
    conn.close()
    assert picks2 == picks

    # results: hidden until the day is fully labeled, then the LR row, with what the LR learned from
    res = _req(app, "GET", f"/api/coldstart/{slug}/results").json()["days"][0]
    assert res["day"] == "2026-12-11" and res["lr"] and res["results"] is None and res["train"] is None
    for k in items:
        act = "save" if rank11(k) >= 10 else "dismiss"
        assert _req(app, "POST", f"/api/radar/cards/{act}", json={"card_id": k, "profile": slug, "on": True}).status_code == 200
    res = _req(app, "GET", f"/api/coldstart/{slug}/results").json()["days"][0]
    assert res["done"] and res["train"]["specter2"]["saved"] == 10 and "cutoff" not in res["train"]["specter2"]
    assert res["rule"] == {"top": 6}
    R = res["results"]
    assert set(R) == {"lr:specter2"} and R["lr:specter2"]["shown"] == len(lr) and R["lr:specter2"]["precision"] == 1.0




def test_start_back_lets_one_session_walk_days(env, monkeypatch):
    """test site option (RADAR_COLDSTART_START_BACK=n): a new interest starts n days before the latest, so Scan now
    can reach the following days, and the LR lists, within one guest session"""
    monkeypatch.setenv("RADAR_COLDSTART_START_BACK", "1")
    app = env["app"]
    assert _req(app, "GET", "/api/coldstart/status").json()["startDay"] == "2026-12-10"
    slug, pid = _draft_with_seeds(env, "Walk")
    assert _req(app, "POST", "/api/profiles", json={"slug": slug, "threshold": 0.5, "selected_topic_ids": []}).status_code == 200
    assert _items(env, pid, "2026-12-10")
    from rag_lib import coldstart
    assert coldstart.scan(_db(env), pid, None, first=False)["day"] == "2026-12-11"
    monkeypatch.setenv("RADAR_COLDSTART_START_BACK", "9")   # more than there are days: the oldest
    assert coldstart.first_day(coldstart.days()) == "2026-12-10"
    monkeypatch.setenv("RADAR_COLDSTART_START_BACK", "x")   # unreadable: the latest
    assert coldstart.first_day(coldstart.days()) == "2026-12-11"


def test_feed_shows_the_whole_day(env, monkeypatch):
    """a day is done only when all of its list is labeled, so the feed never cuts it to the normal limit: with that
    limit at 3, every listed paper of both interests is still on screen, per interest and in "All interests" (12-14
    listed 245 papers, over the feed's 200)"""
    from rag_lib.api.services import radar
    monkeypatch.setattr(radar, "_DAILY_LIMIT", 3)
    app = env["app"]
    (s1, p1), (s2, p2) = _save(env, "Big one"), _save(env, "Big two")
    i1, i2 = _items(env, p1), _items(env, p2)
    assert len(i1) > 3 and len(i2) > 3
    for slug, items in ((s1, i1), (s2, i2)):
        assert set(items) <= {x["id"] for x in _req(app, "GET", f"/api/radar/daily?profile={slug}").json()["cards"]}
    body = _req(app, "GET", "/api/radar/daily?profile=all").json()
    assert set(i1) | set(i2) <= {x["id"] for x in body["cards"]}
    monkeypatch.setenv("RADAR_COLDSTART_ENABLED", "false")                  # normal mode keeps its limit
    conn = _db(env)
    uid = conn.execute("SELECT user_id FROM profiles WHERE id = ?", (p1,)).fetchone()[0]
    assert len(radar.daily(conn, uid, profile_slug=s1).cards) == 3


def test_model_retrains_only_when_labels_change(env, monkeypatch):
    """user 12-16/17: the night's training (or Train now) retrains the model only if the labels (seeds, saved and
    dismissed papers; dismissals count since 12-17, review M2) changed, and a day is never re-scored with a newer
    model"""
    from rag_lib import coldstart
    app = env["app"]
    slug, pid = _draft_with_seeds(env, "Versions")
    monkeypatch.setenv("RADAR_COLDSTART_DAY_N", "200")
    conn = _db(env)
    conn.execute("UPDATE profiles SET is_draft = 0 WHERE id = ?", (pid,)); conn.commit()
    coldstart.write_day(conn, pid, "2026-12-10", None)
    items10 = _items(env, pid, "2026-12-10")
    conn.close()
    monkeypatch.setenv("RADAR_COLDSTART_DAY_N", "6")
    lab = lambda act, k: _req(app, "POST", f"/api/radar/cards/{act}", json={"card_id": k, "profile": slug, "on": True})
    for k in items10[:3]:
        assert lab("dismiss", k).status_code == 200
    assert coldstart.retrain_if_changed(_db(env), pid) is None               # dismissals only, no save yet: no model
    assert lab("save", items10[3]).status_code == 200
    v1 = coldstart.retrain_if_changed(_db(env), pid)
    assert v1["version"] == 1
    assert coldstart.retrain_if_changed(_db(env), pid)["version"] == 1      # nothing changed: the model stays
    assert lab("dismiss", items10[4]).status_code == 200                     # a dismissal: retrained (user 12-17)
    assert coldstart.pending(_db(env), pid)
    v2 = coldstart.retrain_if_changed(_db(env), pid)
    assert v2["version"] == 2 and json.loads(v2["train_json"])["specter2"]["dismissed"] == 4
    assert not coldstart.pending(_db(env), pid)
    # an un-dismiss changes the labels too
    assert _req(app, "POST", "/api/radar/cards/dismiss", json={"card_id": items10[4], "profile": slug, "on": False}).status_code == 200
    assert coldstart.pending(_db(env), pid)
    assert coldstart.retrain_if_changed(_db(env), pid)["version"] == 3
    assert coldstart.scan(_db(env), pid, None, first=False)["day"] == "2026-12-11"
    conn = _db(env)
    row = conn.execute("SELECT * FROM coldstart_days WHERE profile_id = ? AND day = '2026-12-11'", (pid,)).fetchone()
    conn.close()
    assert row["model_version"] == 3 and json.loads(row["train_json"])["specter2"]["version"] == 3
    lr11 = {m: v for m, v in json.loads(row["picks_json"]).items() if m.startswith("lr:")}
    assert lr11
    # a new save (on 12-10, so 12-11 stays unlocked) -> the next check retrains: version 4
    assert lab("save", items10[5]).status_code == 200
    assert coldstart.retrain_if_changed(_db(env), pid)["version"] == 4
    assert coldstart.retrain_if_changed(_db(env), pid)["version"] == 4      # unchanged since: no new version
    # writing 12-11 again keeps the model it was recommended with
    assert _rewrite(env, pid)["day"] == "2026-12-11"
    conn = _db(env)
    row = conn.execute("SELECT * FROM coldstart_days WHERE profile_id = ? AND day = '2026-12-11'", (pid,)).fetchone()
    conn.close()
    assert row["model_version"] == 3
    assert {m: v for m, v in json.loads(row["picks_json"]).items() if m.startswith("lr:")} == lr11
    # an unsave changes the labels too
    assert _req(app, "POST", "/api/radar/cards/save", json={"card_id": items10[5], "profile": slug, "on": False}).status_code == 200
    assert coldstart.retrain_if_changed(_db(env), pid)["version"] == 5


def test_negatives_keep_the_ratio():
    """user 12-17 (Tim's design): negatives = NEG_RATIO x positives, half dismissed and half random (from the pool
    _random_pool gives), the other filling in when one is short; fixed per model"""
    from rag_lib import coldstart
    st = {"day_of": {}, "saved": {"k0", "k1"}, "dismissed": {f"d{i}" for i in range(3)}, "seeds": set()}
    pool = {f"r{i}": "2026-12-10" for i in range(9)}
    dis, rnd = coldstart._negatives(st, 1, "sig", 7, pool)                  # round(1.75 * 7) = 12
    assert len(dis) == 3 and rnd == pool                                    # few dismissed: random fills in
    assert coldstart._negatives(st, 1, "sig", 7, pool) == (dis, rnd)
    pool = {f"r{i}": "2026-12-10" for i in range(100)}
    assert coldstart._negatives(st, 1, "other", 7, pool) != coldstart._negatives(st, 1, "sig", 7, pool)  # drawn anew
    st["dismissed"] = {f"d{i}" for i in range(40)}
    dis, rnd = coldstart._negatives(st, 1, "sig", 7, pool)
    assert len(dis) == 6 and len(rnd) == 6                                  # many dismissed: half and half
    dis, rnd = coldstart._negatives(st, 1, "sig", 7, {})
    assert len(dis) == 12 and rnd == {}                                     # nothing to draw: all dismissed


def test_random_pool_never_holds_what_the_interest_knows(env, monkeypatch):
    """review 12-17 M1/M2: a random negative is never a listed or labeled paper, nor a seed by key, DOI or another
    version; a day that cannot be read is skipped (logged), not a failed training"""
    from rag_lib import coldstart
    from rag_lib.db.repos import papers as papers_repo
    slug, pid = _save(env, "Pool")
    items = _items(env, pid, "2026-12-11")
    st = coldstart._label_state(_db(env), pid)
    pool = coldstart._random_pool(_db(env), pid, st)
    # exactly the day's papers the lists may hold (scored: no seed by key, DOI or version), minus those listed
    assert set(pool) == {p["key"] for p in coldstart.scored(_db(env), pid, "2026-12-11")[0]} - set(items)
    assert len(pool) > 20
    # an unlisted paper of 12-11 that a new seed matches by DOI only (the pipeline's record carries the DOI)
    cs = coldstart._pipeline()[0]
    ps, _ = cs._day("specter2", dt.date(2026, 12, 11))
    victim = next(p for p in ps if p["key"] in pool)
    doi = "10.9999/victim"
    had = "doi" in victim["ids"]
    old_doi = victim["ids"].get("doi")                                     # the cached record is shared: restore it
    victim["ids"]["doi"] = doi
    conn = _db(env)
    papers_repo.upsert(conn, {"openalex_id": "W-doi-seed", "title": "another title", "doi": doi, "source": "upload"})
    conn.execute("INSERT INTO profile_seeds (profile_id, openalex_id) VALUES (?, 'W-doi-seed')", (pid,))
    conn.commit()
    conn.close()
    try:
        pool2 = coldstart._random_pool(_db(env), pid, coldstart._label_state(_db(env), pid))
        assert victim["key"] not in pool2 and len(pool2) == len(pool) - 1
    finally:
        if had:
            victim["ids"]["doi"] = old_doi
        else:
            victim["ids"].pop("doi", None)
    # a day that cannot be read: skipped
    real = cs._day
    monkeypatch.setattr(cs, "_day", lambda m, d: (_ for _ in ()).throw(ValueError("bad frozen file")))
    assert coldstart._random_pool(_db(env), pid, st) == {}
    monkeypatch.setattr(cs, "_day", real)


def test_old_model_retrains_once_without_saying_labels_changed(env):
    """user 12-17: "labels changed" shows after labeling and goes after training; a model trained before the new
    negatives, with the same labels, shows nothing but is retrained tonight with them"""
    from rag_lib import coldstart
    app = env["app"]
    slug, pid = _save(env, "Legacy")
    items = _items(env, pid, "2026-12-11")
    assert _req(app, "POST", "/api/radar/cards/save", json={"card_id": items[0], "profile": slug, "on": True}).status_code == 200
    assert coldstart.pending(_db(env), pid)                                 # labeled: shown
    m1 = coldstart.retrain_if_changed(_db(env), pid)
    assert not coldstart.pending(_db(env), pid)                             # trained: gone
    conn = _db(env)
    conn.execute("UPDATE coldstart_models SET sig = ? WHERE profile_id = ? AND version = ?",
                 (coldstart._legacy_sig(coldstart._label_state(conn, pid)), pid, m1["version"]))
    conn.commit()
    conn.close()
    assert not coldstart.pending(_db(env), pid)                             # an old model, same labels: nothing shown
    # ... but a dismissal since shows (the old signature did not know which papers were dismissed)
    assert _req(app, "POST", "/api/radar/cards/dismiss", json={"card_id": items[2], "profile": slug, "on": True}).status_code == 200
    assert coldstart.pending(_db(env), pid)
    assert _req(app, "POST", "/api/radar/cards/dismiss", json={"card_id": items[2], "profile": slug, "on": False}).status_code == 200
    assert not coldstart.pending(_db(env), pid)
    assert coldstart.retrain_if_changed(_db(env), pid)["version"] == m1["version"] + 1   # but retrained once
    assert coldstart.retrain_if_changed(_db(env), pid)["version"] == m1["version"] + 1
    assert _req(app, "POST", "/api/radar/cards/save", json={"card_id": items[1], "profile": slug, "on": True}).status_code == 200
    assert coldstart.pending(_db(env), pid)

def test_training_uses_random_papers_of_the_interests_days(env):
    """the night's model, on real stored vectors: dismissed + random unlisted papers of the interest's day"""
    from rag_lib import coldstart
    app = env["app"]
    slug, pid = _save(env, "Random negatives")
    items = _items(env, pid, "2026-12-11")
    assert _req(app, "POST", "/api/radar/cards/save", json={"card_id": items[0], "profile": slug, "on": True}).status_code == 200
    assert _req(app, "POST", "/api/radar/cards/dismiss", json={"card_id": items[1], "profile": slug, "on": True}).status_code == 200
    m = coldstart.retrain_if_changed(_db(env), pid)
    t = json.loads(m["train_json"])["specter2"]
    # 3 seeds + 1 saved = 4 -> 7 negatives: 1 dismissed + 6 random of 12-11's 40 candidates (8 listed)
    assert t == {"seeds": 3, "saved": 1, "dismissed": 1, "random": 6, "missing": 0}, t
    st = coldstart._label_state(_db(env), pid)
    _, rnd = coldstart._negatives(st, pid, m["sig"], 4, coldstart._random_pool(_db(env), pid, st))
    assert len(rnd) == 6 and not set(rnd) & set(items)

def test_training_is_at_night_and_scan_uses_the_last_model(env, monkeypatch):
    """user 12-16: a day's labels train the model that night; Scan now never trains, it uses the last trained model,
    and is refused while the interest's model is training; the page is told what is pending and when it runs"""
    from rag_lib import coldstart
    app = env["app"]
    slug, pid = _save(env, "Nightly")
    items = _items(env, pid, "2026-12-11")
    m = _req(app, "GET", f"/api/coldstart/{slug}/results").json()["model"]
    assert m["version"] is None and not m["pending"] and not m["training"]
    monkeypatch.setattr(coldstart, "_SCHEDULED", False)        # no training job registered: no time promised
    assert coldstart.model_status(_db(env), pid)["nextTrainingAt"] is None   # (each request here restarts the app)
    monkeypatch.setattr(coldstart, "_SCHEDULED", True)
    assert _req(app, "GET", f"/api/coldstart/{slug}/results").json()["model"]["nextTrainingAt"].endswith("Z")
    assert _req(app, "POST", "/api/radar/cards/save", json={"card_id": items[0], "profile": slug, "on": True}).status_code == 200
    assert _req(app, "POST", "/api/radar/cards/dismiss", json={"card_id": items[1], "profile": slug, "on": True}).status_code == 200
    assert _req(app, "GET", f"/api/coldstart/{slug}/results").json()["model"]["pending"]    # tonight will train
    with coldstart._TRAINING_LOCK:
        coldstart._TRAINING[pid] = 1
    try:
        r = _req(app, "POST", f"/api/profiles/{slug}/gather-now")
        assert r.status_code == 409 and "being updated" in r.json()["detail"]
        assert _req(app, "GET", f"/api/coldstart/{slug}/results").json()["model"]["training"]
    finally:
        with coldstart._TRAINING_LOCK:
            coldstart._TRAINING.pop(pid, None)
    assert coldstart.scan(_db(env), pid, None, first=False)["day"] is None  # a Scan now (no newer day here)
    assert coldstart.current_model(_db(env), pid) is None                   # nothing trained by the label or the scan
    assert coldstart.train_tonight(env["db"]) == {"trained": 1, "unchanged": 0, "failed": 0, "waited": 0, "gave_up": 0}
    m = _req(app, "GET", f"/api/coldstart/{slug}/results").json()["model"]
    assert m["version"] == 1 and not m["pending"] and m["train"]["specter2"]["saved"] == 1
    assert coldstart.train_tonight(env["db"])["unchanged"] == 1              # no new save: no new model


def test_feed_shows_one_day_and_earlier_days_by_date(env):
    """user 12-16: the feed is the interest's newest day; an earlier day is shown when asked for by date"""
    from rag_lib import coldstart
    app = env["app"]
    slug, pid = _draft_with_seeds(env, "Days")
    conn = _db(env)
    conn.execute("UPDATE profiles SET is_draft = 0 WHERE id = ?", (pid,)); conn.commit()
    coldstart.write_day(conn, pid, "2026-12-10", None)
    conn.close()
    i10 = _items(env, pid, "2026-12-10")
    assert coldstart.scan(_db(env), pid, None, first=False)["day"] == "2026-12-11"
    i11 = _items(env, pid, "2026-12-11")
    ids = lambda q: {x["id"] for x in _req(app, "GET", f"/api/radar/daily?profile={slug}{q}").json()["cards"]}
    assert ids("") == set(i11)                                              # 12-10's unlabeled papers are not here
    assert ids("&day=2026-12-10") == set(i10)
    assert ids("&day=2026-12-09") == set()
    assert _req(app, "GET", f"/api/radar/daily?profile={slug}&day=bad").status_code == 422
    assert {x["id"] for x in _req(app, "GET", "/api/radar/daily?profile=all").json()["cards"]} == set(i11)
    # a paper of the earlier day labeled from there counts like any label
    assert _req(app, "POST", "/api/radar/cards/save", json={"card_id": i10[0], "profile": slug, "on": True}).status_code == 200
    assert coldstart.pending(_db(env), pid)


def test_night_training_is_scheduled(env, monkeypatch):
    from rag_lib.scheduler import runner
    added = {}

    from rag_lib import coldstart
    monkeypatch.setattr(coldstart, "_SCHEDULED", False)          # restored after: no leak into later tests

    class Fake:
        def add_job(self, func, **kw):
            added[kw["id"]] = (func, kw)

        def get_job(self, job_id):
            return added.get(job_id)

        def start(self):
            pass

    from rag_lib.api.settings import get_settings
    runner.start(Fake(), get_settings())
    func, kw = added["coldstart-train"]
    assert func.__name__ == "coldstart_train_job" and "hour='22'" in str(kw["trigger"])
    assert coldstart._SCHEDULED                                          # set once the scheduler started
    added.clear()
    monkeypatch.setenv("RADAR_COLDSTART_ENABLED", "false")
    runner.start(Fake(), get_settings())
    assert "coldstart-train" not in added


def test_next_training_time_never_breaks_the_page(env, monkeypatch):
    from rag_lib import coldstart
    monkeypatch.setattr(coldstart, "_SCHEDULED", True)
    monkeypatch.setenv("RADAR_COLDSTART_TRAIN_TZ", "Nowhere/Atlantis")      # unknown zone: a KeyError underneath
    assert coldstart.next_training_at() is None
    monkeypatch.setenv("RADAR_COLDSTART_TRAIN_TZ", "UTC")
    monkeypatch.setenv("RADAR_COLDSTART_TRAIN_CRON", "not a cron")
    assert coldstart.next_training_at() is None
    slug, _ = _save(env, "Clock")
    assert _req(env["app"], "GET", f"/api/coldstart/{slug}/results").status_code == 200


def test_whole_night_run_blocks_scan_now(env, monkeypatch):
    """user 12-16: once the night's training starts, Scan now is refused (and the page told) for every interest of the
    run, the queued ones too; a scan that slips in between the route's check and its job says why it was skipped"""
    from rag_lib import coldstart
    from rag_lib.scheduler import jobs
    app = env["app"]
    (s1, p1), (s2, p2) = _save(env, "First"), _save(env, "Second")
    seen = []
    real = coldstart.retrain_if_changed

    def spy(conn, pid):
        if pid == p1:                                   # p1 training now, p2 still queued: both refused
            seen.append({s: (_req(app, "POST", f"/api/profiles/{s}/gather-now").status_code,
                             _req(app, "GET", f"/api/coldstart/{s}/results").json()["model"]["training"]) for s in (s1, s2)})
        return real(conn, pid)

    monkeypatch.setattr(coldstart, "retrain_if_changed", spy)
    coldstart.train_tonight(env["db"])
    assert seen == [{s1: (409, True), s2: (409, True)}]
    assert not coldstart.training(p1) and not coldstart.training(p2)       # released after the run
    # the race: the route checked before the run began, and the job finds the lock taken. The reason is who holds
    # the lock at that moment: the training, or another scan (p1 queued for training while a scan holds it)
    conn = _db(env)
    uid = conn.execute("SELECT user_id FROM profiles WHERE id = ?", (p1,)).fetchone()[0]
    conn.close()

    def skipped_because(holder):
        assert jobs.take_scan_lock(p1, holder) is None
        with coldstart._TRAINING_LOCK:
            coldstart._TRAINING[p1] = 1
        try:
            run_id = jobs.gather_for_profile(uid, p1, tier="manual")
            conn = _db(env)
            err = conn.execute("SELECT error FROM gather_runs WHERE id = ?", (run_id,)).fetchone()[0]
            conn.close()
            return err
        finally:
            with coldstart._TRAINING_LOCK:
                coldstart._TRAINING.pop(p1, None)
            jobs.release_scan_lock(p1)

    assert skipped_because("training") == coldstart.TRAINING_BUSY
    assert skipped_because("scan") == jobs.SCAN_BUSY
    # nor is a guest's scan, or a range scan, let through or counted while training: refused before both
    with coldstart._TRAINING_LOCK:
        coldstart._TRAINING[p1] = 1
    try:
        assert _req(app, "POST", f"/api/profiles/{s1}/backfill", json={"year_from": 2020, "year_to": 2021}).status_code == 409
    finally:
        with coldstart._TRAINING_LOCK:
            coldstart._TRAINING.pop(p1, None)


def test_training_waits_for_a_running_scan(env, monkeypatch):
    """user 12-16: a scan running when the night's training starts is not cut short or skipped: the interest is
    trained once the scan ends, after the others; Scan now stays refused for it meanwhile"""
    import threading
    import time as _t
    from rag_lib import coldstart
    from rag_lib.scheduler import jobs
    app = env["app"]
    slug, pid = _save(env, "Busy")
    items = _items(env, pid, "2026-12-11")
    assert _req(app, "POST", "/api/radar/cards/save", json={"card_id": items[0], "profile": slug, "on": True}).status_code == 200
    assert _req(app, "POST", "/api/radar/cards/dismiss", json={"card_id": items[1], "profile": slug, "on": True}).status_code == 200
    assert jobs.take_scan_lock(pid, "scan") is None                      # a scan is running
    out = {}
    t = threading.Thread(target=lambda: out.update(coldstart.train_tonight(env["db"], poll=0.05)))
    t.start()
    try:
        _t.sleep(0.5)
        assert t.is_alive() and coldstart.training(pid) and coldstart.current_model(_db(env), pid) is None
        assert _req(app, "POST", f"/api/profiles/{slug}/gather-now").status_code == 409
    finally:
        jobs.release_scan_lock(pid)                                    # the scan ends
    t.join(10)
    assert not t.is_alive() and out["waited"] == 1 and out["trained"] == 1
    assert coldstart.current_model(_db(env), pid)["version"] == 1 and not coldstart.training(pid)
    assert jobs.take_scan_lock(pid, "scan") is None                      # released after
    jobs.release_scan_lock(pid)


def test_one_stuck_scan_holds_up_only_its_own_interest(env, monkeypatch):
    """review 17 M1: two interests wait for their scans; the second scan ends first and that interest is trained
    (and its Scan now freed) while the first is still waiting"""
    import threading
    import time as _t
    from rag_lib import coldstart
    from rag_lib.scheduler import jobs
    app = env["app"]
    a, pa = _save(env, "Stuck")
    b, pb = _save(env, "Quick")
    for slug, pid in ((a, pa), (b, pb)):
        items = _items(env, pid, "2026-12-11")
        assert _req(app, "POST", "/api/radar/cards/save", json={"card_id": items[0], "profile": slug, "on": True}).status_code == 200
        assert jobs.take_scan_lock(pid, "scan") is None                  # both scans are running
    out = {}
    t = threading.Thread(target=lambda: out.update(coldstart.train_tonight(env["db"], poll=0.05)))
    t.start()
    try:
        _t.sleep(0.5)
        jobs.release_scan_lock(pb)                                     # the second scan ends first
        for _ in range(100):
            if coldstart.current_model(_db(env), pb) is not None and not coldstart.training(pb):
                break
            _t.sleep(0.05)
        assert t.is_alive()                                            # still waiting for the first
        assert coldstart.current_model(_db(env), pb)["version"] == 1 and not coldstart.training(pb)
        assert coldstart.training(pa) and coldstart.current_model(_db(env), pa) is None
        r = _req(app, "POST", f"/api/profiles/{b}/gather-now")
        assert r.status_code in (200, 202), r.text
    finally:
        jobs.release_scan_lock(pa)
    t.join(10)
    assert not t.is_alive() and out["waited"] == 2 and out["trained"] == 2
    assert coldstart.current_model(_db(env), pa)["version"] == 1 and not coldstart.training(pa)


def test_training_gives_up_on_a_scan_that_never_ends(env):
    """review 18 L2: the run ends after the wait limit; the busy interest is not trained (it waits for the next night)
    and its Scan now is free again"""
    from rag_lib import coldstart
    from rag_lib.scheduler import jobs
    app = env["app"]
    slug, pid = _save(env, "Hung")
    items = _items(env, pid, "2026-12-11")
    assert _req(app, "POST", "/api/radar/cards/save", json={"card_id": items[0], "profile": slug, "on": True}).status_code == 200
    assert jobs.take_scan_lock(pid, "scan") is None
    try:
        out = coldstart.train_tonight(env["db"], poll=0.05, max_wait=0.3)
        assert out == {"trained": 0, "unchanged": 0, "failed": 0, "waited": 0, "gave_up": 1}
        assert not coldstart.training(pid) and coldstart.current_model(_db(env), pid) is None
        assert coldstart.pending(_db(env), pid)
        assert jobs.take_scan_lock(pid, "training") == "scan"           # the scan's lock was never taken from it
    finally:
        jobs.release_scan_lock(pid)


def test_small_guards_from_the_module_checks(env):
    """12-17 module checks (LOW): a delete refused by the night's training says so; a well-formed but impossible
    day is 422"""
    from rag_lib.scheduler import jobs
    app = env["app"]
    slug, pid = _save(env, "Guards")
    assert jobs.take_scan_lock(pid, "training") is None
    try:
        r = _req(app, "DELETE", f"/api/profiles/{slug}")
        assert r.status_code == 409 and "being updated" in r.json()["detail"], r.text
    finally:
        jobs.release_scan_lock(pid)
    assert jobs.take_scan_lock(pid, "scan") is None
    try:
        r = _req(app, "DELETE", f"/api/profiles/{slug}")
        assert r.status_code == 409 and "still running" in r.json()["detail"], r.text
    finally:
        jobs.release_scan_lock(pid)
    assert _req(app, "GET", f"/api/radar/daily?profile={slug}&day=2026-02-30").status_code == 422
    assert _req(app, "GET", f"/api/radar/daily?profile={slug}&day=2026-12-11").status_code == 200


def test_default_is_specter2_only_and_old_days_keep_their_lists(env, monkeypatch):
    """user 12-17: the test site uses SPECTER2 only (RADAR_COLDSTART_MODELS); the nearest-seed list is SPECTER2's; a
    day written with the three encoders keeps its lists and its results show all of them; a day written with
    thresholds (before 12-17 evening) keeps them as its rule"""
    from rag_lib import coldstart
    app = env["app"]
    assert coldstart.models() == ("specter2",)
    assert _req(app, "GET", "/api/coldstart/status").json()["models"] == ["specter2"]
    slug, pid = _draft_with_seeds(env, "One")
    assert _req(app, "POST", "/api/profiles", json={"slug": slug, "threshold": 0.5, "selected_topic_ids": []}).status_code == 200
    items = _items(env, pid, "2026-12-11")
    conn = _db(env)
    picks = json.loads(conn.execute("SELECT picks_json FROM coldstart_days WHERE profile_id = ?", (pid,)).fetchone()[0])
    conn.close()
    assert set(picks) == {"specter2"} and set(items) == set(picks["specter2"])
    # an older interest, written with three encoders: its day keeps them all, and its results show all of them
    monkeypatch.setenv("RADAR_COLDSTART_MODELS", "specter2,medcpt,gte_large")
    slug3, pid3 = _save(env, "Three")
    items3 = _items(env, pid3, "2026-12-11")
    monkeypatch.setenv("RADAR_COLDSTART_MODELS", "specter2")
    for k in items3:
        assert _req(app, "POST", "/api/radar/cards/dismiss", json={"card_id": k, "profile": slug3, "on": True}).status_code == 200
    res = _req(app, "GET", f"/api/coldstart/{slug3}/results").json()
    assert res["models"] == ["specter2"] and set(res["days"][0]["results"]) == {"specter2", "medcpt", "gte_large"}
    old = {"specter2": 0.891, "medcpt": 0.88, "gte_large": 0.85}
    conn = _db(env)
    conn.execute("UPDATE coldstart_days SET thresholds_json = ? WHERE profile_id = ?", (json.dumps(old), pid3))
    conn.commit()
    conn.close()
    assert _req(app, "GET", f"/api/coldstart/{slug3}/results").json()["days"][0]["rule"] == old


def test_results_count_exactly_what_the_feed_shows(env):
    """module checks 12-17 (one class): the results count by the feed's own rules. A listed paper made a seed by DOI
    (not by key) leaves both; the interest's year range filters neither in cold-start mode (user 12-17: a PubMed day
    is new papers, no year split); so a day the feed shows in full can be finished. The LR data follows the same rule."""
    from rag_lib import coldstart
    from rag_lib.db.repos import papers as papers_repo
    app = env["app"]
    slug, pid = _save(env, "Visible")
    items = _items(env, pid, "2026-12-11")
    k_doi, k_year = items[0], items[1]
    conn = _db(env)
    conn.execute("UPDATE papers SET doi = '10.9999/same' WHERE openalex_id = ?", (k_doi,))
    papers_repo.upsert(conn, {"openalex_id": "W-seed-doi", "title": "a seed by DOI", "doi": "10.9999/same", "source": "upload"})
    conn.execute("INSERT INTO profile_seeds (profile_id, openalex_id) VALUES (?, 'W-seed-doi')", (pid,))
    conn.execute("UPDATE papers SET year = 1990 WHERE openalex_id = ?", (k_year,))
    conn.execute("UPDATE profiles SET year_from = 2000 WHERE id = ?", (pid,))
    conn.commit()
    conn.close()
    cards = {x["id"] for x in _req(app, "GET", f"/api/radar/daily?profile={slug}").json()["cards"]}
    day = _req(app, "GET", f"/api/coldstart/{slug}/results").json()["days"][0]
    assert k_doi not in cards and k_year in cards
    assert day["items"] == len(cards) == len(items) - 1
    for k in cards:
        assert _req(app, "POST", "/api/radar/cards/dismiss", json={"card_id": k, "profile": slug, "on": True}).status_code == 200
    day = _req(app, "GET", f"/api/coldstart/{slug}/results").json()["days"][0]
    assert day["done"] and day["results"] is not None
    st = coldstart._label_state(_db(env), pid)
    assert k_doi not in st["day_of"] and k_year in st["dismissed"]


def _lr_model_that_likes_nothing(env, pid):
    """a trained model (version 1) whose probabilities are all far below 0.5 on any paper (b = -9, w = 0 except a
    small pull towards the seeds' axis, so the order is the seed order)"""
    conn = _db(env)
    dim = next(iter(coldstart_vectors(env, pid).values())).shape[1]
    conn.execute(
        "INSERT INTO coldstart_models (profile_id, version, weights_json, train_json, sig)"
        " VALUES (?, 1, ?, ?, 'x')",
        (pid, json.dumps({"specter2": {"w": [0.1] + [0.0] * (dim - 1), "b": -9.0}}),
         json.dumps({"specter2": {"seeds": 3, "saved": 1, "dismissed": 7, "unsaved": 0, "missing": 0}})))
    conn.commit()
    conn.close()


def coldstart_vectors(env, pid):
    from rag_lib import coldstart
    return coldstart.scored(_db(env), pid, "2026-12-11", vectors=True)[2]


def test_an_lr_that_finds_every_paper_unlikely_still_recommends_its_top_n(env, monkeypatch):
    """user 12-17 evening (top N): a model whose every probability is far below 0.5 still recommends the day's N most
    probable; the scan job writes the day, Scan now has no other option to pass, and nothing is asked"""
    from rag_lib import coldstart
    from rag_lib.api.routers import profiles as profiles_router
    from rag_lib.scheduler import jobs
    app = env["app"]
    slug, pid = _draft_with_seeds(env, "Nothing")
    conn = _db(env)
    conn.execute("UPDATE profiles SET is_draft = 0 WHERE id = ?", (pid,)); conn.commit()
    coldstart.write_day(conn, pid, "2026-12-10", None)
    uid = conn.execute("SELECT user_id FROM profiles WHERE id = ?", (pid,)).fetchone()[0]
    conn.close()
    _lr_model_that_likes_nothing(env, pid)
    seen = []
    monkeypatch.setattr(profiles_router, "_schedule_run", lambda *a, **kw: seen.append(kw["kwargs"]))
    assert _req(app, "POST", f"/api/profiles/{slug}/gather-now?nearest=1").status_code in (200, 202)
    assert "coldstart_nearest" not in seen[0]
    conn = _db(env)
    conn.execute("UPDATE gather_runs SET finished_at = started_at WHERE profile_id = ? AND finished_at IS NULL", (pid,))
    conn.commit()
    conn.close()
    run_id = jobs.gather_for_profile(uid, pid, tier="manual")
    conn = _db(env)
    assert conn.execute("SELECT error FROM gather_runs WHERE id = ?", (run_id,)).fetchone()[0] is None
    row = conn.execute("SELECT * FROM coldstart_days WHERE profile_id = ? AND day = '2026-12-11'", (pid,)).fetchone()
    conn.close()
    picks = json.loads(row["picks_json"])
    # w points at the seeds' axis: the most probable are the nearest (cand 0..5), all far below 0.5
    assert picks == {"lr:specter2": [f"pubmed:{43301000 + i}" for i in range(6)]} and row["model_version"] == 1
    probs, _ = coldstart.apply_model(coldstart.current_model(_db(env), pid), coldstart_vectors(env, pid))
    assert float(probs["specter2"].max()) < 0.01
    d = _req(app, "GET", f"/api/coldstart/{slug}/results").json()["days"][0]
    assert d["day"] == "2026-12-11" and d["lr"] and d["fallback"] is None and d["items"] == 6


def test_a_model_with_no_encoder_in_use_is_not_usable(env):
    """review 12-17 LOW: a model whose SPECTER2 was skipped (one kind of example) recommends nothing; the page must not
    say Scan now uses it"""
    from rag_lib import coldstart
    slug, pid = _save(env, "Skipped")
    conn = _db(env)
    conn.execute("INSERT INTO coldstart_models (profile_id, version, weights_json, train_json, sig)"
                 " VALUES (?, 1, '{}', '{}', 'x')", (pid,))
    conn.commit()
    st = coldstart.model_status(conn, pid)
    conn.close()
    assert st["version"] == 1 and st["usable"] is False


def test_a_day_that_cannot_be_read_is_skipped_and_retried_the_next_night(env, monkeypatch):
    """user 12-17: training uses all the labels; a day whose papers cannot be read gives no random negatives that night
    (logged, model kept, marked), the next night trains again, and the page says nothing changed"""
    from rag_lib import coldstart
    app = env["app"]
    slug, pid = _save(env, "Broken day")
    items = _items(env, pid, "2026-12-11")
    assert _req(app, "POST", "/api/radar/cards/save", json={"card_id": items[0], "profile": slug, "on": True}).status_code == 200
    assert _req(app, "POST", "/api/radar/cards/dismiss", json={"card_id": items[1], "profile": slug, "on": True}).status_code == 200
    cs = coldstart._pipeline()[0]
    real = cs._day
    monkeypatch.setattr(cs, "_day", lambda m, d: (_ for _ in ()).throw(OSError("unreadable")))
    m1 = coldstart.retrain_if_changed(_db(env), pid)
    t = json.loads(m1["train_json"])["specter2"]
    assert m1["sig"].endswith(coldstart.PARTIAL) and t["days_skipped"] == ["2026-12-11"]
    assert t["saved"] == 1 and t["dismissed"] == 1 and t["random"] == 0  # every label, no random paper
    assert not coldstart.pending(_db(env), pid)                             # nothing changed for the user
    monkeypatch.setattr(cs, "_day", real)
    m2 = coldstart.retrain_if_changed(_db(env), pid)                       # the next night: complete
    t2 = json.loads(m2["train_json"])["specter2"]
    assert m2["version"] == m1["version"] + 1 and not m2["sig"].endswith(coldstart.PARTIAL)
    assert "days_skipped" not in t2 and t2["random"] > 0
    assert coldstart.retrain_if_changed(_db(env), pid)["version"] == m2["version"]   # and then stays


def test_train_now_updates_the_model_at_once(env, monkeypatch):
    """user 12-17: Train now trains the interest's model from its labels right away (the night's way: a new version
    only if the labels changed); the next Scan now uses it and its day differs from the nearest-seed list; refused
    while a scan or a training of the interest runs; a failure leaves the model and the lock as they were"""
    from rag_lib import coldstart
    from rag_lib.scheduler import jobs
    monkeypatch.setenv("RADAR_COLDSTART_START_BACK", "1")              # save lists 12-10, so 12-11 is still to come
    app = env["app"]
    monkeypatch.setenv("RADAR_COLDSTART_DAY_N", "200")                  # 12-10 lists every candidate
    slug, pid = _save(env, "Train now")
    monkeypatch.setenv("RADAR_COLDSTART_DAY_N", "6")
    items = _items(env, pid, "2026-12-10")
    rank = lambda k: int(k[len("pubmed:"):]) - 43300000
    # likes papers FAR from the seeds, not the near ones: only a model can recommend those
    for k in [k for k in items if rank(k) >= 30 or rank(k) < 10]:
        act = "save" if rank(k) >= 30 else "dismiss"
        assert _req(app, "POST", f"/api/radar/cards/{act}", json={"card_id": k, "profile": slug, "on": True}).status_code == 200
    m = _req(app, "GET", f"/api/coldstart/{slug}/results").json()["model"]
    assert m["pending"] and m["version"] is None
    # from here the user counts as a guest: a use is counted only when a model was trained (user 12-17, review M1)
    from rag_lib.api import guest
    monkeypatch.setattr(guest, "is_guest", lambda u: True)
    uid = _db(env).execute("SELECT user_id FROM profiles WHERE id = ?", (pid,)).fetchone()[0]
    used = lambda: _db(env).execute("SELECT count(*) FROM guest_usage WHERE user_id = ? AND action = 'coldstart'", (uid,)).fetchone()[0]
    # refused while a scan of the interest runs, while it is being trained, or while it is being deleted
    for who, word in (("scan", "scan of this interest is running"), ("training", "already being trained"),
                      ("delete", "being changed")):
        assert jobs.take_scan_lock(pid, who) is None
        try:
            r = _req(app, "POST", f"/api/coldstart/{slug}/train")
            assert r.status_code == 409 and word in r.json()["detail"], r.text
        finally:
            jobs.release_scan_lock(pid)
    # a failure: 400, no model, the lock and the training mark released
    real = coldstart.retrain_if_changed
    monkeypatch.setattr(coldstart, "retrain_if_changed", lambda c, p: (_ for _ in ()).throw(RuntimeError("boom")))
    r = _req(app, "POST", f"/api/coldstart/{slug}/train")
    assert r.status_code == 400 and "Training failed" in r.json()["detail"], r.text
    assert coldstart.current_model(_db(env), pid) is None and not coldstart.training(pid)
    assert used() == 0                                                  # refusals and the failure cost nothing
    monkeypatch.setattr(coldstart, "retrain_if_changed", real)
    # Train now
    r = _req(app, "POST", f"/api/coldstart/{slug}/train")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["trained"] and body["model"]["version"] == 1 and not body["model"]["pending"] and not body["model"]["training"]
    assert jobs.take_scan_lock(pid, "scan") is None                     # released
    jobs.release_scan_lock(pid)
    assert used() == 1
    assert _req(app, "POST", f"/api/coldstart/{slug}/train").json()["trained"] is False   # nothing changed: no new version
    assert used() == 1                                                  # ... and no use counted
    conn = _db(env)                                                     # the limit used up: 429, before any training
    for _ in range(200):
        conn.execute("INSERT INTO guest_usage (user_id, action) VALUES (?, 'coldstart')", (uid,))
    conn.commit(); conn.close()
    assert _req(app, "POST", f"/api/coldstart/{slug}/train").status_code == 429
    monkeypatch.setattr(guest, "is_guest", lambda u: False)
    # the next Scan now uses it, and its day is not the nearest-seed list of that day
    out = coldstart.scan(_db(env), pid, None, first=False)
    assert out["day"] == "2026-12-11"
    conn = _db(env)
    row = conn.execute("SELECT * FROM coldstart_days WHERE profile_id = ? AND day = '2026-12-11'", (pid,)).fetchone()
    conn.close()
    picks = json.loads(row["picks_json"])
    assert row["model_version"] == 1 and set(picks) == {"lr:specter2"} and len(picks["lr:specter2"]) == 6
    papers, S = coldstart.scored(_db(env), pid, "2026-12-11")
    nearest, _ = coldstart.compute(papers, S, pid, "2026-12-11")
    assert picks["lr:specter2"] != nearest["specter2"]
    assert min(int(k[len("pubmed:"):]) - 43301000 for k in picks["lr:specter2"]) >= 10, picks   # none of the near kind
    # a draft has no model to train
    dslug, _ = _draft_with_seeds(env, "Draft")
    assert _req(app, "POST", f"/api/coldstart/{dslug}/train").status_code == 404
