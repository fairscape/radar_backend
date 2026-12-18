"""Cold-start page on the test site: /coldstart/ (Caddy -> 127.0.0.1:8061). Loopback only.

Who the user is comes from the test site's own login: the browser's cookie is passed to the BioXplorer backend's
/api/users/me and only the numeric user id is kept. Writes must come from the page itself (same Origin as Host)."""
import datetime as dt, os, threading, time, urllib.request, urllib.error, json
from fastapi import FastAPI, Request, HTTPException, Body
from fastapi.responses import HTMLResponse
from .. import coldstart, seeds as seedmod, embed
from ..store import interests

BACKEND = os.environ.get("COLDSTART_BACKEND", "http://127.0.0.1:8050")
P = "/coldstart"
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
_WHO, _WLOCK = {}, threading.Lock()

def user_id(req: Request):
    cookie = req.headers.get("cookie", "")
    if not cookie: raise HTTPException(401, "请先在测试站登录")
    with _WLOCK:
        hit = _WHO.get(cookie)
        if hit and hit[1] > time.time(): return hit[0]
    r = urllib.request.Request(f"{BACKEND}/api/users/me", headers={"Cookie": cookie})
    try:
        with urllib.request.urlopen(r, timeout=10) as f: uid = int(json.load(f)["id"])
    except urllib.error.HTTPError as e:
        if e.code in (401, 403): raise HTTPException(401, "请先在测试站登录") from None
        raise HTTPException(502, "测试站后端没有响应") from None
    except (OSError, ValueError, KeyError, TypeError): raise HTTPException(502, "测试站后端没有响应") from None
    if uid <= 0: raise HTTPException(401, "请先在测试站登录")
    with _WLOCK:
        if len(_WHO) > 1000: _WHO.clear()
        _WHO[cookie] = (uid, time.time() + 60)
    return uid

def same_origin(req: Request):
    o = req.headers.get("origin")
    if not o or o.split("://", 1)[-1] != req.headers.get("host"): raise HTTPException(403, "只接受本页面发来的修改")

def _day(s):
    try: d = dt.date.fromisoformat(s)
    except (TypeError, ValueError): raise HTTPException(400, "日期格式不对") from None
    if d not in coldstart.days(): raise HTTPException(400, "这一天还没有完整的数据")
    return d

def _guard(f, *a):
    try: return f(*a)
    except interests.InterestError as e: raise HTTPException(400, str(e)) from None
    except embed.NotReady: raise HTTPException(503, "这一天的向量还没算好，请稍后再试") from None

def _th(body):
    th = {}
    for m in embed.MODELS:
        try: t = float((body.get("thresholds") or {}).get(m, coldstart.DEFAULT_THRESHOLD))
        except (TypeError, ValueError, AttributeError): raise HTTPException(400, "threshold 必须是数字") from None
        if not -1 <= t <= 1: raise HTTPException(400, "threshold 在 -1 到 1 之间")
        th[m] = t
    return th

@app.get(P, response_class=HTMLResponse, include_in_schema=False)
@app.get(P + "/", response_class=HTMLResponse)
def page():
    return open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "page.html"), encoding="utf-8").read()

@app.get(P + "/api/me")
def me(req: Request): return {"user": user_id(req), "days": [d.isoformat() for d in coldstart.days()],
                              "models": list(embed.MODELS), "default_threshold": coldstart.DEFAULT_THRESHOLD, "cap": coldstart.CAP}

@app.get(P + "/api/interests")
def list_interests(req: Request): return _guard(interests.list_all, user_id(req))

@app.post(P + "/api/preview")
def preview(req: Request, body: dict = Body(...)):
    user_id(req); same_origin(req)
    return seedmod.preview(str(body.get("text", "")))

@app.post(P + "/api/interests")
def create(req: Request, body: dict = Body(...)):
    uid = user_id(req); same_origin(req)
    r = seedmod.preview(str(body.get("text", "")))
    if r["problems"]: raise HTTPException(400, "还有认不出或查不到的行，请先修改：" + "；".join(f"{l} {m}" for l, m in r["problems"][:5]))
    return {"slug": _guard(interests.create, uid, str(body.get("name", "")), r["papers"])}

@app.get(P + "/api/interests/{slug}")
def interest(req: Request, slug: str):
    uid = user_id(req); meta = _guard(interests.get, uid, slug)
    return dict(meta, slug=slug, seeds=[{"key": p["key"], "title": p["title"], "journal": p["journal"],
                                          "pmid": p["ids"].get("pmid"), "doi": p["ids"].get("doi")} for p in interests.seeds(uid, slug)])

@app.post(P + "/api/session")
def session(req: Request, body: dict = Body(...)):
    uid = user_id(req); slug = str(body.get("slug", "")); _guard(interests.get, uid, slug)
    return _guard(coldstart.session, uid, slug, _day(body.get("day")), _th(body))

@app.post(P + "/api/label")
def label(req: Request, body: dict = Body(...)):
    uid = user_id(req); same_origin(req)
    v = body.get("label")
    if v not in (0, 1): raise HTTPException(400, "label 只能是 0 或 1")
    slug = str(body.get("slug", "")); _guard(interests.get, uid, slug)
    _guard(coldstart.label, uid, slug, _day(body.get("day")), str(body.get("key", "")), v, _th(body))
    return {"ok": True}
