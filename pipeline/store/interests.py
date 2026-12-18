"""Module 3 storage: per user, per interest. Seeds and labels are two separate parts, each unique by paper key.

  DATA/users/<uid>/interests/<slug>/interest.json   name, created
  DATA/users/<uid>/interests/<slug>/seeds.json      the seed papers (paper.py format), unique by key
  DATA/users/<uid>/interests/<slug>/labels.json     {key: {"label": 1|0, "day": ..., "at": ..., "paper": {...}}}

uid is the test site's numeric user id; nothing else about the user (no e-mail) is stored here.
Daily papers are the third part (store/papers.py). Nothing is deduplicated across parts here; dedupe.py does that
when recommending."""
import datetime as dt, hashlib, json, os, re, threading
from .. import config
from ..paper import validate

LOCK = threading.RLock()            # one writer at a time inside the web process
SLUG_RE = re.compile(r"^[a-z0-9-]{1,60}$")

class InterestError(ValueError): pass

def _uid(uid):
    if not isinstance(uid, int) or uid <= 0: raise InterestError("bad user id")
    return str(uid)

def _dir(uid, slug=None):
    base = os.path.join(config.DATA, "users", _uid(uid), "interests")
    if slug is None: return base
    if not SLUG_RE.match(slug or ""): raise InterestError("bad interest id")
    return os.path.join(base, slug)

def _atomic_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True); tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)

def _read(path, default):
    try:
        with open(path, encoding="utf-8") as f: return json.load(f)
    except FileNotFoundError: return default

def slugify(name):
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    if len(s) > 40: s = s[:40].strip("-") + "-" + hashlib.sha1(s.encode()).hexdigest()[:8]   # long names stay distinct
    return s

def create(uid, name, seeds):
    name = (name or "").strip()
    if not name: raise InterestError("请填写 interest 名称")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ,.;:()/&+'-]*", name) or not re.search(r"[A-Za-z]", name):
        raise InterestError("interest 名称请用英文（字母、数字、空格和常见标点）")   # user 12-14: English names only
    if len(name) > 200: raise InterestError("名称太长")
    if not seeds: raise InterestError("至少需要一篇种子论文")
    with LOCK:
        slug = slugify(name)
        if os.path.exists(_dir(uid, slug)): raise InterestError(f"已有同名（或只差大小写、标点）的 interest：{name}")
        uniq = {}
        for p in seeds: validate(p); uniq.setdefault(p["key"], p)
        _atomic_json(os.path.join(_dir(uid, slug), "seeds.json"), list(uniq.values()))
        _atomic_json(os.path.join(_dir(uid, slug), "interest.json"),
                     {"name": name, "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")})
        return slug

def list_all(uid):
    base = _dir(uid); out = []
    if not os.path.isdir(base): return out
    for slug in sorted(os.listdir(base)):
        meta = _read(os.path.join(base, slug, "interest.json"), None)
        if meta and SLUG_RE.match(slug):
            out.append({"slug": slug, "name": meta["name"], "created": meta["created"],
                        "seeds": len(seeds(uid, slug)), "labels": len(labels(uid, slug))})
    return out

def get(uid, slug):
    meta = _read(os.path.join(_dir(uid, slug), "interest.json"), None)
    if meta is None: raise InterestError("没有这个 interest")
    return meta

def seeds(uid, slug): return _read(os.path.join(_dir(uid, slug), "seeds.json"), [])

def labels(uid, slug): return _read(os.path.join(_dir(uid, slug), "labels.json"), {})

def locks(uid, slug):
    """{day: {"thresholds", "picks": {model: [keys]}, "items": [keys], "locked_at"}} (review 4 M2, user 12-14)"""
    return _read(os.path.join(_dir(uid, slug), "locks.json"), {})

def lock_day(uid, slug, day, entry):
    """record a day's thresholds and list the first time one of its papers is labeled; returns the lock in force"""
    with LOCK:
        path = os.path.join(_dir(uid, slug), "locks.json"); cur = _read(path, {})
        if day not in cur:
            cur[day] = dict(entry, locked_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
            _atomic_json(path, cur)
        return cur[day]

def set_label(uid, slug, paper, label, day):
    if label not in (0, 1): raise InterestError("label 只能是 0 或 1")
    validate(paper)
    with LOCK:
        get(uid, slug)
        path = os.path.join(_dir(uid, slug), "labels.json"); cur = _read(path, {})
        cur[paper["key"]] = {"label": label, "day": day, "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                             "paper": paper}
        _atomic_json(path, cur)
