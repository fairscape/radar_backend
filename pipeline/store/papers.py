"""Daily paper store: one file per day and source.

  DATA/papers/daily/<YYYY-MM-DD>/<source>.jsonl.gz    the papers (paper.py format), unique by key
  DATA/papers/daily/<YYYY-MM-DD>/<source>.meta.json   counts, completeness, keys hash; written last (the commit mark)

The store knows nothing about where papers come from; it only checks that what it writes and reads is well formed."""
import contextlib, datetime as dt, fcntl, gzip, hashlib, json, os
from .. import config
from ..paper import validate, prepare_day

def root(): return os.path.join(config.DATA, "papers", "daily")

def _paths(source, d):
    base = os.path.join(root(), d.isoformat(), source)
    return base + ".jsonl.gz", base + ".meta.json"

def keys_sha(keys): return hashlib.sha1("\n".join(keys).encode()).hexdigest()

class StoreError(RuntimeError): pass

def _atomic(path, write):
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as raw:
        write(raw); raw.flush(); os.fsync(raw.fileno())
    os.replace(tmp, path)
    dfd = os.open(os.path.dirname(path), os.O_RDONLY)
    try: os.fsync(dfd)
    finally: os.close(dfd)

def write_day(source, d, papers, meta):
    """papers must be valid, of this source, dated this day, and unique by key (a duplicate is an error, not merged)"""
    keys = [p["key"] for p in papers]
    if len(set(keys)) != len(keys): raise StoreError(f"{source} {d}: duplicate keys")
    for p in papers:
        validate(p)
        if p["source"] != source or p["date"] != d.isoformat(): raise StoreError(f"{p['key']}: source/date {p['source']} {p['date']}")
    f, m = _paths(source, d); os.makedirs(os.path.dirname(f), exist_ok=True)
    def wr(raw):
        with gzip.open(raw, "wt", encoding="utf-8") as g:
            for p in papers: g.write(json.dumps(p, ensure_ascii=False) + "\n")
    _atomic(f, wr)
    meta = dict(meta, stored=len(papers), keys_sha1=keys_sha(keys), bytes=os.path.getsize(f))
    _atomic(m, lambda raw: raw.write(json.dumps(meta, indent=1, ensure_ascii=False).encode()))
    return meta

def read_meta(source, d):
    """None when the day is not stored; StoreError when the meta file is damaged (review 3 L2)"""
    try:
        with open(_paths(source, d)[1], encoding="utf-8") as f: m = json.load(f)
    except FileNotFoundError: return None
    except (OSError, ValueError) as e: raise StoreError(f"{source} {d}: meta unreadable ({type(e).__name__})") from None
    if not isinstance(m, dict): raise StoreError(f"{source} {d}: meta is not an object")
    return m

def is_complete(source, d):
    try: m = read_meta(source, d)
    except StoreError: return False
    f = _paths(source, d)[0]
    # complete only if the data file is still the one the meta describes (a cheap check; read_day checks fully)
    return bool(m and m.get("complete")) and os.path.exists(f) and os.path.getsize(f) == m.get("bytes")

def read_day(source, d):
    """papers of one day; checked against the meta (count and keys hash) and validated"""
    f, _ = _paths(source, d); m = read_meta(source, d)
    if m is None: raise StoreError(f"{source} {d}: not in the store")
    try:
        with gzip.open(f, "rt", encoding="utf-8") as g: papers = [validate(json.loads(l)) for l in g]
    except (OSError, EOFError, ValueError) as e:               # damaged/missing file, bad JSON, invalid record
        raise StoreError(f"{source} {d}: cannot read ({type(e).__name__}: {e})") from None
    if len(papers) != m.get("stored") or keys_sha([p["key"] for p in papers]) != m.get("keys_sha1"):   # also an older meta (review 3 M1)
        raise StoreError(f"{source} {d}: file does not match its meta")
    return papers

def day_papers(source, d):
    """the day's papers as every use reads them (cold start, vectors): read_day plus the read-time fixes
    (paper.prepare_day, user 12-18: conference abstracts left out). read_day stays the stored record (ingest rewrites
    from it)."""
    return prepare_day(read_day(source, d))

def days(source):
    out = []
    if not os.path.isdir(root()): return out
    for name in sorted(os.listdir(root())):
        try: d = dt.date.fromisoformat(name)
        except ValueError: continue
        if os.path.exists(_paths(source, d)[1]): out.append(d)        # a damaged meta still marks a day to redo
    return out

@contextlib.contextmanager
def writer_lock():
    """one writer at a time (ingest); raises StoreError if another holds it"""
    os.makedirs(root(), exist_ok=True)
    fh = open(os.path.join(root(), ".lock"), "w")
    try:
        try: fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: raise StoreError("another process is writing the paper store") from None
        yield
    finally: fh.close()
