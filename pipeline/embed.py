"""Module 4: paper vectors for the three encoders, with a text-hash cache.

  DATA/emb/<model>/<date>/<source>.npz   keys, text_sha, vecs (float32, unit rows) of every stored paper of that day

A day's vectors are valid only for the exact papers stored now: a paper whose text changed (text_sha) or that is new
is embedded again; the rest is reused. Text = title + abstract (paper.text_sha covers exactly these).
Models run on the GPU that CUDA_VISIBLE_DEVICES exposes (always 1 here). One model call at a time (EMBED_LOCK)."""
import os, threading, numpy as np
from . import config
from .store import papers as store

MODELS = ("specter2", "medcpt", "gte_large")
DIMS = {"specter2": 768, "medcpt": 768, "gte_large": 1024}
EMBED_LOCK = threading.Lock()

def _encode(model, papers):
    """papers -> (n, d) unit rows; the encoders are in encoders.py (a copy of ~/bioxplorer_eval/separability/embed.py,
    the code the earlier studies used, so the vectors are the same)"""
    if not papers: return np.zeros((0, DIMS[model]), np.float32)
    from .encoders import embed
    with EMBED_LOCK:
        v = embed(model, [(p["title"] or "", p["abstract"] or "") for p in papers], batch=64)
    v = np.asarray(v, np.float32)
    if v.shape != (len(papers), DIMS[model]) or not np.isfinite(v).all(): raise RuntimeError(f"{model}: bad vectors {v.shape}")
    return v

def encode(model, papers): return _encode(model, papers)

def _path(model, source, d): return os.path.join(config.DATA, "emb", model, d.isoformat(), f"{source}.npz")

def _read(path):
    try:
        z = np.load(path, allow_pickle=False)
        return list(z["keys"]), list(z["shas"]), z["vecs"]
    except (OSError, KeyError, ValueError): return [], [], None

class NotReady(RuntimeError):
    """the day's vectors have not been computed yet (the web side only reads; update.py computes)"""

_DAY_LOCKS, _DLOCK = {}, threading.Lock()
def _day_lock(path):
    with _DLOCK: return _DAY_LOCKS.setdefault(path, threading.Lock())

def day_vectors(model, source, d, papers=None, write=True, compute=True):
    """(keys, vecs) for every stored paper of the day, in store order; embeds only new or changed papers.
    compute=False: raise NotReady instead of embedding (review 4 H1: the page never computes).
    One computation per (model, source, day) at a time; the second caller then finds the file written."""
    if papers is None: papers = store.day_papers(source, d)
    path = _path(model, source, d)
    with _day_lock(path): return _day_vectors(model, path, papers, write, compute)

def _day_vectors(model, path, papers, write, compute):
    keys, shas, vecs = _read(path)
    old = {(k, s): vecs[i] for i, (k, s) in enumerate(zip(keys, shas))} if vecs is not None and len(keys) == len(vecs) else {}
    want = [(p["key"], p["text_sha"]) for p in papers]
    todo = [p for p, w in zip(papers, want) if w not in old]
    if todo and not compute: raise NotReady(f"{model}: {len(todo)} papers of {os.path.basename(os.path.dirname(path))} not embedded yet")
    new = dict(zip([(p["key"], p["text_sha"]) for p in todo], _encode(model, todo))) if todo else {}
    out = np.stack([old.get(w, new.get(w)) for w in want]) if want else np.zeros((0, DIMS[model]), np.float32)
    if write and (todo or len(keys) != len(want)):
        os.makedirs(os.path.dirname(path), exist_ok=True); tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp.npz"
        np.savez(tmp, keys=np.array([w[0] for w in want]), shas=np.array([w[1] for w in want]), vecs=out.astype(np.float32))
        os.replace(tmp, path)
    return [w[0] for w in want], out

def main():
    import argparse, datetime as dt, time
    ap = argparse.ArgumentParser(description="embed every complete stored day (only new/changed papers)")
    ap.add_argument("--models", default=",".join(MODELS)); a = ap.parse_args()
    for m in a.models.split(","):
        for src in config.SOURCES:
            for d in store.days(src):
                if not store.is_complete(src, d): continue
                t = time.time(); keys, v = day_vectors(m, src, d)
                print(f"{m} {d} {src} {len(keys)} vectors ({time.time() - t:.0f}s)", flush=True)

if __name__ == "__main__": main()
