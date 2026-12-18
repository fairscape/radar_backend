"""Source registry. Only the sources named in config.SOURCES are used; every module asks here, never imports a
source directly, so adding bioRxiv/medRxiv later is a new module + one line in config."""
import importlib
from .. import config

REQUIRED = ("NAME", "fetch_day", "count_day", "lookup", "keep")
# fetch_day(d, previous=papers already stored for d) returns (all papers of the day, meta); ingest relies on:
#   expected (int, the source's own count), fetch_complete (bool), deficit (JSON value naming what is missing),
#   clean (bool: no request failed this run). A source should download only what `previous` lacks.
META_KEYS = ("expected", "fetch_complete", "deficit", "clean")

def get(name):
    if name not in config.SOURCES: raise KeyError(f"source {name!r} is not enabled (config.SOURCES = {config.SOURCES})")
    m = importlib.import_module(f"{__name__}.{name}")
    missing = [f for f in REQUIRED if not hasattr(m, f)]
    if missing or m.NAME != name: raise TypeError(f"source module {name!r} breaks the interface: missing {missing}")
    return m

def enabled():
    return [get(n) for n in config.SOURCES]
