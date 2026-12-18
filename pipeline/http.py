"""The one place that talks HTTP.

Two profiles:
  bulk         daily/backfill downloads: long timeout, several retries with growing waits
  interactive  a person is waiting (seed lookup): short timeout, one retry
Requests to one host are spaced by its pause, also across threads.
404 -> NotFound at once; other 4xx except 429 -> FetchError at once (asking again will not help);
timeouts, 5xx and 429 are retried. Error messages never contain the URL (it may carry an API key)."""
import threading, time, urllib.error, urllib.parse, urllib.request
from . import config

PROFILES = {"bulk": {"timeout": 180, "tries": 5, "backoff": 10},
            "interactive": {"timeout": 15, "tries": 2, "backoff": 2}}

class FetchError(RuntimeError): pass        # the service could not be asked: "try again", never "not found"
class NotFound(FetchError): pass            # the service answered: no such record

_lock = threading.Lock()
_hosts = {}                                  # host -> [lock, last request time]
COUNT = {}                                   # host -> requests sent

def _space(host, pause):
    with _lock: h = _hosts.setdefault(host, [threading.Lock(), 0.0]); COUNT[host] = COUNT.get(host, 0) + 1
    with h[0]:
        wait = h[1] + pause - time.time()
        if wait > 0: time.sleep(wait)
        h[1] = time.time()

def get(url, data=None, profile="bulk", pause=0.4, label=""):
    """returns bytes; raises NotFound or FetchError. data -> POST form."""
    p = PROFILES[profile]; host = urllib.parse.urlsplit(url).netloc; what = label or host
    body = urllib.parse.urlencode(data).encode() if data else None
    err = "?"
    for attempt in range(p["tries"]):
        _space(host, pause)
        try:
            req = urllib.request.Request(url, data=body, headers={"User-Agent": config.USER_AGENT})
            return urllib.request.urlopen(req, timeout=p["timeout"]).read()
        except urllib.error.HTTPError as e:
            if e.code == 404: raise NotFound(f"{what}: not found") from None
            if 400 <= e.code < 500 and e.code != 429: raise FetchError(f"{what}: HTTP {e.code}") from None
            err = f"HTTP {e.code}"
        except Exception as e:
            err = type(e).__name__
        if attempt < p["tries"] - 1: time.sleep(p["backoff"] * (attempt + 1))
    raise FetchError(f"{what}: failed after {p['tries']} tries ({err})")
