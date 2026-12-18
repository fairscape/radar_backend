"""Guest sandbox (rag_lib.api.guest): an account without signing in,
with limits, deleted once its hours are up."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from rag_lib.api import guest, oidc
from rag_lib.api import settings as settings_module
from rag_lib.db import apply_migrations, connect
from rag_lib.db.repos import papers as papers_repo
from rag_lib.db.repos import profiles as profiles_repo

SECRET = "session-key-for-tests-only-32bytes"


def _make_app(tmp_path, monkeypatch, **env):
    db = tmp_path / "radar.db"
    base = {
        "RADAR_DB_PATH": str(db),
        "RADAR_VAULT_DIR": str(tmp_path / "vault"),
        "RADAR_CHROMA_DIR": str(tmp_path / "chroma"),
        "RADAR_LOG_JSON": "false",
        "RADAR_SCHEDULER_ENABLED": "false",
        "BIOXPLORER_SESSION_SECRET": SECRET,
        "BIOXPLORER_GUEST_ENABLED": "true",
    }
    for k, v in {**base, **env}.items():
        monkeypatch.setenv(k, v)
    settings_module.get_settings.cache_clear()
    conn = connect(db)
    apply_migrations(conn)
    conn.close()
    from rag_lib.api.app import create_app
    return create_app(), db


@pytest.fixture()
def app(tmp_path, monkeypatch):
    a, _ = _make_app(tmp_path, monkeypatch)
    yield a
    settings_module.get_settings.cache_clear()


def _session(app, steps):
    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await steps(client)
    return asyncio.run(_run())


def test_guest_off_by_default(tmp_path, monkeypatch):
    a, _ = _make_app(tmp_path, monkeypatch, BIOXPLORER_GUEST_ENABLED="false")

    async def steps(c):
        return await c.get("/auth/config"), await c.post("/auth/guest")
    cfg, start = _session(a, steps)
    assert cfg.json()["guest"] is None
    assert start.status_code == 404
    settings_module.get_settings.cache_clear()


def test_guest_session_signs_in(app):
    async def steps(c):
        before = await c.get("/api/users/me")
        start = await c.post("/auth/guest")
        return before, start, await c.get("/api/users/me"), await c.get("/auth/config")
    before, start, me, cfg = _session(app, steps)
    assert before.status_code == 401          # cookie mode: no demo-user fallback
    assert start.status_code == 200, start.text
    body = me.json()
    assert oidc.is_guest_email(body["email"])
    assert body["guest"]["limits"] == {"upload": 5, "scan": 3, "import": 2}       # cold-start mode off: no cold-start limit
    assert body["guest"]["used"] == {"upload": 0, "scan": 0, "import": 0}
    assert body["guest"]["expires_at"]
    assert body["mailto"] != body["email"]    # OpenAlex gets the deployment's address
    assert cfg.json()["signed_in_with"] == "guest"
    assert cfg.json()["guest"]["hours"] == 24


def test_two_guests_are_two_accounts(app):
    async def one(c):
        await c.post("/auth/guest")
        return (await c.get("/api/users/me")).json()["id"]
    assert _session(app, one) != _session(app, one)


def test_guest_cannot_be_opened_cross_site(app):
    async def steps(c):
        return await c.post("/auth/guest", headers={"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"})
    assert _session(app, steps).status_code == 403


def test_daily_cap(tmp_path, monkeypatch):
    a, _ = _make_app(tmp_path, monkeypatch, BIOXPLORER_GUEST_MAX_PER_DAY="1")

    async def steps(c):
        return await c.post("/auth/guest"), await c.post("/auth/guest")
    first, second = _session(a, steps)
    assert first.status_code == 200
    assert second.status_code == 429
    settings_module.get_settings.cache_clear()


def test_upload_limit(tmp_path, monkeypatch):
    a, _ = _make_app(tmp_path, monkeypatch, BIOXPLORER_GUEST_MAX_UPLOADS="1")

    async def steps(c):
        await c.post("/auth/guest")
        files = {"file": ("x.pdf", b"not a pdf", "application/pdf")}
        first = await c.post("/api/vault/upload", files=files)
        second = await c.post("/api/vault/upload", files=files)
        return first, second, (await c.get("/api/users/me")).json()
    first, second, me = _session(a, steps)
    assert first.status_code != 429            # refused for being no PDF, but allowed to try
    assert second.status_code == 429
    assert "Sign in" in second.json()["detail"]
    assert me["guest"]["used"]["upload"] == 1
    settings_module.get_settings.cache_clear()


def test_chat_refused_to_guests(app):
    async def steps(c):
        await c.post("/auth/guest")
        return await c.post("/api/chat", json={"question": "hi"})
    r = _session(app, steps)
    assert r.status_code == 403
    assert "guest session" in r.json()["detail"]


def test_guest_cookie_is_not_renewed():
    s = settings_module.Settings(BIOXPLORER_SESSION_SECRET=SECRET, BIOXPLORER_GUEST_ENABLED=True)
    tok = oidc.sign_guest_session(s, f"guest-x@{oidc.GUEST_DOMAIN}", "x")
    sess = oidc.read_session(s, tok)
    sess["iat"] = 0                            # long past half its life
    assert oidc.renewed_session(s, sess) is None


def test_guest_needs_session_secret():
    with pytest.raises(ValueError):
        settings_module.Settings(BIOXPLORER_GUEST_ENABLED=True, BIOXPLORER_SESSION_SECRET=None)


def test_purge_deletes_expired_guest_and_its_data(tmp_path, monkeypatch):
    a, db_path = _make_app(tmp_path, monkeypatch)

    async def start(c):
        await c.post("/auth/guest")
        me = (await c.get("/api/users/me")).json()
        return me["id"], c.cookies
    uid, cookies = _session(a, start)

    settings = settings_module.get_settings()
    conn = connect(db_path)
    # An interest with a private upload as its seed, and the file on disk.
    vault_dir = tmp_path / "vault" / str(uid)
    vault_dir.mkdir(parents=True)
    pdf = vault_dir / "abc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    papers_repo.upsert(conn, {"openalex_id": "local:abc", "title": "Draft manuscript",
                              "local_path": str(pdf), "uploaded_by_user_id": uid})
    conn.execute("INSERT INTO paper_uploads (user_id, openalex_id, file_hash, local_path) VALUES (?, ?, 'abc', ?)",
                 (uid, "local:abc", str(pdf)))
    pid = profiles_repo.create_draft(conn, user_id=uid, name="Guest interest", slug="guest-interest")
    profiles_repo.attach_seed(conn, pid, "local:abc")
    # Someone else's account is not touched.
    other = conn.execute("INSERT INTO users (email, mailto) VALUES ('alice@example.org', 'alice@example.org')").lastrowid
    profiles_repo.create_draft(conn, user_id=other, name="Alice", slug="alice")
    conn.commit()

    assert guest.purge_expired(conn, settings) == 0       # not expired yet
    conn.execute("UPDATE users SET created_at = datetime('now', '-25 hours') WHERE id = ?", (uid,))
    conn.commit()
    assert guest.purge_expired(conn, settings) == 1

    assert conn.execute("SELECT 1 FROM users WHERE id = ?", (uid,)).fetchone() is None
    assert conn.execute("SELECT 1 FROM profiles WHERE user_id = ?", (uid,)).fetchone() is None
    assert conn.execute("SELECT 1 FROM papers WHERE openalex_id = 'local:abc'").fetchone() is None
    assert not vault_dir.exists()
    assert conn.execute("SELECT 1 FROM profiles WHERE user_id = ?", (other,)).fetchone() is not None
    conn.close()

    async def again(c):
        c.cookies = cookies
        return await c.get("/api/users/me")
    assert _session(a, again).status_code == 401           # the old cookie opens nothing
    settings_module.get_settings.cache_clear()


def _cached_chroma_dirs():
    from chromadb.api.shared_system_client import SharedSystemClient
    return set(SharedSystemClient._identifier_to_system)


def test_purge_closes_the_guests_chroma_files(tmp_path, monkeypatch, live_chroma):
    """chromadb keeps a directory's client open for the life of the process;
    deleting a guest must close it, or the API collects open files for every
    guest it served (review 12-08)."""
    from rag_lib.rag import indexer

    a, db_path = _make_app(tmp_path, monkeypatch)

    async def start(c):
        await c.post("/auth/guest")
        return (await c.get("/api/users/me")).json()["id"]
    uid = _session(a, start)
    settings = settings_module.get_settings()
    indexer.index_user_collection(settings, uid).add(ids=["x"], documents=["a chunk"], embeddings=[[0.1, 0.2]])
    chroma_dir = tmp_path / "chroma" / str(uid)
    assert str(chroma_dir) in _cached_chroma_dirs()

    conn = connect(db_path)
    conn.execute("UPDATE users SET created_at = datetime('now', '-25 hours') WHERE id = ?", (uid,))
    conn.commit()
    assert guest.purge_expired(conn, settings) == 1
    conn.close()
    assert str(chroma_dir) not in _cached_chroma_dirs()
    assert not chroma_dir.exists()
    settings_module.get_settings.cache_clear()


def test_release_clients_except_keeps_live_accounts(tmp_path, monkeypatch, live_chroma):
    """The hourly round closes the Chroma files of accounts another process
    deleted, and only those."""
    from rag_lib.rag import indexer

    monkeypatch.setenv("RADAR_CHROMA_DIR", str(tmp_path / "chroma"))
    settings_module.get_settings.cache_clear()
    settings = settings_module.get_settings()
    for uid in (1001, 1002):
        indexer.index_user_collection(settings, uid)
    kept, gone = str(tmp_path / "chroma" / "1001"), str(tmp_path / "chroma" / "1002")
    assert {kept, gone} <= _cached_chroma_dirs()

    assert indexer.release_clients_except(settings, {1001}) == 1
    assert gone not in _cached_chroma_dirs()
    assert kept in _cached_chroma_dirs()
    assert indexer.release_user_clients(settings, 1001) == 1
    assert kept not in _cached_chroma_dirs()
    settings_module.get_settings.cache_clear()
