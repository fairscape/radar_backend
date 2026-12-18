"""Guest sandbox: BioXplorer without signing in.

``POST /auth/guest`` opens an anonymous account and signs the browser in to
it with the ordinary session cookie (``idp`` "guest"). The account works
like any other, within limits, and is deleted with everything in it once
``BIOXPLORER_GUEST_HOURS`` have passed.

  - Address: ``guest-<random>@guest.bioxplorer.invalid``. ``.invalid`` is
    reserved (RFC 2606), so no sign-in can ever name the same account, and
    its OpenAlex contact address is the deployment's default, not this.
  - Limits, per guest account (``guest_usage``, migration 0043): PDFs
    uploaded, scans run (trial scans and Scan now), researcher imports
    (ORCID, Prosopia). A use counts when it is asked for. Year-range
    backfills, scheduled scans and chat (which spends the server's own LLM
    key) are refused outright. Generating research-topic labels is allowed:
    it runs on the guest's own Anthropic key or on the local clustering.
  - At most ``BIOXPLORER_GUEST_MAX_PER_DAY`` guest accounts are opened per
    24 hours, so the sandbox cannot spend the OpenAlex budget unbounded.
  - Deletion (``purge_expired``): when a guest account is opened, at start
    and hourly while the API runs (``run_purge_loop``), and from
    ``python -m rag_lib.api.guest purge``. Deleting closes the account's
    Chroma files this process holds open; the hourly round also closes those
    of accounts another process deleted (the command above), so the API
    does not collect open files for every guest it served.
"""

from __future__ import annotations

import asyncio
import secrets
import shutil
import sqlite3
from pathlib import Path
from typing import Annotated, Callable

import structlog
from fastapi import Depends, HTTPException, status

from rag_lib.db.repos import paper_rows, users

from . import oidc
from .deps import get_current_user, get_db
from .settings import Settings, get_settings

log = structlog.get_logger("rag_lib.api.guest")

# What each limited action is called in guest_usage, and its limit setting.
LIMITS: dict[str, str] = {
    "upload": "BIOXPLORER_GUEST_MAX_UPLOADS",
    "scan": "BIOXPLORER_GUEST_MAX_SCANS",
    "import": "BIOXPLORER_GUEST_MAX_IMPORTS",
    # cold-start mode (test site): Train now (since 12-17 evening; before, the wizard's scoring and threshold changes)
    "coldstart": "BIOXPLORER_GUEST_MAX_COLDSTART",
}
_NOUN = {"upload": "PDF uploads", "scan": "scans", "import": "researcher imports",
         "coldstart": "model trainings (Train now)"}

# How old an unfinished scan or import may be and still keep its guest
# account from being deleted (a run a crash left open must not keep it
# for ever).
_RUNNING_GRACE_HOURS = 2


class GuestsFull(Exception):
    """Today's guest accounts have all been given out."""


def is_guest(user: sqlite3.Row) -> bool:
    return oidc.is_guest_email(user["email"])


def _shown_actions() -> list[str]:
    """the limited actions a guest can take here: the cold-start one only in cold-start mode (review 9 L1)"""
    from rag_lib import coldstart
    return [a for a in LIMITS if a != "coldstart" or coldstart.enabled()]


def limits(settings: Settings) -> dict[str, int]:
    return {action: int(getattr(settings, LIMITS[action])) for action in _shown_actions()}


def usage(db: sqlite3.Connection, user_id: int) -> dict[str, int]:
    rows = db.execute(
        "SELECT action, COUNT(*) FROM guest_usage WHERE user_id = ? GROUP BY action", (int(user_id),)
    ).fetchall()
    shown = _shown_actions()
    used = {action: 0 for action in shown}
    used.update({r[0]: int(r[1]) for r in rows if r[0] in shown})
    return used


def expires_at(db: sqlite3.Connection, settings: Settings, user_id: int) -> str | None:
    row = db.execute(
        "SELECT strftime('%Y-%m-%dT%H:%M:%SZ', created_at, ?) FROM users WHERE id = ?",
        (f"+{int(settings.BIOXPLORER_GUEST_HOURS)} hours", int(user_id)),
    ).fetchone()
    return row[0] if row else None


def create(db: sqlite3.Connection, settings: Settings) -> tuple[sqlite3.Row, str]:
    """Open a guest account. Returns its row and the cookie token."""
    purge_expired(db, settings)
    opened = db.execute(
        "SELECT COUNT(*) FROM users WHERE email LIKE ? AND created_at > datetime('now', '-1 day')",
        (f"%@{oidc.GUEST_DOMAIN}",),
    ).fetchone()[0]
    if opened >= settings.BIOXPLORER_GUEST_MAX_PER_DAY:
        raise GuestsFull()
    sub = secrets.token_hex(8)
    email = f"guest-{sub}@{oidc.GUEST_DOMAIN}"
    row = users.upsert(db, email, mailto=settings.RADAR_DEFAULT_MAILTO)
    log.info("guest.opened", user_id=int(row["id"]))
    return row, oidc.sign_guest_session(settings, email, sub)


def limit(action: str) -> Callable:
    """Route dependency: a guest may do ``action`` only within its limit;
    each call counts as one use. Anyone signed in is not affected."""
    if action not in LIMITS:
        raise ValueError(action)

    def _check(
        user: Annotated[sqlite3.Row, Depends(get_current_user)],
        db: Annotated[sqlite3.Connection, Depends(get_db)],
        settings: Annotated[Settings, Depends(get_settings)],
    ) -> None:
        if not is_guest(user):
            return
        cap = limits(settings)[action]
        if usage(db, int(user["id"]))[action] >= cap:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=(f"Guest sessions allow {cap} {_NOUN[action]}, and this one has used them. "
                        "Sign in to go on without limits."),
            )
        db.execute("INSERT INTO guest_usage (user_id, action) VALUES (?, ?)", (int(user["id"]), action))
        db.commit()

    return _check


def limit_unless_done(action: str) -> Callable:
    """Route dependency like ``limit`` that only checks: refused (429) once the limit is used up, but counts nothing;
    the route counts a use with ``count`` once the action has actually been done (user 12-17, Train now: a refusal,
    a failure or a no-op costs a guest nothing). Not atomic: actions running at once (Train now of two interests)
    can each pass at the last use, so a guest may end up a few over the limit; accepted, the count stays exact."""
    if action not in LIMITS:
        raise ValueError(action)

    def _check(
        user: Annotated[sqlite3.Row, Depends(get_current_user)],
        db: Annotated[sqlite3.Connection, Depends(get_db)],
        settings: Annotated[Settings, Depends(get_settings)],
    ) -> None:
        if not is_guest(user):
            return
        cap = limits(settings)[action]
        if usage(db, int(user["id"]))[action] >= cap:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=(f"Guest sessions allow {cap} {_NOUN[action]}, and this one has used them. "
                        "Sign in to go on without limits."),
            )

    return _check


def count(db: sqlite3.Connection, user: sqlite3.Row, action: str) -> None:
    """one use of ``action`` done (see limit_unless_done); no-op for anyone who is not a guest"""
    if action not in LIMITS:
        raise ValueError(action)
    if not is_guest(user):
        return
    db.execute("INSERT INTO guest_usage (user_id, action) VALUES (?, ?)", (int(user["id"]), action))
    db.commit()


def not_for_guests(what: str) -> Callable:
    """Route dependency: refused to guest accounts (403)."""

    def _check(user: Annotated[sqlite3.Row, Depends(get_current_user)]) -> None:
        if is_guest(user):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"{what} is not available in a guest session. Sign in to use it.",
            )

    return _check


def purge_expired(db: sqlite3.Connection, settings: Settings) -> int:
    """Delete every guest account older than BIOXPLORER_GUEST_HOURS, with
    its interests, imports, uploads, files and feed. Returns how many."""
    hours = int(settings.BIOXPLORER_GUEST_HOURS)
    ids = [int(r[0]) for r in db.execute(
        "SELECT id FROM users WHERE email LIKE ? AND created_at <= datetime('now', ?)",
        (f"%@{oidc.GUEST_DOMAIN}", f"-{hours} hours"),
    )]
    n = 0
    for uid in ids:
        running = db.execute(
            "SELECT 1 FROM gather_runs WHERE user_id = ? AND finished_at IS NULL"
            " AND started_at > datetime('now', ?)",
            (uid, f"-{_RUNNING_GRACE_HOURS} hours"),
        ).fetchone()
        if running:
            continue  # next round
        try:
            _delete_account(db, settings, uid)
            n += 1
        except Exception:  # noqa: BLE001 -- one account must not stop the rest
            db.rollback()
            log.exception("guest.purge_failed", user_id=uid)
    if n:
        log.info("guest.purged", n=n)
    return n


def _delete_account(db: sqlite3.Connection, settings: Settings, uid: int) -> None:
    # The papers this account brought in: once it is gone, those nothing
    # else names go too (paper_rows decides, for every user).
    papers = {r[0] for r in db.execute(
        """
        SELECT openalex_id FROM paper_uploads WHERE user_id = :u
        UNION SELECT version_id FROM paper_versions WHERE user_id = :u
        UNION SELECT openalex_id FROM papers WHERE uploaded_by_user_id = :u
        UNION SELECT s.openalex_id FROM profile_seeds s JOIN profiles p ON p.id = s.profile_id WHERE p.user_id = :u
        UNION SELECT c.openalex_id FROM profile_candidates c JOIN profiles p ON p.id = c.profile_id WHERE p.user_id = :u
        UNION SELECT rp.openalex_id FROM researcher_papers rp JOIN researchers r ON r.id = rp.researcher_id
              WHERE r.user_id = :u
        UNION SELECT openalex_id FROM vault_kept WHERE user_id = :u
        """,
        {"u": uid},
    )}
    vault_dir = Path(settings.RADAR_VAULT_DIR) / str(uid)
    if not db.in_transaction:
        db.execute("BEGIN IMMEDIATE")
    try:
        # Tables whose user_id does not cascade, children first.
        db.execute("DELETE FROM chat_turns WHERE user_id = ?", (uid,))
        db.execute("DELETE FROM feedback_events WHERE user_id = ?", (uid,))
        db.execute("DELETE FROM profiles WHERE user_id = ? AND edit_of IS NOT NULL", (uid,))
        db.execute("DELETE FROM profiles WHERE user_id = ?", (uid,))
        db.execute("DELETE FROM gather_runs WHERE user_id = ?", (uid,))
        db.execute("UPDATE papers SET uploaded_by_user_id = NULL WHERE uploaded_by_user_id = ?", (uid,))
        # The rest cascades: researchers and their papers, uploads, versions,
        # vault_kept, write_leases, guest_usage.
        db.execute("DELETE FROM users WHERE id = ?", (uid,))
        for pid in papers:
            if paper_rows.delete_if_unused(db, pid):
                continue
            # Kept because another account names it: what this guest's file
            # put in it goes with the file.
            db.execute(
                "UPDATE papers SET body_text = NULL, local_path = NULL WHERE openalex_id = ? AND local_path LIKE ?",
                (pid, f"{vault_dir}%"),
            )
        db.commit()
    except BaseException:
        db.rollback()
        raise
    # Close what this process holds open in the account's Chroma directory
    # first: chromadb keeps it open for the life of the process, and on NFS
    # an open file left behind keeps the directory (review 12-08).
    from rag_lib.rag.indexer import release_user_clients

    release_user_clients(settings, uid)
    for d in (vault_dir, Path(settings.RADAR_CHROMA_DIR) / str(uid)):
        shutil.rmtree(d, ignore_errors=True)
    log.info("guest.deleted", user_id=uid, papers_checked=len(papers))


async def run_purge_loop(settings: Settings, every_s: int = 3600) -> None:
    """While the API runs: delete expired guest accounts once an hour."""
    from rag_lib.db import connect

    def _once() -> None:
        from rag_lib.rag.indexer import release_clients_except

        conn = connect(settings.RADAR_DB_PATH)
        try:
            purge_expired(conn, settings)
            # Accounts deleted by another process (``python -m ... purge``)
            # still have their Chroma files open in this one: close them.
            ids = {int(r[0]) for r in conn.execute("SELECT id FROM users")}
        finally:
            conn.close()
        release_clients_except(settings, ids)

    while True:
        try:
            await asyncio.to_thread(_once)
        except Exception:  # noqa: BLE001 -- keep the loop alive
            log.exception("guest.purge_loop_failed")
        await asyncio.sleep(every_s)


if __name__ == "__main__":  # python -m rag_lib.api.guest purge
    import sys

    from rag_lib.db import connect

    if sys.argv[1:] != ["purge"]:
        sys.exit("usage: python -m rag_lib.api.guest purge")
    s = get_settings()
    c = connect(s.RADAR_DB_PATH)
    try:
        print(f"deleted {purge_expired(c, s)} expired guest account(s)")
    finally:
        c.close()
