"""Cold-start mode API (test site, 2026-12-14; rag_lib/coldstart.py). 404 everywhere when the mode is off."""
from __future__ import annotations

import sqlite3
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from ... import coldstart
from ...db.repos import profiles as profiles_repo
from ...redact import public_error
from .. import guest
from ..deps import get_current_user, get_db

router = APIRouter()


def _on() -> None:
    if not coldstart.enabled():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="cold-start mode is off")


def _profile(db: sqlite3.Connection, user: sqlite3.Row, slug: str) -> sqlite3.Row:
    row = profiles_repo.get_by_slug(db, int(user["id"]), slug)
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"'{slug}' not found")
    return row


def _guard(f, *a, **k):
    try:
        return f(*a, **k)
    except coldstart.ColdstartError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("/status")
def coldstart_status(user: Annotated[sqlite3.Row, Depends(get_current_user)]) -> dict:
    """whether the mode is on (the frontend asks once); never 404, so the page can tell"""
    if not coldstart.enabled():
        return {"enabled": False}
    try:
        ds = coldstart.days()
    except Exception as exc:  # noqa: BLE001 -- the pipeline store being unreadable is reported, not raised
        return {"enabled": True, "days": [], "error": public_error(exc)}
    return {"enabled": True, "days": ds, "latestDay": ds[0] if ds else None,
            "startDay": coldstart.first_day(ds) if ds else None, "models": list(coldstart.models()),
            "dayN": coldstart.day_n()}


@router.post("/{slug}/train", dependencies=[Depends(_on), Depends(guest.limit_unless_done("coldstart"))])
def train(slug: str, user: Annotated[sqlite3.Row, Depends(get_current_user)],
          db: Annotated[sqlite3.Connection, Depends(get_db)]) -> dict:
    """Train now (user 12-17): the interest's LR model from its labels right away, not at night. 409 while a scan of it
    or its training runs; a no-op (trained: false) when the labels have not changed since the current model. A guest's
    use is counted only when a new model was trained (user 12-17: refusals, failures and no-ops cost nothing)."""
    _on()
    row = _profile(db, user, slug)
    if row["is_draft"]:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"no live interest '{slug}'")
    from ..settings import get_settings
    try:
        out = coldstart.train_now(str(get_settings().RADAR_DB_PATH), int(row["id"]))
    except coldstart.TrainBusy as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except coldstart.ColdstartError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if out["trained"]:
        guest.count(db, user, "coldstart")
    return out


@router.get("/{slug}/results")
def results(slug: str, user: Annotated[sqlite3.Row, Depends(get_current_user)],
            db: Annotated[sqlite3.Connection, Depends(get_db)]) -> dict:
    _on()
    row = _profile(db, user, slug)
    pid = int(row["id"])
    return {"dayN": coldstart.day_n(), "days": coldstart.results(db, pid),
            "model": coldstart.model_status(db, pid), "models": list(coldstart.models())}
