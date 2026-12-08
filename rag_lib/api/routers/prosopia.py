"""Prosopia import routes.

Its own router rather than three more endpoints on ``profiles.py``:
the import is a self-contained integration with an outside service, and
keeping it separate means the Prosopia client, its failure modes and its
test seams never have to be understood by anyone reading the profile
CRUD.

The flow is the wizard dry-run's, for the same reason. The expensive
part — an OpenAlex resolution and an embedding per paper, 82 of them for
the reference profile — cannot run inside a request. So:

  ``POST /api/import/prosopia``      reads the profile, creates the
                                     draft, opens a ``gather_runs`` row
                                     and hands the rest to the scheduler.
                                     Returns ``{draft_slug, run_id}``.
  ``GET  /api/import/prosopia/{id}`` the audit row, plus ``result`` once
                                     the job finished cleanly.

Splitting it this way also puts the errors where they belong: a slug the
Prosopia instance has never heard of is a 404 on the POST, not a run row
the caller has to poll to discover was pointless.
"""

from __future__ import annotations

import json
import sqlite3

import structlog
from datetime import datetime, timezone
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from ...openalex_status import OpenAlexUnavailable
from ...redact import public_error

from .. import draft_lock
from .. import guest
from ..deps import get_current_user, get_db, get_settings
from ..schemas import (
    GatherRun,
    OrcidImportRequest,
    OrcidWorksResponse,
    ProsopiaImportRequest,
    ProsopiaImportResult,
    ProsopiaImportStart,
    ProsopiaImportStatus,
    ProsopiaWorksResponse,
)
from ..settings import Settings
from ...db.repos import users as _users_repo

log = structlog.get_logger("rag_lib.api.routers.prosopia")

router = APIRouter()


TIER = "prosopia_import"
TIER_ORCID = "orcid_import"


def get_prosopia_client():
    """Prosopia client dependency.

    ``None`` in production so the service builds one from the request's
    ``base_url`` / settings. Tests override this in
    ``app.dependency_overrides`` to inject a fake and stay offline.
    """
    return None


def get_import_openalex_client():
    """OpenAlex client for the import path.

    ``None`` in production. When a test overrides it, the import also
    runs *inline* rather than on the scheduler — the same bargain the
    wizard's dry-run route strikes with its fixture gatherer, so the
    test harness never has to drive APScheduler to see a result.
    """
    return None



def prosopia_http_error(exc: Exception, ref: str) -> HTTPException:
    """The answer for a Prosopia read that failed, one place for every route.

    404 no such profile; 403 not public; 422 no papers; 502 for the rest
    (its interface changed, or it could not be read).
    """
    from ..services import prosopia as prosopia_service

    if isinstance(exc, prosopia_service.ProfileNotFound):
        # The client's own message is more specific when it names the
        # ref (an ORCID nobody published under); otherwise say which
        # slug was asked for, since a bare "not found" helps nobody.
        message = str(exc)
        if (ref or "").strip().lower() not in message.lower():
            message = f"prosopia profile '{ref}' not found"
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=message)
    if isinstance(exc, prosopia_service.ProfileNotPublic):
        return HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))
    if isinstance(exc, prosopia_service.ProfileEmpty):
        return HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    if isinstance(exc, prosopia_service.ProsopiaFormatChanged):
        return HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc))
    return HTTPException(
        status_code=status.HTTP_502_BAD_GATEWAY,
        detail=f"could not read prosopia profile '{ref}': {public_error(exc)}",
    )

@router.post("/prosopia", response_model=ProsopiaImportStart, dependencies=[Depends(guest.limit("import"))])
def import_prosopia(
    body: ProsopiaImportRequest,
    request: Request,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    prosopia_client: Annotated[object | None, Depends(get_prosopia_client)] = None,
    openalex_client: Annotated[
        object | None, Depends(get_import_openalex_client)
    ] = None,
) -> ProsopiaImportStart:
    """Start importing a published Prosopia profile as a draft's seeds.

    The draft exists by the time this returns, so the caller can route
    straight to the wizard and watch the seeds arrive. Poll
    ``GET /api/import/prosopia/{run_id}`` for progress and the per-rung
    result.

    400 means the ref was empty; 404 means the Prosopia instance does
    not have that profile; 502 means it could not be read at all.
    Anything that goes wrong *after* the job starts lands on
    ``run.error`` instead — by then the draft is real and the caller
    needs the run row, not an exception.
    """
    from ...scheduler.jobs import import_prosopia_profile
    from ..services import orcid as orcid_service
    from ..services import prosopia as prosopia_service
    from ...db.repos import gather_runs as gather_runs_repo

    with orcid_service.import_start_lock(int(user["id"])):
        try:
            plan = prosopia_service.prepare_import(
                db,
                settings,
                user_id=int(user["id"]),
                ref=body.ref,
                base_url=body.base_url or settings.RADAR_PROSOPIA_BASE_URL,
                name=body.name,
                embedding_model=body.embedding_model,
                prosopia_client=prosopia_client,
                paper_ids=body.paper_ids,
                into=body.into,
                save_profile=body.save_profile,
            )
        except prosopia_service.DraftNotFound as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except draft_lock.DraftOpenElsewhere:
            raise                              # a 409 (app handler), not "could not read"
        except orcid_service.ImportAlreadyRunning as exc:
            # As the ORCID route: the run already filling this draft, or a 409.
            if exc.slug is None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="This researcher's papers are still being imported. Try again when that finishes.",
                ) from exc
            log.info("prosopia.import_already_running",
                     user_id=int(user["id"]), draft_slug=exc.slug, run_id=exc.run_id)
            return ProsopiaImportStart(draft_slug=exc.slug, run_id=exc.run_id, already_running=True)
        except prosopia_service.PapersNotFound as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=str(exc),
            ) from exc
        except prosopia_service.ProsopiaError as exc:
            raise prosopia_http_error(exc, body.ref) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc),
            ) from exc

        return launch_import(request, db, settings, plan, user_id=int(user["id"]),
                             tier=TIER, openalex_client=openalex_client)


def launch_import(
    request: Request,
    db: sqlite3.Connection,
    settings: Settings,
    plan,
    *,
    user_id: int,
    tier: str,
    openalex_client: object | None,
) -> ProsopiaImportStart:
    """Open the run row and start the import job for ``plan``.

    Shared by the Prosopia, ORCID and researcher kick-off routes: once a
    plan exists they are the same job (``run_import``), audited under a
    different ``tier_used`` so the run history says where the papers
    came from. ``draft_slug`` in the ack is null for a researcher
    import, which creates no draft.
    """
    from ...scheduler.jobs import import_prosopia_profile
    from ..services import prosopia as prosopia_service
    from ...db.repos import gather_runs as gather_runs_repo
    from ...db.repos import researchers as researchers_repo

    # Opened eagerly so the response can echo a real run_id even on the
    # inline path below.
    try:
        run_id = gather_runs_repo.start(
            db,
            profile_id=plan.profile_id,
            researcher_id=plan.researcher_id,
            user_id=user_id,
            tier_used=tier,
            import_orcid=plan.import_orcid,
            import_key=plan.import_key,
            opened_draft=plan.new_draft,
        )
    except sqlite3.IntegrityError as exc:
        # The draft or the researcher was deleted in another tab while the
        # source was read: the run's foreign key fails (it was a 500).
        db.rollback()
        prosopia_service.undo_import(db, plan)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="the draft or researcher to import into no longer exists",
        ) from exc
    if plan.researcher_id is not None:
        # Point the researcher at its run right away, so a listing made
        # while the job is still resolving papers can say "importing".
        researchers_repo.set_last_run(db, plan.researcher_id, run_id)

    if openalex_client is not None:
        # Test path: run synchronously with the injected client so tests
        # don't have to coordinate with APScheduler. The response shape
        # is unchanged — the run has simply already finished by the time
        # the first poll arrives.
        try:
            result = prosopia_service.run_import(
                db, settings, plan=plan, openalex_client=openalex_client,
                run_id=run_id,
            )
        except Exception as exc:  # noqa: BLE001 — mirror the job's audit write
            gather_runs_repo.finish(
                db, run_id, n_fetched=0, n_new=0, n_redup=0,
                tier_used=tier, error=prosopia_service.import_error(exc),
            )
            prosopia_service.undo_import(db, plan, run_id=run_id)
            raise
        gather_runs_repo.finish(
            db, run_id,
            n_fetched=result["drafted"],
            n_new=result["drafted"],
            n_redup=0,
            tier_used=tier,
            result_json=json.dumps(result),
        )
        return ProsopiaImportStart(draft_slug=plan.draft_slug, run_id=run_id)

    scheduler = getattr(request.app.state, "scheduler", None)
    if scheduler is None:
        gather_runs_repo.finish(
            db, run_id, n_fetched=0, n_new=0, n_redup=0, tier_used=tier,
            error="scheduler disabled (set RADAR_SCHEDULER_ENABLED=true)",
        )
        prosopia_service.undo_import(db, plan, run_id=run_id)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="scheduler disabled (set RADAR_SCHEDULER_ENABLED=true)",
        )
    try:
        _schedule_import(scheduler, plan, run_id=run_id, tier=tier)
    except Exception as exc:  # noqa: BLE001 -- open, the row showed "importing" for 30 minutes
        gather_runs_repo.finish(
            db, run_id, n_fetched=0, n_new=0, n_redup=0, tier_used=tier,
            error=f"could not schedule: {type(exc).__name__}: {exc}",
        )
        prosopia_service.undo_import(db, plan, run_id=run_id)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="the background scheduler refused the job; try again in a moment",
        ) from exc
    return ProsopiaImportStart(draft_slug=plan.draft_slug, run_id=run_id)


def _schedule_import(scheduler, plan, *, run_id: int, tier: str) -> str:
    """Hand the import to the scheduler. Dropped unrun (queued past the
    grace time), its row closes and what the request made for it goes, as
    when the scheduler refuses it (CR.6). Returns the job id."""
    from ...scheduler import runner as scheduler_runner
    from ...scheduler.jobs import import_prosopia_profile
    from ..services import prosopia as prosopia_service

    job_id = f"{tier}:{plan.profile_id or 0}:{plan.researcher_id or 0}:{run_id}"
    scheduler_runner.close_run_if_missed(
        job_id, run_id, what="import",
        undo=lambda conn: prosopia_service.undo_import(conn, plan, run_id=run_id))
    try:
        scheduler.add_job(
            import_prosopia_profile,
            trigger="date",
            run_date=datetime.now(tz=timezone.utc),
            args=[plan],
            kwargs={"run_id": run_id},
            id=job_id,
            replace_existing=False,
            max_instances=1,
        )
    except Exception:
        scheduler_runner.forget_missed(job_id)
        raise
    return job_id


# The old private name, for anything that imported it.
_launch = launch_import


@router.get("/orcid/{orcid}/works", response_model=OrcidWorksResponse)
def orcid_works(
    orcid: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    openalex_client: Annotated[
        object | None, Depends(get_import_openalex_client)
    ] = None,
) -> OrcidWorksResponse:
    """The works OpenAlex attributes to an ORCID, for the user to pick from.

    400 for something that is not an ORCID; 502 when OpenAlex could not
    be read. An ORCID with no works is a 200 with an empty list and no
    name — nothing is wrong, there is just nothing to import.
    """
    from ...openalex_client import OpenAlexClient
    from ...secret_text import MESSAGE as SECRET_MESSAGE, looks_like_secret
    from ..services import orcid as orcid_service

    oid = orcid_service.normalize_orcid(orcid)
    if not oid:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            # Not echoed when it looks like a key (RD).
            detail=(SECRET_MESSAGE if looks_like_secret(orcid) else
                    f"'{orcid}' is not an ORCID iD (expected 0000-0000-0000-0000 with a valid last check digit)"),
        )
    client = openalex_client or OpenAlexClient(mailto=_users_repo.mailto_from_row(user, settings.RADAR_DEFAULT_MAILTO))
    try:
        listing = orcid_service.list_works(oid, client)
    except orcid_service.OrcidNotFound as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except OpenAlexUnavailable:
        # A 503 with the pause (app handler).
        raise
    except Exception as exc:  # noqa: BLE001 — upstream trouble is a 502
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"could not read works for ORCID {oid} from OpenAlex: {public_error(exc)}",
        ) from exc
    return OrcidWorksResponse(**listing, saved_profile=_saved_profile(db, user, "orcid", oid, oid))


@router.post("/orcid", response_model=ProsopiaImportStart, dependencies=[Depends(guest.limit("import"))])
def import_orcid(
    body: OrcidImportRequest,
    request: Request,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    openalex_client: Annotated[
        object | None, Depends(get_import_openalex_client)
    ] = None,
) -> ProsopiaImportStart:
    """Import the chosen works of an ORCID as a draft's seeds.

    Same contract as the Prosopia kick-off: the draft exists when this
    returns, the resolution + embedding runs under ``run_id``, and
    ``GET /api/import/prosopia/{run_id}`` reports on it (the status route
    reads any import run, whichever route started it). 400 for a bad
    ORCID or an empty selection, 404 when none of the selected works are
    the author's, 502 when OpenAlex could not be read.

    One 200 does not mean a start: when an import of this person is
    already in flight the response carries ``already_running=True`` and
    points at that run, and *this* request's selection is discarded. The
    client has to say so rather than report progress for a selection the
    server never saw.
    """
    from ..services import orcid as orcid_service
    from ..services import prosopia as prosopia_service

    with orcid_service.import_start_lock(int(user["id"])):
        try:
            plan = orcid_service.prepare_import(
                db,
                settings,
                user_id=int(user["id"]),
                orcid=body.orcid,
                openalex_ids=body.openalex_ids,
                name=body.name,
                embedding_model=body.embedding_model,
                openalex_client=openalex_client,
                into=body.into,
                save_profile=body.save_profile,
            )
        except prosopia_service.DraftNotFound as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except draft_lock.DraftOpenElsewhere:
            raise                              # a 409 (app handler), not "could not read"
        except orcid_service.ImportAlreadyRunning as exc:
            if exc.slug is None:
                # The run is a researcher import (no draft to hand back): the
                # wizard used to get an empty draft slug and lose its picks.
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="This researcher's papers are still being imported. Try again when that finishes.",
                ) from exc
            # Not an error: the user asked for an import that is already
            # running, so hand back the run they can poll instead of starting
            # a duplicate. Same response shape, so the client polls as usual.
            log.info("orcid.import_already_running",
                     user_id=int(user["id"]), draft_slug=exc.slug, run_id=exc.run_id)
            return ProsopiaImportStart(draft_slug=exc.slug, run_id=exc.run_id,
                                       already_running=True)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc),
            ) from exc
        except orcid_service.WorksNotFound as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=str(exc),
            ) from exc
        except OpenAlexUnavailable:
            # A 503 with the pause (app handler).
            raise
        except Exception as exc:  # noqa: BLE001 — OpenAlex could not be read
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"could not read works for ORCID '{body.orcid}' from OpenAlex: {public_error(exc)}",
            ) from exc

        return launch_import(request, db, settings, plan, user_id=int(user["id"]),
                             tier=TIER_ORCID, openalex_client=openalex_client)


@router.get("/prosopia/works", response_model=ProsopiaWorksResponse)
def prosopia_works(
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    ref: str = Query(..., description="Profile slug, profile URL or ORCID"),
    base_url: str | None = Query(default=None),
    prosopia_client: Annotated[object | None, Depends(get_prosopia_client)] = None,
    openalex_client: Annotated[object | None, Depends(get_import_openalex_client)] = None,
) -> ProsopiaWorksResponse:
    """The papers on a Prosopia profile, for the user to pick from.

    Read-only counterpart of the kick-off: same ref forms, same 400 /
    404 / 502, nothing created. Declared before ``/prosopia/{run_id}``
    so "works" is not parsed as a run id. Each paper's OpenAlex id is the
    one OpenAlex has today (FUNCTIONAL_SPEC M.4 rule 6).
    """
    from ...openalex_client import OpenAlexClient
    from ...secret_text import MESSAGE as SECRET_MESSAGE, looks_like_secret
    from ..services import prosopia as prosopia_service

    # A key pasted here is not looked up nor echoed back (RD).
    if looks_like_secret(ref) or looks_like_secret(base_url):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=SECRET_MESSAGE)
    try:
        listing = prosopia_service.list_works(
            ref, base_url=base_url or settings.RADAR_PROSOPIA_BASE_URL,
            prosopia_client=prosopia_client,
            openalex_client=openalex_client or OpenAlexClient(mailto=_users_repo.mailto_from_row(user, settings.RADAR_DEFAULT_MAILTO)),
        )
    except prosopia_service.ProsopiaError as exc:
        raise prosopia_http_error(exc, ref) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return ProsopiaWorksResponse(**listing, saved_profile=_saved_profile(
        db, user, "prosopia", listing["slug"], listing.get("orcid")))


def _saved_profile(conn: sqlite3.Connection, user: sqlite3.Row, source: str, key: str,
                   orcid: str | None) -> dict | None:
    """The researcher profile the user already has for this person, for
    the picker's "add to <name>'s researcher profile" (FUNCTIONAL_SPEC M.2a)."""
    from ..services import researchers as researchers_service

    row = researchers_service.saved_person(conn, user_id=int(user["id"]), source=source, key=key, orcid=orcid)
    return None if row is None else {"id": int(row["id"]), "name": row["name"] or key}


@router.get("/prosopia/{run_id}", response_model=ProsopiaImportStatus)
def import_prosopia_status(
    run_id: int,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> ProsopiaImportStatus:
    """Progress and result for one import run.

    ``result`` stays null until the job succeeded — ``finished_at`` set,
    ``error`` null, ``result_json`` parsed. A failed job returns the run
    row with ``error`` populated, which is where the caller reads what
    went wrong.
    """
    from ...db.repos import gather_runs as gather_runs_repo
    from ...db.repos import profiles as profiles_repo

    row = gather_runs_repo.get(db, run_id)
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"import run {run_id} not found",
        )
    # Runs are addressed by a bare id, so ownership has to be checked
    # against the profile rather than assumed from the URL. A researcher
    # import has no profile; its run carries the user directly.
    if row["profile_id"] is not None:
        profile = profiles_repo.get(db, int(row["profile_id"]))
        owner = int(profile["user_id"]) if profile is not None else None
    else:
        owner = int(row["user_id"]) if row["user_id"] is not None else None
    if owner != int(user["id"]):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"import run {run_id} not found",
        )

    run = GatherRun(
        id=int(row["id"]),
        profile_id=int(row["profile_id"]) if row["profile_id"] is not None else None,
        researcher_id=int(row["researcher_id"]) if row["researcher_id"] is not None else None,
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        since_date=row["since_date"],
        filter_string=row["filter_string"],
        tier_used=row["tier_used"],
        n_fetched=row["n_fetched"],
        n_new=row["n_new"],
        n_redup=row["n_redup"],
        api_calls=row["api_calls"],
        error=row["error"],
        current_step=row["current_step"],
        n_processed=row["n_processed"],
        n_total=row["n_total"],
        last_message=row["last_message"],
        progress_updated_at=row["progress_updated_at"],
    )

    result: ProsopiaImportResult | None = None
    if row["finished_at"] and not row["error"] and row["result_json"]:
        try:
            result = ProsopiaImportResult.model_validate(
                json.loads(row["result_json"]),
            )
        except (ValueError, TypeError):
            # A malformed result_json must not 500 the poll endpoint:
            # the run row still tells the caller the job finished, and
            # result=None renders as "no result" rather than spinning.
            result = None

    return ProsopiaImportStatus(run=run, result=result)
