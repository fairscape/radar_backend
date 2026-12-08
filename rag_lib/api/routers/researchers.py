"""Researcher routes — stored people and interests built from them.

  ``POST   /api/researchers/import``          read a Prosopia profile or an
                                              ORCID, write the person, and
                                              import their papers in the
                                              background (``run_id``).
  ``GET    /api/researchers``                 the user's stored people.
  ``GET    /api/researchers/{id}``            one person with papers,
                                              metadata and the interests
                                              built from them.
  ``DELETE /api/researchers/{id}``            forget the person (papers and
                                              interests stay).
  ``PATCH  /api/researchers/{id}``            mark the person as the user
                                              themself or as followed.
  ``PUT    /api/researchers/order``           the order the user arranged
                                              the list in.
  ``POST   /api/researchers/{id}/interests``  a draft seeded with the
                                              chosen papers, synchronously —
                                              they are already embedded.

The import job, its progress row and its status route are the ones
``routers/prosopia.py`` already runs for the wizard; only the target
differs. The client seams (``get_prosopia_client`` /
``get_import_openalex_client``) are shared for the same reason, so a
test that overrides them for the wizard's import covers this one too.
"""

from __future__ import annotations

import sqlite3
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status

from ...openalex_status import OpenAlexUnavailable
from ...redact import public_error
from ..services.researchers import ResearcherExists

from .. import guest
from ..deps import get_current_user, get_db, get_settings
from ..schemas import (
    Researcher,
    ResearcherDetail,
    ResearcherImportRequest,
    ResearcherImportStart,
    ResearcherInterestRequest,
    ResearcherInterestResponse,
    ResearcherMarkUpdate,
    ResearcherOrderRequest,
    ResearcherSuggestions,
    ResearcherWorks,
)
from ..settings import Settings
from .prosopia import get_import_openalex_client, get_prosopia_client, launch_import, prosopia_http_error

router = APIRouter()


TIER = "researcher_import"


@router.post("/import", response_model=ResearcherImportStart, dependencies=[Depends(guest.limit("import"))])
def import_researcher(
    body: ResearcherImportRequest,
    request: Request,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    prosopia_client: Annotated[object | None, Depends(get_prosopia_client)] = None,
    openalex_client: Annotated[
        object | None, Depends(get_import_openalex_client)
    ] = None,
) -> ResearcherImportStart:
    """Store a person and start importing their papers.

    400 for a bad source, ref or selection; 404 when the source has no
    such person (or none of the selected papers); 502 when the source
    could not be read. The researcher row exists by the time this
    returns, marked as importing until the run finishes.
    """
    from ..services import orcid as orcid_service
    from ..services import prosopia as prosopia_service
    from ..services import researchers as researchers_service

    source = (body.source or "").strip().lower()
    if source not in researchers_service.SOURCES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"source must be one of {', '.join(researchers_service.SOURCES)}",
        )
    from ..services import orcid as orcid_service

    with orcid_service.import_start_lock(int(user["id"])):
        try:
            plan = researchers_service.prepare_researcher_import(
                db,
                settings,
                user_id=int(user["id"]),
                source=source,
                ref=body.ref,
                base_url=body.base_url or settings.RADAR_PROSOPIA_BASE_URL,
                paper_ids=body.paper_ids,
                embedding_model=body.embedding_model,
                prosopia_client=prosopia_client,
                openalex_client=openalex_client,
                refresh_of=body.researcher_id,
            )
        except researchers_service.ResearcherNotFound as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except researchers_service.ResearcherImportRunning as exc:
            # Already importing this person: the run to watch, not a second one.
            return ResearcherImportStart(researcher_id=exc.researcher_id, run_id=exc.run_id, already_running=True)
        except (prosopia_service.PapersNotFound, orcid_service.WorksNotFound) as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except prosopia_service.ProsopiaError as exc:
            raise prosopia_http_error(exc, body.ref) from exc
        except orcid_service.OrcidNotFound as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except (OpenAlexUnavailable, ResearcherExists):
            # A 503 with the pause, a 409 with the researcher (app handlers).
            raise
        except Exception as exc:  # noqa: BLE001 — OpenAlex could not be read
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"could not read works for '{body.ref}': {public_error(exc)}",
            ) from exc

        start = launch_import(
            request, db, settings, plan, user_id=int(user["id"]),
            tier=TIER, openalex_client=openalex_client,
        )
    assert plan.researcher_id is not None
    return ResearcherImportStart(researcher_id=plan.researcher_id, run_id=start.run_id)


@router.get("", response_model=list[Researcher])
def list_researchers(
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> list[Researcher]:
    from ..services import researchers as researchers_service

    return researchers_service.list_researchers(db, int(user["id"]))


@router.put("/order", response_model=list[Researcher])
def reorder_researchers(
    body: ResearcherOrderRequest,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> list[Researcher]:
    """Store the order the user dragged the list into. ``ids`` must name
    each of their researchers exactly once (400 otherwise); the list comes
    back in that order."""
    from ..services import researchers as researchers_service

    try:
        return researchers_service.reorder(db, int(user["id"]), body.ids)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.patch("/{researcher_id}", response_model=Researcher)
def mark_researcher(
    researcher_id: int,
    body: ResearcherMarkUpdate,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> Researcher:
    """Mark the person as the user themself (``self``), as someone they
    follow (``followed``), or clear the mark (null). A marked researcher
    moves to the top of their group in the list."""
    from ..services import researchers as researchers_service

    try:
        return researchers_service.set_mark(db, int(user["id"]), researcher_id, body.mark)
    except researchers_service.ResearcherNotFound as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("/{researcher_id}", response_model=ResearcherDetail)
def get_researcher(
    researcher_id: int,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> ResearcherDetail:
    from ..services import researchers as researchers_service

    try:
        return researchers_service.get_researcher(db, int(user["id"]), researcher_id)
    except researchers_service.ResearcherNotFound as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/{researcher_id}/works", response_model=ResearcherWorks)
def researcher_works(
    researcher_id: int,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    prosopia_client: Annotated[object | None, Depends(get_prosopia_client)] = None,
    openalex_client: Annotated[
        object | None, Depends(get_import_openalex_client)
    ] = None,
) -> ResearcherWorks:
    """The researcher's source read again, with the works already saved
    marked (``saved_ids``): what "check for new papers" offers. No paper is
    written; a Prosopia profile's fields are stored as the source has them
    now (O.2 F4). 404 for another user's or an unknown researcher, or an
    ORCID with no record; 502 when the source could not be read."""
    from ..services import orcid as orcid_service
    from ..services import prosopia as prosopia_service
    from ..services import researchers as researchers_service

    try:
        return ResearcherWorks(**researchers_service.works_for_refresh(
            db, settings, user_id=int(user["id"]), researcher_id=researcher_id,
            prosopia_client=prosopia_client, openalex_client=openalex_client,
        ))
    except (researchers_service.ResearcherNotFound, orcid_service.OrcidNotFound) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except prosopia_service.ProsopiaError as exc:
        raise prosopia_http_error(exc, "") from exc
    except OverflowError as exc:   # an id SQLite cannot hold: no such researcher, not a source failure
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"researcher {researcher_id} not found") from exc
    except (OpenAlexUnavailable, ResearcherExists):
        # A 503 with the pause, a 409 with the researcher (app handlers).
        raise
    except Exception as exc:  # noqa: BLE001 — the source could not be read
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"could not read the source for this researcher: {public_error(exc)}",
        ) from exc


@router.get("/{researcher_id}/suggestions", response_model=ResearcherSuggestions)
def suggest_interests(
    researcher_id: int,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ResearcherSuggestions:
    """Two or three interests worth building from this researcher's papers.

    A read over the embeddings the import already stored: nothing is
    embedded or fetched. See ``services.suggestions`` for how the
    groups are chosen; the wizard's coherence check is where an
    accepted suggestion gets validated.
    """
    from ..services import researchers as researchers_service
    from ..services import suggestions as suggestions_service

    try:
        researchers_service.get_researcher_row(db, int(user["id"]), researcher_id)
    except researchers_service.ResearcherNotFound as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    result = suggestions_service.suggest_interests(
        db, researcher_id=researcher_id,
        embedding_model=settings.RADAR_DEFAULT_EMBEDDING_MODEL,
    )
    return ResearcherSuggestions(researcher_id=researcher_id, **result)


@router.delete("/{researcher_id}")
def delete_researcher(
    researcher_id: int,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> dict:
    from ..services import researchers as researchers_service

    try:
        researchers_service.delete_researcher(db, int(user["id"]), researcher_id)
    except researchers_service.ResearcherNotFound as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except researchers_service.ResearcherImportRunning as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This researcher's papers are still being imported. Forget them once that finishes.",
        ) from exc
    return {"ok": True}


@router.post("/{researcher_id}/interests", response_model=ResearcherInterestResponse)
def create_interest(
    researcher_id: int,
    body: ResearcherInterestRequest,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ResearcherInterestResponse:
    """A new draft interest seeded with this researcher's papers.

    Synchronous: the papers were embedded when the researcher was
    imported, so this is a draft row plus the seed links. The wizard
    resumes it at the coherence check.
    """
    from ..services import researchers as researchers_service

    try:
        draft, n = researchers_service.create_interest(
            db,
            settings,
            user_id=int(user["id"]),
            researcher_id=researcher_id,
            name=body.name,
            openalex_ids=body.openalex_ids,
            embedding_model=body.embedding_model,
        )
    except researchers_service.ResearcherNotFound as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except researchers_service.ResearcherImportRunning as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This researcher's papers are still being imported. Build the interest once that finishes.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return ResearcherInterestResponse(draft=draft, n_seeds=n)
