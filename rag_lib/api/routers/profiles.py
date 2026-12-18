"""Profiles routes.

Phase 5 shipped the read paths (list / get / detail). Phase 11 added
the wizard-draft write paths (``/draft/...`` + commit on ``POST /``).
Every endpoint depends on ``get_current_user`` so Phase 12's auth swap
is a single-dep change.
"""

from __future__ import annotations

import sqlite3
import threading
from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from datetime import datetime, timezone

from .. import draft_lock
from .. import guest
from ..deps import get_current_user, get_db, get_scheduler, get_settings
from ..schemas import (
    FeedSeedChoice,
    SavedPaper,
    LlmTopicsResult,
    SeedUmlsStatus,
    CommitDraftRequest,
    Draft,
    DraftCoherence,
    DraftCreateRequest,
    DraftSummary,
    EditCopy,
    EditCopyState,
    EditTab,
    DraftDryRun,
    DraftDryRunRequest,
    DraftDryRunStart,
    DraftSeedsRequest,
    DraftSeedsResponse,
    DraftDryRunStatus,
    DryRunResponse,
    FeedbackEventOut,
    GatherNowResponse,
    GatherRun,
    Profile,
    ProfileDetail,
    SavedDraft,
    ScanTopics,
    ProfileThresholdUpdate,
    RerankerCandidate,
    RerankerComparisonResponse,
    RefitResponse,
    Schedule,
    ScheduleUpdate,
    InterestTerms,
    InterestTermsGenerate,
    InterestTermsUpdate,
    Topic,
    ProfileResearcherTopics,
    ResearcherTopicsUpdate,
    NotInterestChoiceUpdate,
    TopicSelection,
    YearRange,
    TopicYield,
    TopicYieldResponse,
    WizardOption,
    WizardOptions,
)
from ..mappers import topic_filters_to_topics
from ..services import edit_copy as edit_copy_service
from ..services import profiles as profiles_service
from ..services import wizard as wizard_service
from ..settings import Settings

log = structlog.get_logger("rag_lib.api.routers.profiles")
from ... import openalex_status
from ...redact import public_error

def _guard_draft_writes(
    request: Request,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> None:
    """Every route here that changes a draft named in its path, refused
    from any tab but the one that has it open (draft_lock, W.L). Reads
    pass. The save (``POST ""``, slug in the body) checks itself."""
    if request.method in ("GET", "HEAD", "OPTIONS"):
        return
    key = request.path_params.get("slug") or request.path_params.get("key")
    draft_lock.check_slug(db, int(user["id"]), key)


router = APIRouter(dependencies=[Depends(_guard_draft_writes)])


def get_wizard_gatherer():
    """Dry-run gatherer dependency.

    Returns ``None`` by default so the wizard service falls back to a
    real ``OpenAlexGatherer``. Tests override this in
    ``app.dependency_overrides`` to inject a FixtureGatherer.
    """
    return None


# ---------------------------------------------------------------------------
# Phase 11 — wizard draft endpoints. Declared before ``/{key}`` so the
# ``/draft`` and ``/wizard`` prefixes aren't shadowed by the slug-route
# catch-all.
# ---------------------------------------------------------------------------


# Human-readable copy for the wizard dropdowns. Keys must match the
# registry keys; missing keys render with the bare key as the label so
# plugin-registered embedders/selectors still appear in the dropdown
# without code changes here.
_EMBEDDER_LABELS: dict[str, tuple[str, str]] = {
    "specter2": (
        "SPECTER2 (proximity)",
        "Scientific paper embeddings with the proximity adapter. Recommended.",
    ),
    "placeholder-v1": (
        "Placeholder (hash-only)",
        "Deterministic hash-seeded vectors. For tests / offline runs only.",
    ),
}

_SELECTOR_LABELS: dict[str, tuple[str, str]] = {
    "centroid": (
        "Centroid",
        "Cosine similarity to the seed mean vector. Lightweight default.",
    ),
    "max_seed": (
        "Max-seed similarity",
        "Score against the closest matching seed. Better when seeds are multimodal.",
    ),
}


def _wizard_options(default_embedder: str, default_selector: str) -> WizardOptions:
    from ...embedders import EMBEDDERS
    from ...selectors import SELECTORS

    def _row(key: str, labels: dict[str, tuple[str, str]], default_key: str) -> WizardOption:
        label, desc = labels.get(key, (key, ""))
        return WizardOption(
            key=key, label=label, description=desc, default=(key == default_key),
        )

    embedders = [_row(k, _EMBEDDER_LABELS, default_embedder) for k in sorted(EMBEDDERS)]
    selectors = [_row(k, _SELECTOR_LABELS, default_selector) for k in sorted(SELECTORS)]
    # Belt-and-braces: if the configured default isn't actually
    # registered (operator typo in .env), no row will carry default=True.
    # Fall back to flagging the first row so the UI still has a
    # selectable default.
    if embedders and not any(e.default for e in embedders):
        embedders[0] = embedders[0].model_copy(update={"default": True})
    if selectors and not any(s.default for s in selectors):
        selectors[0] = selectors[0].model_copy(update={"default": True})
    return WizardOptions(embedders=embedders, selectors=selectors)


@router.get("/wizard/options", response_model=WizardOptions)
def get_wizard_options(
    settings: Annotated[Settings, Depends(get_settings)],
) -> WizardOptions:
    """List registered embedders + selectors with the current defaults.

    The wizard's name step renders these in two dropdowns; pre-selecting
    the row with ``default: true`` matches what the create-draft endpoint
    would pick when ``embedding_model`` / ``selector`` are omitted.
    """
    return _wizard_options(
        default_embedder=settings.RADAR_DEFAULT_EMBEDDING_MODEL,
        default_selector=settings.RADAR_DEFAULT_SELECTOR,
    )


@router.get("/drafts", response_model=list[DraftSummary])
def list_drafts(
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> list[DraftSummary]:
    """The current user's unfinished drafts, newest first.

    Declared before ``/{key}`` so the literal path wins -- FastAPI matches
    in declaration order, and ``/{key}`` would otherwise swallow this as a
    profile named "drafts".

    The wizard calls this on entry when it has no local draft, so one left
    in another browser, or after site data was cleared, can be resumed or
    discarded instead of accumulating invisibly.
    """
    from rag_lib.db.repos import profiles as profiles_repo

    rows = profiles_repo.list_drafts_for_user(db, int(user["id"]))
    return [
        DraftSummary(
            slug=r["slug"], name=r["name"],
            created_at=r["created_at"], updated_at=r["updated_at"],
            n_seeds=int(r["n_seeds"] or 0),
            orcid=r["orcid"],
            researcher_name=r["researcher_name"],
            researcher_source=r["researcher_source"],
            phase=r["phase"],
            import_run_id=(int(r["import_run_id"])
                           if r["import_run_id"] is not None else None),
            # Built by the query all along and never passed on: a failed
            # import resumed with no word of why.
            import_error=r["import_error"],
        )
        for r in rows
    ]


@router.post("/drafts/discard-edits")
def discard_left_edits(
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
    body: EditTab | None = None,
) -> dict:
    """Discard this tab's own Edit interest copies left unsaved (closed or
    reloaded without leaving). The site calls this when it opens anywhere
    but an edit page. Another tab's copy stays, heard from or not: that tab
    may come back and carry on (FUNCTIONAL_SPEC E.7 R5, user 2026-11-05)."""
    tab = body.tab if body else ""
    return {"discarded": len(edit_copy_service.discard_leftovers(db, int(user["id"]), tab))}


@router.post("/draft/{slug}/edit-alive")
def edit_alive(
    slug: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
    body: EditTab | None = None,
) -> dict:
    """The edit page of copy ``slug`` is still open (every 30 s): it keeps
    the interest for this tab. 404 when the copy is gone, 409 when it is
    another tab's."""
    try:
        edit_copy_service.alive(db, user_id=int(user["id"]), slug=slug, tab=body.tab if body else "")
    except edit_copy_service.BeingEdited as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return {"ok": True}


@router.post("/draft/{slug}/hold")
def hold_draft(
    slug: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> dict:
    """The wizard opens draft ``slug`` in this tab, or says (every 30 s) it
    is still there: the tab holds it (draft_lock, W.L). 409 with
    ``openElsewhere`` while another tab holds it; 404 when it is no longer
    a draft (saved as an interest, or deleted, elsewhere)."""
    try:
        draft_lock.hold(db, user_id=int(user["id"]), slug=slug)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return {"ok": True}


@router.post("/draft/{slug}/release")
def release_draft(
    slug: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> dict:
    """The wizard leaves draft ``slug`` (another page, the tab closed): it
    is free at once; the draft stays. 404 when it is no longer a draft."""
    try:
        draft_lock.release(db, user_id=int(user["id"]), slug=slug)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return {"ok": True}


@router.post("/draft/{slug}/discard-edit")
def discard_edit_on_close(
    slug: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> dict:
    """``DELETE /draft/{slug}`` for a copy, as a POST: what the edit page
    sends as its tab closes (``navigator.sendBeacon`` only posts), so the
    interest is free at once rather than in 2 minutes."""
    try:
        edit_copy_service.discard_copy(db, user_id=int(user["id"]), slug=slug)
    except wizard_service.ImportInProgress as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT,
                            detail="an import is still adding seeds; leave once it has finished") from exc
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return {"ok": True}


@router.get("/draft/{slug}/edit-state", response_model=EditCopyState)
def edit_state(
    slug: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> EditCopyState:
    """Whether the copy ``slug`` differs from the interest it copies."""
    try:
        return EditCopyState(changed=edit_copy_service.changed(db, user_id=int(user["id"]), slug=slug))
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/draft/{slug}/feed-papers", response_model=list[FeedSeedChoice])
def feed_papers(
    slug: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
    q: str = Query(default="", max_length=200),
    limit: int = Query(default=100, ge=1, le=100),
) -> list[FeedSeedChoice]:
    """The feed papers of the interest the Edit interest copy ``slug``
    edits, for adding as seeds (FUNCTIONAL_SPEC E.11): saved ones first,
    then by score; ``q`` searches the titles. 404 for anything but one of
    the user's open copies. Adding them is ``POST /{slug}/seeds`` with
    ``source: "feed"``."""
    try:
        rows = edit_copy_service.feed_seed_choices(db, user_id=int(user["id"]), slug=slug, query=q, limit=limit)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return [FeedSeedChoice(id=r["openalex_id"], title=r["title"] or "", year=r["year"], venue=r["venue"],
                           doi=r["doi"], saved=r["saved_at"] is not None, score=_shown_score(r["score"])) for r in rows]


@router.post("/draft/{slug}/save-edit", response_model=Profile)
def save_edit(
    slug: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> Profile:
    """Save changes: the copy ``slug`` is written onto the interest it
    copies and deleted. No scan, no rescore (FUNCTIONAL_SPEC E.4 Q5).
    409 while an import fills the copy, a scan of the interest runs, or no
    topic would be on; 400 with no seed that can be placed."""
    uid = int(user["id"])
    try:
        key = edit_copy_service.save_copy(db, user_id=uid, slug=slug)
    except wizard_service.ImportInProgress as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT,
                            detail="an import is still adding seeds; save once it has finished") from exc
    except (wizard_service.ScanRunning, wizard_service.NoTopicOn) as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    saved = profiles_service.get_profile(db, uid, key)
    if saved is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"profile '{key}' not found")
    return saved


@router.post("/draft", response_model=Draft)
def create_draft(
    body: DraftCreateRequest,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> Draft:
    if not body.name.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="profile name must be non-empty",
        )
    embedding_model = body.embedding_model or settings.RADAR_DEFAULT_EMBEDDING_MODEL
    selector_name = body.selector or settings.RADAR_DEFAULT_SELECTOR
    try:
        result = wizard_service.create_draft(
            db,
            user_id=int(user["id"]),
            name=body.name.strip(),
            embedding_model=embedding_model,
            selector=selector_name,
        )
    except ValueError as e:
        # Unknown embedder/selector key — surfaces the registry error so
        # the partner team's CI sees exactly which key is missing.
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    return Draft(**result)


@router.post("/draft/{slug}/coherence", response_model=DraftCoherence)
def draft_coherence(
    slug: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> DraftCoherence:
    try:
        wizard_service._require_draft(db, int(user["id"]), slug)   # drafts only, as dry-run
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    try:
        return wizard_service.compute_draft_coherence(
            db, user_id=int(user["id"]), slug=slug,
        )
    except wizard_service.ImportInProgress as exc:
        # 409, not an empty coherence result: the caller must poll the
        # import rather than treat this draft as one with no seeds.
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"an import is still filling draft '{exc.slug}'",
        ) from exc
    except LookupError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc),
        ) from exc


def _seed_umls_status(db, settings, profile_id: int):
    from rag_lib.api.services.vault import seed_umls_status
    from rag_lib.db.repos import profiles as profiles_repo
    from rag_lib.scheduler.jobs import SEED_UMLS_RUNNING

    ids = profiles_repo.list_seed_openalex_ids(db, profile_id)
    merge = wizard_service.umls_topics_state(profile_id)
    return SeedUmlsStatus(**seed_umls_status(db, settings, ids), running=profile_id in SEED_UMLS_RUNNING,
                          topics_available=merge["available"], topics_reason=merge["reason"],
                          topics_n=merge["n"])


@router.get("/{key}/umls", response_model=SeedUmlsStatus)
def seed_umls(
    key: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> SeedUmlsStatus:
    """How far UMLS extraction is over a draft's (or interest's) seeds."""
    return _seed_umls_status(db, settings, _resolve_profile_id(db, int(user["id"]), key))


@router.post("/{key}/umls", response_model=SeedUmlsStatus)
def start_seed_umls(
    key: str,
    request: Request,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> SeedUmlsStatus:
    """Extract UMLS for the seeds that have none yet, in the background.

    Wizard step 3 calls this on entry and polls ``GET`` until nothing is
    pending, then builds the topic list. Seeds added after going back to
    step 1 are pending again, and so is a seed whose text changed (the
    papers repo clears its results). Without a scheduler (tests) it runs
    inline.
    """
    from rag_lib.scheduler.jobs import SEED_UMLS_RUNNING, extract_seed_umls_job

    profile_id = _resolve_profile_id(db, int(user["id"]), key)
    # A seed mapped by the earlier topic rules is read again, and is
    # pending until it is: what step 3 waits for before building the list.
    if profile_id not in SEED_UMLS_RUNNING:
        from rag_lib.db.repos import profiles as profiles_repo

        wizard_service.forget_stale_umls_mappings(db, profiles_repo.list_seed_openalex_ids(db, profile_id))
    st = _seed_umls_status(db, settings, profile_id)
    if st.pending == 0 or profile_id in SEED_UMLS_RUNNING:
        return st
    scheduler = getattr(request.app.state, "scheduler", None)
    if scheduler is None:
        extract_seed_umls_job(profile_id, settings)
    else:
        _start_seed_umls(scheduler, profile_id)
    return _seed_umls_status(db, settings, profile_id)


def _start_seed_umls(scheduler, profile_id: int) -> None:
    """Hand the seed extraction to the scheduler, its "running" flag set
    first so the poll sees it before the job starts."""
    from rag_lib.scheduler import runner as scheduler_runner
    from rag_lib.scheduler.jobs import SEED_UMLS_RUNNING, extract_seed_umls_job

    job_id = f"seed-umls:{profile_id}"
    SEED_UMLS_RUNNING.add(profile_id)
    # Dropped unrun, the flag said "running" until the next restart (CR.6).
    scheduler_runner.on_missed(job_id, lambda: SEED_UMLS_RUNNING.discard(profile_id))
    try:
        scheduler.add_job(
            extract_seed_umls_job, trigger="date", run_date=datetime.now(tz=timezone.utc),
            args=[profile_id], id=job_id, replace_existing=True, max_instances=1,
        )
    except Exception:
        scheduler_runner.forget_missed(job_id)
        # Not left set: every later request would have seen "running"
        # for an extraction that never started.
        SEED_UMLS_RUNNING.discard(profile_id)
        raise


@router.get("/draft/{slug}/topics", response_model=list[Topic])
def draft_topics(
    slug: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> list[Topic]:
    try:
        wizard_service._require_draft(db, int(user["id"]), slug)   # drafts only, as dry-run
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    try:
        topic_filters = wizard_service.aggregate_draft_topics(
            db, user_id=int(user["id"]), slug=slug,
        )
    except wizard_service.ImportInProgress as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"an import is still filling draft '{exc.slug}'",
        ) from exc
    except LookupError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc),
        ) from exc
    return topic_filters_to_topics(topic_filters)


@router.post("/draft/{slug}/dry-run", response_model=DraftDryRunStart, dependencies=[Depends(guest.limit("scan"))])
def draft_dry_run(
    slug: str,
    body: DraftDryRunRequest,
    request: Request,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    gatherer: Annotated[object | None, Depends(get_wizard_gatherer)] = None,
) -> DraftDryRunStart:
    """Kick off an async dry-run; returns the run_id to poll.

    The wizard's calibrate step polls
    ``GET /api/profiles/draft/{slug}/dry-run/{run_id}`` for stage +
    progress, then reads ``result`` once ``run.finished_at`` is set.

    When tests inject a fixture gatherer via
    ``app.dependency_overrides[get_wizard_gatherer]``, the dry-run is
    executed inline (synchronously) so the test harness doesn't need
    to drive APScheduler. The response shape is unchanged — the
    fixture run finishes before the response returns and the
    status-poll endpoint returns the cached result on first call.
    """
    from rag_lib import years as years_rules
    from rag_lib.db.repos import gather_runs as gather_runs_repo
    from rag_lib.scheduler.jobs import dry_run_for_draft

    try:
        years_rules.check_range(body.year_from, body.year_to)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    try:
        profile_row = wizard_service._require_draft(db, int(user["id"]), slug)
    except LookupError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc),
        ) from exc
    profile_id = int(profile_row["id"])
    openalex_status.check()   # paused: a 503, no run started (FUNCTIONAL_SPEC F2)
    if gather_runs_repo.has_unfinished_import(db, profile_id):
        # The trial would score against part of the seeds.
        raise HTTPException(status_code=status.HTTP_409_CONFLICT,
                            detail=f"an import is still filling draft '{slug}'")
    if body.selected_topic_ids is not None:
        try:
            wizard_service.save_topics(db, user_id=int(user["id"]), slug=slug,
                                       selected_topic_ids=body.selected_topic_ids)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    # Open the audit row eagerly so we can echo a real run_id even when
    # the inline / test path runs synchronously.
    # Discarded in another tab since it was looked up: 404, not a 500.
    run_id = _open_scan_run(
        db, slug,
        profile_id=profile_id,
        user_id=int(user["id"]),
        tier_used="dry_run",
    )

    if gatherer is not None:
        # Test path: run synchronously with the injected gatherer so
        # tests don't have to coordinate with APScheduler. Errors
        # propagate as 500s — the test harness expects them surfaced
        # rather than buried in the audit row.
        result = wizard_service.dry_run_draft(
            db, settings,
            user_id=int(user["id"]), slug=slug,
            days=body.days, thresholds=body.thresholds,
            year_from=body.year_from, year_to=body.year_to,
            selected_topic_ids=body.selected_topic_ids,
            gatherer=gatherer,
        )
        gather_runs_repo.finish(
            db, run_id,
            n_fetched=len(result.scores),
            n_new=0, n_redup=0,
            tier_used="dry_run",
            result_json=result.model_dump_json(),
        )
        return DraftDryRunStart(ok=True, run_id=run_id)

    # Pull the scheduler off app.state lazily — when the scheduler is
    # disabled (e.g., test runs with RADAR_SCHEDULER_ENABLED=false) we
    # only 503 here on the async path; the inline-with-fixture path
    # above never reaches this branch.
    scheduler = getattr(request.app.state, "scheduler", None)
    if scheduler is None:
        gather_runs_repo.finish(
            db, run_id,
            n_fetched=0, n_new=0, n_redup=0,
            tier_used="dry_run",
            error="scheduler disabled (set RADAR_SCHEDULER_ENABLED=true)",
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="scheduler disabled (set RADAR_SCHEDULER_ENABLED=true)",
        )
    _schedule_run(
        scheduler, db, run_id, "dry_run",
        dry_run_for_draft,
        args=[int(user["id"]), profile_id, slug],
        kwargs={
            "run_id": run_id,
            "days": body.days,
            "thresholds": body.thresholds,
            "year_from": body.year_from,
            "year_to": body.year_to,
            "selected_topic_ids": body.selected_topic_ids,
        },
        id=f"dry-run:{profile_id}:{run_id}",
    )
    return DraftDryRunStart(ok=True, run_id=run_id)


def _schedule_run(scheduler, db: sqlite3.Connection, run_id: int, tier: str, func, *, args, kwargs, id: str) -> None:
    """Hand a run whose row is already open to the scheduler. If it refuses
    (shutting down, executor gone) the row is closed with the error: open,
    it counted as running for up to two hours, 409-ing every "Scan now"
    and keeping the wizard's trial polling until the next restart."""
    from rag_lib.db.repos import gather_runs as gather_runs_repo
    from rag_lib.scheduler import runner as scheduler_runner

    # Dropped unrun (queued past the grace time): the row closes (CR.6).
    scheduler_runner.close_run_if_missed(id, run_id, what="scan")
    try:
        scheduler.add_job(
            func, trigger="date", run_date=datetime.now(tz=timezone.utc),
            args=args, kwargs=kwargs, id=id, replace_existing=False, max_instances=1,
        )
    except Exception as exc:  # noqa: BLE001
        scheduler_runner.forget_missed(id)
        gather_runs_repo.finish(
            db, run_id, n_fetched=0, n_new=0, n_redup=0, tier_used=tier,
            error=f"could not schedule: {type(exc).__name__}: {exc}",
        )
        log.exception("api.schedule_failed", run_id=run_id, tier=tier)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="the background scheduler refused the job; try again in a moment",
        ) from exc


@router.get(
    "/draft/{slug}/dry-run/{run_id}", response_model=DraftDryRunStatus,
)
def draft_dry_run_status(
    slug: str,
    run_id: int,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> DraftDryRunStatus:
    """Status + result for one async dry-run.

    Returns the gather_runs row reshaped as ``GatherRun`` plus a
    ``result`` field populated only when the job succeeded — i.e.
    ``finished_at`` is set, ``error`` is null, and ``result_json``
    parsed cleanly. The wizard polls this until ``run.finished_at``
    flips, then renders ``result``.
    """
    import json
    from rag_lib.db.repos import gather_runs as gather_runs_repo

    try:
        profile_row = wizard_service._require_draft(db, int(user["id"]), slug)
    except LookupError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc),
        ) from exc

    row = gather_runs_repo.get(db, run_id)
    # A researcher import's run has no profile: int(None) was a 500.
    if row is None or row["profile_id"] is None or int(row["profile_id"]) != int(profile_row["id"]):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"dry-run {run_id} not found for draft '{slug}'",
        )

    run = GatherRun(
        id=int(row["id"]),
        profile_id=int(row["profile_id"]),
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

    result: DraftDryRun | None = None
    if row["finished_at"] and not row["error"] and row["result_json"]:
        try:
            result = DraftDryRun.model_validate(json.loads(row["result_json"]))
        except (ValueError, TypeError):
            # A malformed result_json shouldn't 500 the poll endpoint —
            # the run row still tells the frontend the job finished, and
            # surfacing result=None lets the UI render a graceful "no
            # result" path rather than spinning forever.
            result = None

    return DraftDryRunStatus(run=run, result=result)


@router.delete("/draft/{slug}")
def delete_draft(
    slug: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> dict:
    try:
        deleted = wizard_service.delete_draft(
            db, user_id=int(user["id"]), slug=slug,
        )
    except wizard_service.ImportInProgress as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"an import is still filling draft '{exc.slug}'; delete it once that finishes",
        ) from exc
    except wizard_service.SavingInProgress as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"'{exc.slug}' is being saved: its first scan is running. Delete it once that finishes.",
        ) from exc
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"draft '{slug}' not found for current user",
        )
    return {"ok": True}


# ``:path`` because a seed id is usually https://openalex.org/W…: the client
# percent-encodes the slashes, the server decodes them before routing, and a
# plain ``{openalex_id}`` segment then never matched -- every OpenAlex-
# resolved seed (99 of 100 on 2026-10-01) answered 404 "Not Found" and could
# not be removed. New clients use DELETE /{key}/seeds?openalex_id=, which
# keeps the id out of the path altogether.
@router.delete("/draft/{slug}/seeds/{openalex_id:path}")
def remove_draft_seed(
    slug: str,
    openalex_id: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> dict:
    try:
        removed = wizard_service.remove_draft_seed(
            db, user_id=int(user["id"]), slug=slug, openalex_id=openalex_id,
        )
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    if not removed:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"'{openalex_id}' is not a seed of draft '{slug}'",
        )
    return {"ok": True}


@router.post("/draft/{slug}/seeds", response_model=DraftSeedsResponse)
def add_draft_seeds(
    slug: str,
    body: DraftSeedsRequest,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> DraftSeedsResponse:
    """Attach papers the user already has as seeds of a draft.

    The upload route attaches a PDF as it lands; this is the equivalent
    for papers that are already in the vault — uploaded earlier, or
    imported with a researcher. Nothing is embedded here. Ids the user
    does not own come back in ``rejected``.
    """
    from ..services import researchers as researchers_service

    try:
        # A new interest's draft only, as the wizard's other routes; a saved
        # interest or an Edit interest copy is a 404 here (spec E).
        wizard_service._require_draft(db, int(user["id"]), slug)
        attached, rejected, rescored = researchers_service.attach_seeds(
            db, user_id=int(user["id"]), slug=slug, openalex_ids=body.openalex_ids,
            source=body.source, researcher_id=body.researcher_id,
        )
    except wizard_service.ImportInProgress as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"an import is still filling draft '{exc.slug}'",
        ) from exc
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return DraftSeedsResponse(attached=attached, rejected=rejected, rescored=rescored)


@router.post("/{key}/edit", response_model=EditCopy)
def open_edit(
    key: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
    body: EditTab | None = None,
) -> EditCopy:
    """Open Edit interest on saved interest ``key`` in tab ``body.tab``: a
    copy every step changes, saved with ``POST /draft/{slug}/save-edit``
    or discarded with ``DELETE /draft/{slug}`` (FUNCTIONAL_SPEC E). This
    tab's own copies go first. 404 for no saved interest ``key``; 409 while
    another tab edits it (first come first served, E.7 R5), or an import
    still fills a copy of it; 409 with ``unsavedElsewhere`` when another
    tab left a copy unheard for 2 minutes, until the page sends
    ``discard_unsaved`` (the user confirmed dropping its changes)."""
    try:
        copy = edit_copy_service.open_copy(db, user_id=int(user["id"]), slug=key, tab=body.tab if body else "",
                                           discard_unsaved=bool(body and body.discard_unsaved))
    except edit_copy_service.UnsavedElsewhere as exc:
        # The page asks before discarding them, and sends discard_unsaved.
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=status.HTTP_409_CONFLICT,
                            content={"detail": str(exc), "unsavedElsewhere": True})
    except edit_copy_service.BeingEdited as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ValueError as exc:       # the copy kept being taken meanwhile: a moment later works
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"{exc}; try again") from exc
    except wizard_service.ImportInProgress as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT,
                            detail="an import into an earlier edit of this interest is still running; "
                                   "open it again once that finishes") from exc
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return EditCopy(slug=copy["slug"], editOf=key)


@router.post("/{key}/seeds", response_model=DraftSeedsResponse)
def add_seeds(
    key: str,
    body: DraftSeedsRequest,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> DraftSeedsResponse:
    """Attach papers the user already has as seeds of a draft or a live interest.

    Same contract as ``POST /draft/{slug}/seeds``, for any of the user's
    interests. Papers without a vector are embedded; a live interest is
    re-fitted so its next scan scores against these seeds.
    """
    _editable(db, int(user["id"]), key)
    from ..services import researchers as researchers_service

    try:
        attached, rejected, rescored = researchers_service.attach_seeds(
            db, user_id=int(user["id"]), slug=key, openalex_ids=body.openalex_ids,
            source=body.source, researcher_id=body.researcher_id,
        )
    except wizard_service.ImportInProgress as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"an import is still filling draft '{exc.slug}'",
        ) from exc
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return DraftSeedsResponse(attached=attached, rejected=rejected, rescored=rescored)


@router.delete("/{key}/seeds")
def remove_seed(
    key: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
    openalex_id: str = Query(..., min_length=1),
) -> dict:
    """Remove one seed from a draft: a new interest's, or the copy Edit
    interest changes (a saved interest's own seeds are refused, 409).

    The id is a query parameter, not a path segment: seed ids contain
    slashes. 404 when it is not a seed, 409 when it is a copy's last one.
    Nothing is refitted and no topic is switched (E.8); the next scan refits.
    """
    _editable(db, int(user["id"]), key)
    try:
        removed = wizard_service.remove_seed(
            db, user_id=int(user["id"]), slug=key, openalex_id=openalex_id,
        )
    except wizard_service.ImportInProgress as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"an import is still filling draft '{exc.slug}'",
        ) from exc
    except wizard_service.ScanRunning as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    if not removed:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"'{openalex_id}' is not a seed of '{key}'",
        )
    return {"ok": True}


# One save of a draft at a time, from the running-scan check to its run row
# (CR.11 L7): two saves in the seconds commit_draft fits both opened a run,
# and the second's job, skipped as "another scan was running", deleted the
# first's recommendations.
_save_locks: dict[int, threading.Lock] = {}
_save_locks_guard = threading.Lock()


def _save_lock(profile_id: int) -> threading.Lock:
    with _save_locks_guard:
        return _save_locks.setdefault(profile_id, threading.Lock())


@router.post("", response_model=SavedDraft)
def commit_draft(
    body: CommitDraftRequest,
    request: Request,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> SavedDraft:
    """Save a wizard draft: fit it, run its first scan, and only when that
    succeeds make it a live interest (FUNCTIONAL_SPEC D.2-5, F2.3 Q1).

    The answer comes before the scan has run: the interest, still a draft,
    and ``saveRunId``, the first scan's run to follow (the last 7 days, or
    ``years`` as a backfill). It goes live, with its schedule (default
    daily 04:00 UTC; ``cron`` / ``tz``) and nightly job, in that run's
    successful close. A scan that fails -- OpenAlex unavailable among
    others -- leaves it a draft with nothing from the scan; the run says
    why, and saving again starts over. A save already running is answered
    with its run. Without a scheduler (tests, the CLI) the scan runs here,
    and a failure is the answer: 503 when OpenAlex did not answer, else 502.
    """
    from rag_lib import years as years_rules
    from rag_lib.db.repos import gather_runs as gather_runs_repo
    from rag_lib.db.repos import profiles as profiles_repo
    from rag_lib.scheduler import jobs
    from rag_lib.scheduler.runner import valid_cron

    if body.years is not None:
        try:
            years_rules.check_range(body.years.year_from, body.years.year_to)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    # Before anything is written: a cron that failed once the interest was
    # live answered 500 to a save that had happened.
    if body.cron is not None or body.tz is not None:
        from rag_lib.db.repos.schedules import DEFAULT_CRON, DEFAULT_TZ

        # Either alone is checked, with the default standing in for the
        # other: a tz sent without a cron used to skip the check entirely.
        problem = valid_cron(body.cron or DEFAULT_CRON, body.tz or DEFAULT_TZ)
        if problem is not None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"invalid schedule (cron={body.cron!r}, tz={body.tz!r}): {problem}",
            )
    uid = int(user["id"])
    # OpenAlex paused: nothing is fitted or started (FUNCTIONAL_SPEC F2), a 503.
    from rag_lib import coldstart
    if not coldstart.enabled():        # cold-start mode does not ask OpenAlex to save
        openalex_status.check()

    def answer(run_id: int | None) -> SavedDraft:
        profile = profiles_service.get_profile(db, uid, body.slug)
        if profile is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"draft '{body.slug}' not found")
        return SavedDraft(**profile.model_dump(), saveRunId=run_id)

    row = profiles_repo.get_by_slug(db, uid, body.slug)
    if row is None or not wizard_service.is_new_draft(row):
        # A live interest is not a draft to save (the wizard then reads it
        # and says it was saved in another tab); an Edit interest copy is
        # saved with save-edit (spec E).
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"draft '{body.slug}' not found")
    draft_lock.check(db, row)          # the slug is in the body: the router's guard does not see it
    profile_id = int(row["id"])
    lock = _save_lock(profile_id)
    if not lock.acquire(blocking=False):
        # Another save of this draft is fitting it right now.
        raise HTTPException(status_code=status.HTTP_409_CONFLICT,
                            detail=f"'{body.slug}' is being saved in another tab.")
    try:
        running = gather_runs_repo.running_scan(db, profile_id)
        if running is not None:
            return answer(int(running["id"]))            # a save of it is running: follow that one
        try:
            done = wizard_service.commit_draft(
                db, user_id=uid, slug=body.slug, threshold=body.threshold,
                selected_topic_ids=body.selected_topic_ids,
            )
        except wizard_service.ImportInProgress as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"an import is still filling draft '{exc.slug}'; save once it has finished",
            ) from exc
        except LookupError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except ValueError as exc:   # no topic left on
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        if done.get("already_live"):
            return answer(None)
        years = (body.years.year_from, body.years.year_to) if body.years is not None else None
        profiles_repo.update_year_range(db, profile_id, *(years or (None, None)))
        since = None
        if years is not None:
            since = f"{years_rules.fetch_span(*years)[0]}-01-01"
        run_id = _open_scan_run(db, body.slug, profile_id=profile_id, user_id=uid, since_date=since,
                                tier_used="backfill" if years else "first_scan")
    finally:
        lock.release()

    # Not Depends(get_scheduler): that 503s when the scheduler is off, and a
    # save works either way (below, without one).
    scheduler = getattr(request.app.state, "scheduler", None)

    def register() -> None:
        from rag_lib.db import connect
        from rag_lib.db.repos import schedules as schedules_repo
        from rag_lib.scheduler import runner

        conn = connect(settings.RADAR_DB_PATH)
        try:
            sched = schedules_repo.get(conn, profile_id)
        finally:
            conn.close()
        if sched is not None and sched["enabled"]:
            runner.register_gather_job(scheduler, user_id=uid, profile_id=profile_id,
                                       cron=sched["cron"], tz=sched["tz"], slug=body.slug)

    kwargs = {"run_id": run_id, "days": 7, "years": years, "cron": body.cron, "tz": body.tz,
              "register": register if scheduler is not None else None}
    if scheduler is None:
        jobs.save_draft(uid, profile_id, settings=settings, **kwargs)
        now = profiles_repo.get(db, profile_id)
        if now is not None and now["is_draft"]:
            run = gather_runs_repo.get(db, run_id)
            error = (run["error"] if run is not None else None) or "The first scan failed."
            # OpenAlex not answering is said in words that end so (run_error).
            unavailable = "Nothing was changed." in error
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE if unavailable else status.HTTP_502_BAD_GATEWAY,
                detail=f"The first scan failed, so the interest was not saved; it is still a draft. {error}",
            )
        return answer(run_id)
    _schedule_run(
        scheduler, db, run_id, "backfill" if years else "first_scan",
        jobs.save_draft, args=[uid, profile_id], kwargs=kwargs, id=f"save:{profile_id}:{run_id}",
    )
    return answer(run_id)


@router.get("", response_model=list[Profile])
def list_profiles(
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> list[Profile]:
    return profiles_service.list_profiles(db, int(user["id"]))


def _found(value):
    """404 for a key that is not one of this user's interests (L11): one
    that does not exist and someone else's read the same, so the answer
    says nothing about other users' keys (FUNCTIONAL_SPEC 2.2)."""
    if value is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No such interest.")
    return value


@router.get("/{key}", response_model=Profile)
def get_profile(
    key: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> Profile:
    return _found(profiles_service.get_profile(db, int(user["id"]), key))


@router.get("/{key}/detail", response_model=ProfileDetail)
def get_profile_detail(
    key: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> ProfileDetail:
    return _found(profiles_service.get_profile_detail(db, int(user["id"]), key))


@router.patch("/{key}", response_model=Profile)
def update_profile(
    key: str,
    body: ProfileThresholdUpdate,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> Profile:
    """Update editable fields on a committed profile.

    Today only ``threshold`` is editable inline from the profile
    detail page; the dry-run histogram lets the user see how the
    chosen θ affects candidate volume before saving.
    """
    _editable(db, int(user["id"]), key)
    from rag_lib import years as years_rules
    from rag_lib.db.repos import profiles as profiles_repo

    if body.threshold is None and body.years is None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="nothing to update")
    if body.years is not None:
        try:
            years_rules.check_range(body.years.year_from, body.years.year_to)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    profile_id = _resolve_profile_id(db, int(user["id"]), key)
    if body.threshold is not None:
        profiles_repo.update_threshold(db, profile_id, float(body.threshold))
    if body.years is not None:
        profiles_repo.update_year_range(db, profile_id, body.years.year_from, body.years.year_to)
    # The threshold and the years decide which stored papers are in the
    # feed, so the pool the feed ranks (and its percentiles) changes with them.
    from rag_lib.scheduler.jobs import rescore_pool
    rescore_pool(db, profile_id)
    updated = profiles_service.get_profile(db, int(user["id"]), key)
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"profile '{key}' not found for current user",
        )
    return updated


@router.delete("/{key}")
def delete_profile(
    key: str,
    request: Request,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> dict:
    """Delete a saved interest. Drafts go through ``DELETE /draft/{slug}``."""
    try:
        profile_id = profiles_service.delete_profile(db, int(user["id"]), key)
    except profiles_service.ProfileBusy as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=("This interest's model is being updated (the night's training or Train now). Delete it once that has "
                    "finished, usually in a few minutes." if exc.why == "training" else
                    "A scan or an import of this interest is still running. Delete it once that has finished."),
        ) from exc
    if profile_id is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"profile '{key}' not found for current user",
        )
    scheduler = getattr(request.app.state, "scheduler", None)
    if scheduler is not None:
        try:
            scheduler.remove_job(f"gather:{profile_id}")
        except Exception:  # noqa: BLE001 — no nightly job was registered
            pass
    return {"ok": True}


# Recompute aliases — let the profile detail page re-run coherence and
# topic aggregation after the user uploads more seeds. Both work for
# drafts AND committed profiles (the wizard service uses
# ``_require_profile`` rather than ``_require_draft``).
@router.post("/{key}/recompute-coherence", response_model=DraftCoherence)
def recompute_coherence(
    key: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> DraftCoherence:
    _editable(db, int(user["id"]), key)
    try:
        return wizard_service.compute_draft_coherence(
            db, user_id=int(user["id"]), slug=key,
        )
    except wizard_service.ImportInProgress as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"an import is still filling draft '{exc.slug}'",
        ) from exc
    except LookupError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc),
        ) from exc


def _terms_view(db: sqlite3.Connection, row: sqlite3.Row, record: dict | None, *, saved: bool = True) -> InterestTerms:
    """The stored record as the API shape, flagged ``stale`` when the seeds moved on."""
    from rag_lib import interest_terms
    from rag_lib.db.repos import profiles as profiles_repo

    if not record:
        return InterestTerms()
    seeds = profiles_repo.list_seed_openalex_ids(db, int(row["id"]))
    fields = {k: v for k, v in record.items() if k in InterestTerms.model_fields and k not in ("stale", "saved")}
    return InterestTerms(**fields, saved=saved, stale=bool(record.get("seed_hash")) and record["seed_hash"] != interest_terms.seed_hash(seeds))


@router.get("/{key}/terms", response_model=InterestTerms)
def get_terms(
    key: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> InterestTerms:
    """The interest's research topics (empty until generated)."""
    from rag_lib import interest_terms
    from rag_lib.db.repos import profiles as profiles_repo

    row = profiles_repo.get_by_slug(db, int(user["id"]), key)
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"profile '{key}' not found")
    return _terms_view(db, row, interest_terms.load(row))


@router.post("/{key}/terms/generate", response_model=InterestTerms)
def generate_terms(
    key: str,
    body: InterestTermsGenerate,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> InterestTerms:
    """Generate the interest's research topics the way Prosopia does, as a preview.

    Nothing is saved: the response (``saved=false``) is shown to the user,
    who keeps it with ``PUT /terms`` or discards it. Saving on generation
    gave no chance to look first, and silently replaced topics the user
    had edited.

    ``api_key`` (optional) is the user's Anthropic key for this call: it is
    handed to the client and dropped -- never stored, logged or returned.
    Runs in this request, not as a scheduled job, so the key never sits in
    a job's arguments. 401 when Anthropic rejects the key, 502 when the LLM
    call fails, 503 when a package the SDK needs is missing.
    """
    from rag_lib import interest_terms
    from rag_lib.db.repos import profiles as profiles_repo

    row = profiles_repo.get_by_slug(db, int(user["id"]), key)
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"profile '{key}' not found")
    api_key = body.api_key.get_secret_value().strip() if body.api_key else None
    try:
        record = interest_terms.generate(db, settings, row, api_key=api_key or None)
    except interest_terms.KeyRejected as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from None
    except interest_terms.LLMFailed as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from None
    except interest_terms.TermsUnavailable as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from None
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from None
    finally:
        api_key = None  # noqa: F841 — dropped as soon as the call returns
    return _terms_view(db, row, record, saved=False)


@router.put("/{key}/terms", response_model=InterestTerms)
def update_terms(
    key: str,
    body: InterestTermsUpdate,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> InterestTerms:
    """Keep a generated preview, or save edits to the stored topics."""
    _editable(db, int(user["id"]), key)
    from rag_lib import interest_terms
    from rag_lib.db.repos import profiles as profiles_repo

    row = profiles_repo.get_by_slug(db, int(user["id"]), key)
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"profile '{key}' not found")
    # Text that looks like an API key is not kept (rag_lib/secret_text.py):
    # refused when new, let through when the record already holds it, so the
    # one stored before the rule can still be deleted for good (RD).
    from rag_lib.secret_text import MESSAGE as SECRET_MESSAGE, looks_like_secret

    stored = interest_terms.load(row) or {}
    had = {t.get("label") for k in ("terms", "removed") for t in (stored.get(k) or []) if isinstance(t, dict)}
    had |= set(stored.get("not_interests") or [])
    sent = [*(t.label for t in body.terms), *(t.label for t in body.removed), *body.not_interests]
    if any(looks_like_secret(x) and x not in had for x in sent):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=SECRET_MESSAGE)
    if body.source:   # a preview being kept: its provenance comes with it
        if body.source not in ("prosopia", "rp-sdk-llm", "rp-sdk-cluster"):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"unknown source '{body.source}'")
        record = {"source": body.source, "model": body.model, "generated_at": body.generated_at,
                  "seed_hash": body.seed_hash, "usage": body.usage}
        record["edited"] = bool(body.edited)
    else:
        record = interest_terms.load(row) or {"source": "manual", "model": None, "generated_at": None, "seed_hash": None}
        record["edited"] = True if body.edited is None else bool(body.edited)
    record["terms"] = [t.model_dump() for t in body.terms if t.label.strip()]
    kept = {t["label"] for t in record["terms"]}
    record["removed"] = [t.model_dump() for t in body.removed if t.label.strip() and t.label not in kept]
    record["not_interests"] = [s for s in body.not_interests if s.strip()]
    interest_terms.save(db, int(row["id"]), record)
    # Research topics are the reranker's queries in terms mode.
    from rag_lib.scheduler.jobs import request_rerank_refresh
    request_rerank_refresh(int(row["id"]))
    return _terms_view(db, row, record)


@router.get("/{key}/topics/preview", response_model=list[Topic])
def preview_topics(
    key: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> list[Topic]:
    """The interest's topics re-aggregated from its seeds, with the current
    on/off states; topics the seeds gained since are off and marked ``new``.
    Writes nothing (``recompute-topics`` writes, and switches new ones on)."""
    try:
        topic_filters, new = wizard_service.preview_topics(db, user_id=int(user["id"]), slug=key)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return topic_filters_to_topics(topic_filters, new)


@router.get("/{key}/scan-topics", response_model=ScanTopics)
def scan_topics(
    key: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> ScanTopics:
    """Whether the topics switched on now, or the seeds, differ from the
    ones the last successful scan searched and scored with: the edit page's
    threshold step then says the recommendations no longer match
    (FUNCTIONAL_SPEC T.2-4, E.2-5)."""
    try:
        got = wizard_service.scan_outdated(db, user_id=int(user["id"]), slug=key)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return ScanTopics(changed=got["topics"] or got["seeds"], **got)


@router.put("/{key}/topics", response_model=list[Topic])
def save_topics(
    key: str,
    body: TopicSelection,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> list[Topic]:
    """Switch the interest's topics: exactly ``selected_topic_ids`` on. 409
    when that would leave none on. A topic switched off takes the papers it
    brought out of the feed (rule B, candidates.TOPIC_ON); one switched on
    is searched from the next scan."""
    _editable(db, int(user["id"]), key)
    try:
        topic_filters = wizard_service.save_topics(
            db, user_id=int(user["id"]), slug=key, selected_topic_ids=body.selected_topic_ids,
        )
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return topic_filters_to_topics(topic_filters)


@router.post("/{key}/llm-topics", response_model=LlmTopicsResult)
def map_llm_topics(
    key: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> LlmTopicsResult:
    """Map the interest's saved LLM research topics to OpenAlex topics and
    add the new ones, switched off, as ``source: llm``. No LLM call: the
    labels are embedded locally. 409 without saved LLM topics or mid-import;
    503 when the topic index or the embedder is unavailable."""
    _editable(db, int(user["id"]), key)
    try:
        out = wizard_service.map_llm_topics(db, settings, user_id=int(user["id"]), slug=key)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except wizard_service.ImportInProgress as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT,
                            detail=f"an import is still filling '{exc.slug}'") from exc
    except wizard_service.NoLlmTopics as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except (OSError, ValueError, RuntimeError) as exc:
        # No topic index, one built with another model, or the embedder down.
        log.warning("profile.llm_topics_unavailable", key=key, error=str(exc))
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail=f"topic mapping is not available right now: {public_error(exc)}") from exc
    return LlmTopicsResult(added=topic_filters_to_topics({"topics": out["added"]}),
                           topics=topic_filters_to_topics(out["topic_filters"]), n_labels=out["n_labels"])


@router.post("/{key}/recompute-topics", response_model=list[Topic])
def recompute_topics(
    key: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> list[Topic]:
    _editable(db, int(user["id"]), key)
    try:
        topic_filters = wizard_service.aggregate_draft_topics(
            db, user_id=int(user["id"]), slug=key,
        )
    except wizard_service.ImportInProgress as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"an import is still filling draft '{exc.slug}'",
        ) from exc
    except LookupError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc),
        ) from exc
    from rag_lib.scheduler.jobs import request_rerank_refresh
    request_rerank_refresh(_resolve_profile_id(db, int(user["id"]), key))
    return topic_filters_to_topics(topic_filters)


@router.get("/{key}/researcher-topics", response_model=ProfileResearcherTopics)
def researcher_topics(
    key: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> ProfileResearcherTopics:
    """The topics the researcher this interest was built from declares on
    their Prosopia profile (wanted and not wanted), and whether they are
    applied to the interest's topic list. ``topics.available`` is False
    for an interest with no researcher, or one whose source lists none."""
    try:
        view = wizard_service.researcher_topics_view(db, user_id=int(user["id"]), slug=key)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return ProfileResearcherTopics(**view)


@router.put("/{key}/researcher-topics", response_model=list[Topic])
def set_researcher_topics(
    key: str,
    body: ResearcherTopicsUpdate,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> list[Topic]:
    """Apply (``enabled``) or drop the researcher's profile topics. Applied:
    the wanted topics join the list switched on, the not-wanted ones are
    switched off; both marked. Dropped: marked topics go back as they were.
    Works on drafts and saved interests; a saved one applies it from the
    next scan. 400 when the interest has no researcher with profile topics,
    409 while an import fills the draft or when applying would leave no
    topic on."""
    _editable(db, int(user["id"]), key)
    try:
        topic_filters = wizard_service.set_researcher_topics(
            db, user_id=int(user["id"]), slug=key, enabled=body.enabled,
        )
    except wizard_service.ImportInProgress as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"an import is still filling draft '{exc.slug}'",
        ) from exc
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except wizard_service.NoTopicOn as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return topic_filters_to_topics(topic_filters)


@router.put("/{key}/researcher-topics/not-interest", response_model=list[Topic])
def set_not_interest_choice(
    key: str,
    body: NotInterestChoiceUpdate,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> list[Topic]:
    """What one topic the researcher's profile does not want does on this
    interest: ``filter`` it out (off wherever the seeds bring it in),
    ``keep`` it as the other sources have it, or ``add`` it as a topic.
    The profile's topics must be applied. Saved straight away, like
    applying them. 400 for a topic the profile does not reject or before
    the profile is applied; 409 as ``PUT /researcher-topics``."""
    _editable(db, int(user["id"]), key)
    try:
        topic_filters = wizard_service.set_not_interest_choice(
            db, user_id=int(user["id"]), slug=key, topic_id=body.topic_id, choice=body.choice,
        )
    except wizard_service.ImportInProgress as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"an import is still filling draft '{exc.slug}'",
        ) from exc
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except wizard_service.NoTopicOn as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return topic_filters_to_topics(topic_filters)


@router.post("/{key}/refit", response_model=RefitResponse)
def refit_profile(
    key: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> RefitResponse:
    """Re-fit the selector for the given profile on its current seeds.

    This used to return a fixed placeholder (``"0.00 s · 0 vecs"``) and fit
    nothing, while the scheduler kept scoring with the centroid fitted at
    commit. It now runs ``wizard.refit_profile``. 404 for an unknown
    profile, 400 for a draft or a profile with no embedded seed.

    The fit reads the interest's seeds and nothing else: saves and
    dismisses in the feed never move the threshold (FUNCTIONAL_SPEC 5.2-1,
    5.2-5; ``?autotune=1`` is gone).
    """
    _editable(db, int(user["id"]), key)
    try:
        fit = wizard_service.refit_profile(db, user_id=int(user["id"]), slug=key)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except wizard_service.ScanRunning as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    cost = f"{fit['elapsed_s']:.2f} s · {fit['n_embedded']} vecs"
    return RefitResponse(ok=True, key=key, cost=cost)


@router.post("/{key}/dry-run", response_model=DryRunResponse, dependencies=[Depends(guest.limit("scan"))])
def dry_run_profile(
    key: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> DryRunResponse:
    """Dry-run the gather + score loop for the profile.

    Phase 5 returns the persisted candidate count so the UI has a
    meaningful number to display. Phase 11 will replace this with a
    real ``radar.dry_run`` invocation.
    """
    profile = profiles_service.get_profile(db, int(user["id"]), key)
    if profile is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"profile '{key}' not found for current user",
        )
    from rag_lib.db.repos import (
        candidates as candidates_repo,
        profiles as profiles_repo,
    )
    row = profiles_repo.get_by_slug(db, int(user["id"]), key)
    if row is None:
        return DryRunResponse(ok=True, key=key, n=0, scores=[])
    profile_id = int(row["id"])
    from rag_lib.api.mappers import floor4
    from rag_lib.api.schemas import DryRunPaper

    scores = candidates_repo.scores_for_profile(db, profile_id)
    papers = [
        DryRunPaper(id=r["openalex_id"], title=r["title"] or "", venue=r["venue"] or "",
                    year=r["year"], score=floor4(r["s"]))
        for r in candidates_repo.scored_papers_for_profile(db, profile_id)
    ]
    from rag_lib import calibration
    from rag_lib.api.mappers import _col
    from rag_lib.api.schemas import SeedSimilarity

    sim_min = _col(row, "seed_sim_min")
    band = None
    if sim_min is not None:
        band = {
            "min": float(sim_min),
            "median": float(_col(row, "seed_sim_median", sim_min)),
            "max": float(_col(row, "seed_sim_max", sim_min)),
        }
    rng = calibration.score_range(scores, band)
    return DryRunResponse(
        ok=True, key=key, n=len(scores), scores=scores, papers=papers,
        suggested_threshold=calibration.suggest_threshold(
            band["min"] if band else None, scores,
        ) if scores or band else None,
        seed_similarity=SeedSimilarity(**{k: round(v, 4) for k, v in band.items()}) if band else None,
        score_range=list(rng) if rng else None,
    )


def _resolve_profile_id(db: sqlite3.Connection, user_id: int, key: str) -> int:
    """Look up a profile id by slug, 404ing if it doesn't belong to ``user``."""
    from rag_lib.db.repos import profiles as profiles_repo

    row = profiles_repo.get_by_slug(db, user_id, key)
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"profile '{key}' not found for current user",
        )
    return int(row["id"])


def _editable(db: sqlite3.Connection, user_id: int, key: str) -> None:
    """409 for a saved interest: it changes only through Edit interest,
    which changes a copy and saves it in one go (FUNCTIONAL_SPEC E.2-8,
    E.6 R12). Drafts -- a new interest's, or that copy -- pass; an unknown
    key passes too, for the route's own 404."""
    from rag_lib.db.repos import profiles as profiles_repo

    row = profiles_repo.get_by_slug(db, user_id, key)
    if row is not None and not row["is_draft"]:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"'{key}' is a saved interest: change it in Edit interest, which saves all the changes at once.",
        )


def _refuse_if_edited(db: sqlite3.Connection, profile_id: int) -> None:
    """409 while the interest has a copy open in Edit interest (E.7 R9)."""
    if edit_copy_service.open_copy_of(db, profile_id) is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This interest is being edited. Save or discard the changes first.",
        )


def _refuse_if_scanning(db: sqlite3.Connection, profile_id: int) -> None:
    """409 while one of the interest's scans is still running."""
    from rag_lib.db.repos import gather_runs as gather_runs_repo

    running = gather_runs_repo.running_scan(db, profile_id)
    if running is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A scan of this interest is already running. Try again when it has finished.",
        )


def _open_scan_run(db: sqlite3.Connection, key: str, **kwargs) -> int:
    """``gather_runs.start`` for a scan; 404 when the interest was deleted
    since it was looked up (the insert's foreign key fails: it was a 500)."""
    from rag_lib.db.repos import gather_runs as gather_runs_repo

    try:
        return gather_runs_repo.start(db, **kwargs)
    except sqlite3.IntegrityError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"no live interest '{key}'") from exc


def _not_training(
    key: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> None:
    """Cold-start mode: 409 while the night's training covers this interest (user 12-16), before a guest's scan is
    counted, and for a range scan too."""
    from rag_lib import coldstart
    from rag_lib.db.repos import profiles as profiles_repo

    if not coldstart.enabled():
        return
    row = profiles_repo.get_by_slug(db, int(user["id"]), key)
    if row is not None and coldstart.training(int(row["id"])):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT,
                            detail="This interest's model is being updated (the night's training or Train now). "
                                   "Scan now is paused until it finishes; try again in a few minutes.")


@router.post("/{key}/gather-now", response_model=GatherNowResponse,
             dependencies=[Depends(_not_training), Depends(guest.limit("scan"))])
def gather_now(
    key: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
    scheduler: Annotated[object, Depends(get_scheduler)],
    days: int = Query(default=1, ge=1, le=365),
    limit: int | None = Query(default=None, ge=1, le=5000),
) -> GatherNowResponse:
    """Enqueue an immediate one-shot gather for the profile.

    Opens a ``gather_runs`` row eagerly so the response can echo a real
    ``run_id`` (and the audit trail captures the trigger even if the
    background thread later errors). ``days`` controls how far back to
    look for new candidates; ``limit``, when given, caps the total the scan
    keeps (each topic otherwise brings its most cited, FUNCTIONAL_SPEC S.1).
    """
    from rag_lib.db.repos import gather_runs as gather_runs_repo
    from rag_lib.scheduler.jobs import gather_for_profile

    from rag_lib.db.repos import profiles as profiles_repo

    row = profiles_repo.get_by_slug(db, int(user["id"]), key)
    if row is None or row["is_draft"]:
        # A draft has no fit: the scan would store candidates scored
        # against a throwaway centroid that commit never rescores.
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"no live interest '{key}'")
    profile_id = int(row["id"])
    _refuse_if_scanning(db, profile_id)
    _refuse_if_edited(db, profile_id)
    from rag_lib import coldstart
    if not coldstart.enabled():        # cold-start mode reads PubMed days, not OpenAlex
        openalex_status.check()   # paused: a 503, no run started (FUNCTIONAL_SPEC F2)
    # Open the audit row eagerly so we can echo a real run_id; the
    # background job reuses it via the ``run_id`` kwarg.
    run_id = _open_scan_run(
        db, key,
        profile_id=profile_id,
        user_id=int(user["id"]),
        tier_used="manual",
    )
    _schedule_run(
        scheduler, db, run_id, "manual",
        gather_for_profile,
        args=[int(user["id"]), profile_id],
        kwargs={"run_id": run_id, "tier": "manual", "days": days, "limit": limit},
        id=f"gather-now:{profile_id}:{run_id}",
    )
    return GatherNowResponse(ok=True, run_id=run_id)


@router.post("/{key}/backfill", response_model=GatherNowResponse,
             dependencies=[Depends(guest.not_for_guests("Scanning a range of publication years")), Depends(_not_training)])
def backfill(
    key: str,
    body: YearRange,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
    scheduler: Annotated[object, Depends(get_scheduler)],
) -> GatherNowResponse:
    """Fetch papers from past years into a live interest's pool, once.

    The daily scans only look back a day, so without this an interest
    never had a paper older than its first scan. One OpenAlex query per
    year (at most ``years.MAX_BACKFILL_YEARS``), most cited first, then the
    usual scoring. Runs in the background like "Scan now"; the run shows
    under Scans as a backfill. 400 for a bad range, 404 for an unknown or
    draft interest.
    """
    from rag_lib import years as years_rules
    from rag_lib.db.repos import gather_runs as gather_runs_repo
    from rag_lib.db.repos import profiles as profiles_repo
    from rag_lib.scheduler.jobs import gather_for_profile

    if body.year_from is None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="year_from is required")
    try:
        years_rules.check_range(body.year_from, body.year_to)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    row = profiles_repo.get_by_slug(db, int(user["id"]), key)
    if row is None or row["is_draft"]:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"no live interest '{key}'")
    profile_id = int(row["id"])
    _refuse_if_scanning(db, profile_id)
    _refuse_if_edited(db, profile_id)
    openalex_status.check()   # paused: a 503, no run started (FUNCTIONAL_SPEC F2)
    start, _end = years_rules.fetch_span(body.year_from, body.year_to)
    run_id = _open_scan_run(
        db, key, profile_id=profile_id, user_id=int(user["id"]),
        since_date=f"{start}-01-01", tier_used="backfill",
    )
    _schedule_run(
        scheduler, db, run_id, "backfill",
        gather_for_profile,
        args=[int(user["id"]), profile_id],
        kwargs={"run_id": run_id, "tier": "backfill", "years": (body.year_from, body.year_to)},
        id=f"backfill:{profile_id}:{run_id}",
    )
    return GatherNowResponse(ok=True, run_id=run_id)


def _shown_score(score):
    """a candidate's score as an API shows it: in cold-start mode it is only the paper's place in the blind list, so
    it is never shown (like the feed cards, mappers.candidate_row_to_card)"""
    from rag_lib import coldstart
    return 0.0 if coldstart.enabled() and score is not None else score


@router.get("/{key}/saved", response_model=list[SavedPaper])
def list_saved(
    key: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
) -> list[SavedPaper]:
    """The papers saved in this interest, last saved first (FUNCTIONAL_SPEC
    5.2-3): its Saved tab. Un-saving is the feed's ``POST
    /api/radar/cards/save`` with ``on: false``. 404 for another user's."""
    from rag_lib.db.repos import candidates as candidates_repo

    profile_id = _resolve_profile_id(db, int(user["id"]), key)
    return [SavedPaper(id=r["openalex_id"], title=r["title"] or "", year=r["year"], venue=r["venue"],
                       doi=r["doi"], score=_shown_score(r["score"]), saved_at=r["saved_at"], is_seed=bool(r["is_seed"]))
            for r in candidates_repo.saved_for_profile(db, profile_id)]


@router.get("/{key}/feedback", response_model=list[FeedbackEventOut])
def list_feedback(
    key: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
    limit: int = Query(default=20, ge=1, le=200),
    action: str | None = Query(default=None),
) -> list[FeedbackEventOut]:
    """Recent feedback events for a profile (Phase 8).

    ``action`` filters to one of ``saved`` / ``dismissed`` / ``snoozed``;
    omit it to see every action.
    """
    from rag_lib.db.repos import feedback as feedback_repo

    profile_id = _resolve_profile_id(db, int(user["id"]), key)
    rows = feedback_repo.recent_for_profile(
        db, profile_id, limit=limit, action=action,
    )
    return [
        FeedbackEventOut(
            id=int(r["id"]),
            profile_id=int(r["profile_id"]),
            openalex_id=r["openalex_id"],
            doi=r["doi"],
            action=r["action"],
            score=_shown_score(r["score"]),
            selector=r["selector"],
            selector_config_hash=r["selector_config_hash"],
            benchmark_run_id=r["benchmark_run_id"],
            ts=r["ts"],
        )
        for r in rows
    ]


@router.get("/{key}/runs", response_model=list[GatherRun])
def list_runs(
    key: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
    limit: int = Query(default=20, ge=1, le=200),
) -> list[GatherRun]:
    from rag_lib.db.repos import gather_runs as gather_runs_repo

    profile_id = _resolve_profile_id(db, int(user["id"]), key)
    rows = gather_runs_repo.recent_for_profile(db, profile_id, limit=limit)
    return [
        GatherRun(
            id=int(r["id"]),
            profile_id=int(r["profile_id"]),
            started_at=r["started_at"],
            finished_at=r["finished_at"],
            since_date=r["since_date"],
            filter_string=r["filter_string"],
            tier_used=r["tier_used"],
            n_fetched=r["n_fetched"],
            n_new=r["n_new"],
            n_redup=r["n_redup"],
            api_calls=r["api_calls"],
            error=r["error"],
            current_step=r["current_step"],
            n_processed=r["n_processed"],
            n_total=r["n_total"],
            last_message=r["last_message"],
            progress_updated_at=r["progress_updated_at"],
        )
        for r in rows
    ]


@router.patch("/{key}/schedule", response_model=Schedule,
              dependencies=[Depends(guest.not_for_guests("Scheduled scans"))])
def update_schedule(
    key: str,
    body: ScheduleUpdate,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
    scheduler: Annotated[object, Depends(get_scheduler)],
) -> Schedule:
    """Update the cron / tz / enabled flag for a profile and re-register the job."""
    from rag_lib.db.repos import schedules as schedules_repo

    profile_id = _resolve_profile_id(db, int(user["id"]), key)
    # A blank cron was validated as "unchanged" (``body.cron or current``)
    # and then stored: the interest showed as scheduled and never ran.
    for field, value in (("cron", body.cron), ("tz", body.tz)):
        if value is not None and not value.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"{field} must not be empty; omit it to keep the current one",
            )
    body = body.model_copy(update={
        "cron": body.cron.strip() if body.cron else body.cron,
        "tz": body.tz.strip() if body.tz else body.tz,
    })

    # Validate what the row will hold, not just the field that was sent: a
    # tz-only change used to skip validation, be stored, and then make
    # register_gather_job raise -- a 500 after the write, and a backend that
    # would not boot with that row in place.
    from rag_lib.scheduler.runner import valid_cron

    current = schedules_repo.get(db, profile_id)
    eff_cron = body.cron or (current["cron"] if current else schedules_repo.DEFAULT_CRON)
    eff_tz = body.tz or (current["tz"] if current else schedules_repo.DEFAULT_TZ)
    problem = valid_cron(eff_cron, eff_tz)
    if problem is not None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"invalid schedule (cron={eff_cron!r}, tz={eff_tz!r}): {problem}",
        )
    row = schedules_repo.upsert(
        db,
        profile_id=profile_id,
        cron=body.cron,
        tz=body.tz,
        enabled=body.enabled,
    )

    job_id = f"gather:{profile_id}"
    if row["enabled"]:
        from rag_lib.scheduler import runner

        runner.register_gather_job(
            scheduler, user_id=int(user["id"]), profile_id=profile_id,
            cron=row["cron"], tz=row["tz"], slug=key,
        )
    else:
        try:
            scheduler.remove_job(job_id)
        except Exception:  # noqa: BLE001 — job may not be registered yet
            pass

    return Schedule(
        profile_id=int(row["profile_id"]),
        cron=row["cron"],
        tz=row["tz"],
        enabled=bool(row["enabled"]),
        updated_at=row["updated_at"],
    )


def _reranker_mode_for(profile_row) -> str | None:
    """The configured reranker's ``query_mode`` (None for no reranker)."""
    try:
        from ...scheduler.jobs import _build_reranker

        return getattr(_build_reranker(profile_row, get_settings()), "query_mode", None)
    except Exception:  # noqa: BLE001 -- diagnostics only
        return None


def _reranker_queries_for(db: sqlite3.Connection, profile_row) -> list[str]:
    """The queries the configured reranker would actually issue.

    Must be derived from the reranker itself, not assumed. This used to
    hard-code topic display names, which is only correct for
    ``query_mode="topic"`` — under the ``article`` mode the real queries
    are seed-paper content, so the panel was listing queries that were
    never sent. Showing fabricated inputs is worse than showing none:
    it invites tuning the topic list to fix a ranking the topic list
    never influenced.
    """
    if profile_row is None:
        return []
    try:
        from ...scheduler.jobs import _build_reranker, _load_profile

        settings = get_settings()
        reranker = _build_reranker(profile_row, settings)
        loader = getattr(reranker, "_load_queries", None)
        if loader is None:  # NoopReranker issues nothing
            return []
        return list(loader(_load_profile(db, profile_row)))
    except Exception:
        # Diagnostics must never take the endpoint down.
        return []


@router.get("/{key}/reranker-comparison", response_model=RerankerComparisonResponse)
def reranker_comparison(
    key: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
    limit: int = Query(default=50, ge=1, le=500),
) -> RerankerComparisonResponse:
    """Compare candidate rankings before vs after MedCPT reranking."""
    from rag_lib.db.repos import candidates as candidates_repo, profiles as profiles_repo

    profile_id = _resolve_profile_id(db, int(user["id"]), key)

    profile_row = profiles_repo.get(db, profile_id)
    _queries_used = _reranker_queries_for(db, profile_row)
    _query_mode = _reranker_mode_for(profile_row) if profile_row is not None else None

    # Load candidates that have reranker scores.
    # Use score_raw (original selector cosine) for "before" ranking,
    # score_blended (alpha*sel_norm + beta*rr_norm) for "after" ranking.
    # NOTE: pc.score is overwritten with the blended value by insert_dedup,
    # so we must use score_raw for the true selector score.
    # Both rankings are computed over every scored candidate, then the
    # top ``limit`` by blended score are returned. Ranking inside the
    # sample instead would have measured the reranker against itself: the
    # sample is chosen by blended score, so a paper lifted from selector
    # rank 400 into the top ten reports a "before" of at most ``limit``,
    # and every paper the reranker pushed out of the top ``limit`` is
    # absent — the one direction ``max_rank_down`` is supposed to show.
    all_rows = db.execute(
        f"""
        SELECT pc.openalex_id, pc.score_raw, pc.score_blended,
               p.title
        FROM profile_candidates pc
        JOIN papers p USING (openalex_id)
        JOIN profiles pr ON pr.id = pc.profile_id
        WHERE pc.profile_id = ?
          AND {candidates_repo.PASSES} AND {candidates_repo.IN_YEARS} AND {candidates_repo.TOPIC_ON}
          AND {candidates_repo.NOT_SEED}
          -- Every row the feed ranks: the pool rescore blends a row with
          -- no reranker logit at the pool median (scoring/pool.py), and
          -- the feed orders by that. Ranking only the reranked rows made
          -- "rank after 1" a paper that is not the feed's first card.
          AND pc.score_blended IS NOT NULL
          AND pc.score_raw IS NOT NULL
        """,
        (profile_id,),
    ).fetchall()

    if not all_rows:
        return RerankerComparisonResponse(ok=True, key=key, n=0, queries_used=_queries_used,
                                          query_mode=_query_mode)

    by_selector = sorted(all_rows, key=lambda r: r["score_raw"], reverse=True)
    by_blended = sorted(all_rows, key=lambda r: r["score_blended"], reverse=True)

    selector_rank = {r["openalex_id"]: i + 1 for i, r in enumerate(by_selector)}
    blended_rank = {r["openalex_id"]: i + 1 for i, r in enumerate(by_blended)}

    rows = by_blended[:limit]

    # Summary stats span every candidate, not just the ones listed. A
    # demotion out of the top ``limit`` is exactly what max_rank_down is
    # for, and it is never visible in the listed rows.
    deltas = [
        selector_rank[r["openalex_id"]] - blended_rank[r["openalex_id"]]
        for r in all_rows
    ]

    candidates: list[RerankerCandidate] = []
    for r in rows:
        oid = r["openalex_id"]
        rb = selector_rank[oid]
        ra = blended_rank[oid]
        candidates.append(RerankerCandidate(
            openalex_id=oid,
            title=r["title"] or "",
            score_selector=float(r["score_raw"]),
            score_blended=float(r["score_blended"]),
            rank_before=rb,
            rank_after=ra,
        ))

    avg_change = sum(abs(d) for d in deltas) / len(deltas) if deltas else 0.0
    max_up = max(deltas, default=0)
    max_down = abs(min(deltas, default=0))

    return RerankerComparisonResponse(
        ok=True,
        key=key,
        # Every paper in the feed's pool, not the ``limit`` listed: the
        # ranks shown run over all of them (a row can read 312).
        n=len(all_rows),
        candidates=candidates,
        avg_rank_change=round(avg_change, 2),
        max_rank_up=max_up,
        max_rank_down=max_down,
        queries_used=_queries_used,
        query_mode=_query_mode,
    )


@router.get("/{key}/topic-yield", response_model=TopicYieldResponse)
def topic_yield(
    key: str,
    user: Annotated[sqlite3.Row, Depends(get_current_user)],
    db: Annotated[sqlite3.Connection, Depends(get_db)],
    days: int = Query(default=30, ge=1, le=365),
) -> TopicYieldResponse:
    """What each topic's gather quota has actually brought in.

    Pairs the profile's topic list with per-topic candidate tallies so
    the Step 3 toggles can be judged on output rather than on the topic
    name. Topics that have never sourced a candidate are still listed
    (all-zero) — "this topic yields nothing" is exactly the case the
    user needs to see.
    """
    from datetime import timedelta

    from rag_lib.db.repos import candidates as candidates_repo
    from rag_lib.db.repos import profiles as profiles_repo

    profile_id = _resolve_profile_id(db, int(user["id"]), key)
    since = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")  # as datetime('now'), the 30-day counts

    tallies = {
        row["topic_id"]: row
        for row in candidates_repo.topic_yield_for_profile(
            db, profile_id, since=since,
        )
    }

    filters = profiles_repo.topic_filters(db, profile_id) or {}
    out: list[TopicYield] = []
    for entry in filters.get("topics") or []:
        tid = entry.get("id")
        if not tid:
            continue
        row = tallies.pop(tid, None)
        out.append(TopicYield(
            topic_id=tid,
            display_name=entry.get("display_name") or "",
            on=bool(entry.get("on", True)),
            n_candidates=int(row["n_candidates"]) if row else 0,
            n_shown=int(row["n_shown"] or 0) if row else 0,
            n_saved=int(row["n_saved"] or 0) if row else 0,
            n_dismissed=int(row["n_dismissed"] or 0) if row else 0,
            last_fetched_at=row["last_fetched_at"] if row else None,
        ))

    # Topics that sourced candidates but have since been dropped from
    # topic_filters (re-aggregation after the seed set changed). Their
    # papers stay stored, and in the feed while one of their own topics is
    # on (rule B), so the yield stays visible.
    for tid, row in tallies.items():
        out.append(TopicYield(
            topic_id=tid,
            display_name="(no longer in profile)",
            on=False,
            n_candidates=int(row["n_candidates"]),
            n_shown=int(row["n_shown"] or 0),
            n_saved=int(row["n_saved"] or 0),
            n_dismissed=int(row["n_dismissed"] or 0),
            last_fetched_at=row["last_fetched_at"],
        ))

    out.sort(key=lambda t: (-t.n_candidates, t.display_name))
    return TopicYieldResponse(ok=True, key=key, days=days, topics=out)
