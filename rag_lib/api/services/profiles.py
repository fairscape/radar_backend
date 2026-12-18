"""Profiles service.

Builds the rich shapes consumed by ``GET /api/profiles*``:

  - ``list_profiles`` — base ``Profile`` list for the user, with 30d
    save/dismiss counts mixed in for the health derivation.
  - ``get_profile`` — single ``Profile`` lookup by slug.
  - ``get_profile_detail`` — composite that wraps a ``Profile`` with
    seeds, topics, sweep rows, coherence histogram, and the (Phase 8)
    feedback log.

The wizard / refit / dry-run write paths are intentionally not
implemented here: Phase 5 ships the placeholder responses inline in the
router (matching the mock-api shape) so the frontend swap can land
without waiting on Phase 11's wizard backend.
"""

from __future__ import annotations

import sqlite3
import time

from rag_lib.db.repos import (
    candidates as candidates_repo,
    feedback as feedback_repo,
    profiles as profiles_repo,
    versions as versions_repo,
)
from rag_lib import seed_duplicates
from rag_lib.feedback.log import format_event_line

from ..mappers import (
    profile_row_to_profile,
    seed_row_to_seed,
    topic_filters_to_topics,
)
from ..schemas import (
    CoherenceStats,
    DeletedSeed,
    Profile,
    ProfileDetail,
    SweepRow,
)


def _saves_dismisses(
    conn: sqlite3.Connection, profile_id: int
) -> tuple[int, int]:
    return candidates_repo.count_saves_dismisses_30d(conn, profile_id)


def list_profiles(
    conn: sqlite3.Connection, user_id: int
) -> list[Profile]:
    """Return all profiles for the user, drafts included.

    Drafts ride the same row as committed profiles (``is_draft=1``);
    the frontend tags them with a DRAFT badge so users can resume an
    interrupted wizard or recompute coherence/topics after uploading
    more seeds.
    """
    rows = profiles_repo.list_for_user(conn, user_id, include_drafts=True)
    out: list[Profile] = []
    for row in rows:
        saves30, dismisses30 = _saves_dismisses(conn, int(row["id"]))
        out.append(profile_row_to_profile(
            row, saves30=saves30, dismisses30=dismisses30,
        ))
    return out


def get_profile(
    conn: sqlite3.Connection, user_id: int, slug: str
) -> Profile | None:
    row = profiles_repo.get_by_slug(conn, user_id, slug)
    if row is None:
        return None
    saves30, dismisses30 = _saves_dismisses(conn, int(row["id"]))
    return profile_row_to_profile(
        row, saves30=saves30, dismisses30=dismisses30,
    )


# Process-local cache for the threshold sweep. dry_run hits OpenAlex on
# Phase 1B's ``radar.dry_run`` — Phase 5 does not actually run it from
# the API yet (wizard / Phase 11 will), so this cache is reserved for
# when the body lands. Keeping the import + TTL constant centralised
# means swapping the body to the real call is a one-line change.
_SWEEP_TTL_SECONDS = 60.0
_sweep_cache: dict[tuple[int, int], tuple[float, list[SweepRow]]] = {}


def _cached_sweep(profile_id: int, days: int) -> list[SweepRow] | None:
    entry = _sweep_cache.get((profile_id, days))
    if entry is None:
        return None
    ts, rows = entry
    if (time.monotonic() - ts) > _SWEEP_TTL_SECONDS:
        return None
    return rows


def _store_sweep(profile_id: int, days: int, rows: list[SweepRow]) -> None:
    _sweep_cache[(profile_id, days)] = (time.monotonic(), rows)


def get_profile_detail(
    conn: sqlite3.Connection, user_id: int, slug: str
) -> ProfileDetail | None:
    """Composite payload for ``GET /api/profiles/{key}/detail``.

    Phase 5 returns the static shape: profile + seeds + topics + an
    empty sweep + the live coherence histogram. ``feedbackLog`` is
    [] / 0 until Phase 8 wires the JSONL reader in.
    """
    row = profiles_repo.get_by_slug(conn, user_id, slug)
    if row is None:
        return None
    profile_id = int(row["id"])
    saves30, dismisses30 = _saves_dismisses(conn, profile_id)
    profile = profile_row_to_profile(
        row, saves30=saves30, dismisses30=dismisses30,
    )

    # Seeds — order by added_at; idx is 1-based for UI list keys. Each
    # carries its leave-one-out cosine to the centroid of the other
    # seeds, so the table shows which papers are typical and which are
    # the odd ones out.
    seed_oa_ids = profiles_repo.list_seed_openalex_ids(conn, profile_id)
    loo = _seed_loo_cosines(conn, profile_id, row["embedding_model"])
    numbers = versions_repo.version_numbers(conn, user_id)
    seed_rows = []
    for idx, oa_id in enumerate(seed_oa_ids, start=1):
        paper_row = conn.execute(
            "SELECT p.openalex_id, p.title, p.year, v.canonical_openalex_id,"
            " s.source, s.source_researcher_id, r.name AS source_researcher_name, u.uploaded_at FROM papers p"
            " JOIN profile_seeds s ON s.openalex_id = p.openalex_id AND s.profile_id = ?"
            " LEFT JOIN researchers r ON r.id = s.source_researcher_id"
            " LEFT JOIN paper_versions v ON v.version_id = p.openalex_id"
            " LEFT JOIN paper_uploads u ON u.openalex_id = p.openalex_id AND u.user_id = ?"
            " WHERE p.openalex_id = ?",
            (profile_id, user_id, oa_id),
        ).fetchone()
        if paper_row is None:
            continue
        seed_rows.append(seed_row_to_seed(paper_row, idx=idx, coh_to_centroid=loo.get(oa_id),
                                          version=numbers.get(oa_id)))
    # Seeds sharing a title are marked and listed together (M.4); idx
    # numbers the list as shown.
    same = seed_duplicates.marks(conn, profile_id)
    seed_rows = [
        s.model_copy(update={"idx": i, "sameTitle": same.get(s.id, {}).get("kind"),
                             "sameTitleGroup": same.get(s.id, {}).get("group")})
        for i, s in enumerate(seed_duplicates.grouped(seed_rows, same, lambda s: s.id), start=1)
    ]

    # Topics from profile_filters; coherence histogram from seed embeddings.
    topic_filters = profiles_repo.topic_filters(conn, profile_id)
    topics = topic_filters_to_topics(topic_filters)
    bins = profiles_repo.coherence_bins(conn, profile_id)

    # CoherenceStats: take the histogram-implied min/max range. With
    # 16 bins over [0, 1] this is just the bracket of populated bins.
    if bins:
        first = next((i for i, c in enumerate(bins) if c > 0), 0)
        last = max(i for i, c in enumerate(bins) if c > 0) if any(bins) else 0
        coh_stats = CoherenceStats(
            min=round(first / len(bins), 3),
            max=round((last + 1) / len(bins), 3),
        )
    else:
        coh_stats = CoherenceStats(min=0.0, max=0.0)

    sweep = _cached_sweep(profile_id, days=30) or []

    # Phase 8: feedback panel — last 20 events (newest first), with the
    # remainder count for the "... N more" hint. Rows come from the DB
    # mirror so the JSONL doesn't need to be parsed on every detail GET.
    fb_limit = 20
    fb_rows = feedback_repo.recent_for_profile(conn, profile_id, limit=fb_limit)
    fb_total = feedback_repo.total_for_profile(conn, profile_id)
    feedback_log = [format_event_line(r) for r in fb_rows]
    feedback_more = max(0, fb_total - len(feedback_log))

    deleted = [DeletedSeed(id=r["openalex_id"], title=r["title"], uploaded=r["uploaded_at"], deletedAt=r["deleted_at"]) for r in conn.execute(
        "SELECT openalex_id, title, uploaded_at, deleted_at FROM deleted_seeds WHERE profile_id = ? ORDER BY deleted_at, openalex_id",
        (profile_id,))]

    return ProfileDetail(
        profile=profile,
        seeds=seed_rows,
        deletedSeeds=deleted,
        topics=topics,
        sweep=sweep,
        coherenceBins=bins,
        coherenceStats=coh_stats,
        feedbackLog=feedback_log,
        feedbackMoreCount=feedback_more,
    )


def _seed_loo_cosines(
    conn: sqlite3.Connection, profile_id: int, model: str | None
) -> dict[str, float]:
    """``{openalex_id: leave-one-out cosine to the other seeds' centroid}``."""
    if not model:
        return {}
    rows = conn.execute(
        """
        SELECT ps.openalex_id AS oa, pe.vector
        FROM profile_seeds ps
        JOIN paper_embeddings pe ON pe.openalex_id = ps.openalex_id
        WHERE ps.profile_id = ? AND pe.embedding_model = ?
        """,
        (profile_id, model),
    ).fetchall()
    if len(rows) < 2:
        return {}
    from rag_lib import calibration
    from rag_lib.db.codec import decode_vector

    vecs = [decode_vector(r["vector"]).tolist() for r in rows]
    band = calibration.seed_similarity_band(vecs)
    if band is None:
        return {}
    return {r["oa"]: round(v, 4) for r, v in zip(rows, band["values"])}


class ProfileBusy(RuntimeError):
    """A scan or an import of the interest is still running (``why``), or its model is being trained (cold-start)."""

    def __init__(self, slug: str, why: str = "scan") -> None:
        super().__init__(slug)
        self.why = why


def delete_profile(conn: sqlite3.Connection, user_id: int, slug: str) -> int | None:
    """Delete one of the user's saved interests. Returns its id, or None
    when the user has no interest by that slug.

    Its seeds, stored papers, feedback, schedule and scan history go with
    it (ON DELETE CASCADE); the papers themselves and the user's vault
    stay. Refused while one of its scans or imports runs: the job would
    keep writing rows for an interest that is gone. Holding the scan lock
    across the delete closes the gap between that check and a scan that
    starts in this process meanwhile.
    """
    from rag_lib.db.repos import gather_runs as gather_runs_repo
    from rag_lib.scheduler import jobs

    row = profiles_repo.get_by_slug(conn, user_id, slug)
    if row is None or row["is_draft"]:
        return None
    profile_id = int(row["id"])
    holder = jobs.take_scan_lock(profile_id, "delete")
    if holder is not None:
        raise ProfileBusy(slug, holder)      # "training": the night's training holds it (module 6 check, LOW)
    try:
        # Seed UMLS extraction is no reason to wait: it writes only
        # paper-level concepts, and finishes harmlessly after the delete.
        if (gather_runs_repo.running_scan(conn, profile_id) is not None
                or gather_runs_repo.has_unfinished_import(conn, profile_id)):
            raise ProfileBusy(slug)
        # A copy open in Edit interest goes first, with what it brought in
        # that nothing else uses (FUNCTIONAL_SPEC E, X-10); the cascade
        # would take the row and leave its uploads behind.
        from . import edit_copy as edit_copy_service
        from rag_lib.db.repos import draft_owned as draft_owned_repo

        copy = edit_copy_service.copy_of(conn, profile_id)
        if copy is not None:
            if gather_runs_repo.has_unfinished_import(conn, int(copy["id"])):
                raise ProfileBusy(slug)
            draft_owned_repo.discard(conn, int(copy["id"]))
        # Its papers stay in the vault: only the Vault's delete takes one out (7).
        from rag_lib.db.repos import vault as vault_repo

        vault_repo.keep_interest(conn, profile_id)
        profiles_repo.delete(conn, profile_id)
    finally:
        jobs.release_scan_lock(profile_id)
    jobs.forget_scan_lock(profile_id)
    jobs._refresh_again.discard(profile_id)
    for key in [k for k in _sweep_cache if k[0] == profile_id]:
        _sweep_cache.pop(key, None)
    return profile_id
