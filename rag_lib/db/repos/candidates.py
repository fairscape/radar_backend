"""profile_candidates repo.

The radar log: every (profile, paper) pair we have ever surfaced, with
triage state. Primary key ``(profile_id, openalex_id)`` enforces dedup
across gather runs — the user's "shown / dismissed / saved" timestamps
are preserved when a paper resurfaces.
"""

from __future__ import annotations

import sqlite3

# A candidate is in the feed when it clears its interest's threshold. Gathers
# store the papers below it too, so a lowered threshold can show them; every
# read that means "the feed" applies this. Needs ``pc`` and ``pr`` (profiles).
# Same rule as ``scoring.pool.passes``.
PASSES = "(pc.score_raw IS NULL OR pr.threshold IS NULL OR pc.score_raw >= pr.threshold)"

# A card's bucket, as ``mappers.bucket_for_similarity`` gives it -- the
# percentile fallback included (no raw cosine, or no threshold). The feed's
# bucket filter and its "not shown" counts used the raw-cosine rule alone,
# so a fallback card the page called "Like your seeds" was counted as
# "Above the bar" (round 19). ``tests`` hold the two to the same answers.
BUCKET_SQL = """(CASE
  WHEN pc.score_raw IS NOT NULL AND pr.threshold IS NOT NULL THEN
    CASE WHEN pc.score_raw < pr.threshold THEN 'low'
         WHEN pr.seed_sim_min IS NOT NULL AND pc.score_raw >= pr.seed_sim_min THEN 'high'
         ELSE 'medium' END
  WHEN COALESCE(pc.score_pct, pc.score) >= 0.90 THEN 'high'
  WHEN COALESCE(pc.score_pct, pc.score) >= 0.67 THEN 'medium'
  ELSE 'low' END)"""

# ... and when its publication year is within the interest's range
# (migration 0018). An open bound, or a paper with no year, passes. Needs
# ``p`` (papers) and ``pr``. Same rule as ``scoring.pool.in_years``.
IN_YEARS = (
    "((pr.year_from IS NULL OR p.year IS NULL OR p.year >= pr.year_from)"
    " AND (pr.year_to IS NULL OR p.year IS NULL OR p.year <= pr.year_to))"
)

# ... and when one of its topics is switched on in the interest (user
# 2026-11-06, rule B): a paper a topic brought in leaves the feed while that
# topic is off and comes back when it is on again; nothing is deleted. A
# paper carries several OpenAlex topics, so it stays while any of them (its
# primary topic included), or the topic that brought it in, is on. A paper
# no topic brought in (sourced_by_topic_id NULL), and an interest with no
# topic list, pass. Ids
# are compared bare (test stubs use bare ids). Needs ``pc``, ``p`` and ``pr``.
# Same rule as ``scoring.pool.topic_on``; "on" as ``openalex_tiers.is_enabled``
# (absent means on, null or false means off).
def _bare(expr: str) -> str:
    return f"replace({expr}, 'https://openalex.org/', '')"


_IT_ID = _bare("json_extract(it.value, '$.id')")
_PT_ID = _bare("json_extract(pt.value, '$.id')")
# The paper's own topics as a JSON array, [] when its record is not one.
_PAPER_TOPICS = (
    "(CASE WHEN json_valid(p.topics_json) THEN"
    " (CASE WHEN json_type(p.topics_json, '$.topics') = 'array'"
    " THEN json_extract(p.topics_json, '$.topics') ELSE '[]' END) ELSE '[]' END)"
)
_PRIMARY = "(CASE WHEN json_valid(p.topics_json) THEN json_extract(p.topics_json, '$.primary_topic.id') END)"
# ``on`` as Python's bool(): absent is on; null, false, 0, "" and [] are off.
_IS_ON = (
    "(CASE json_type(it.value, '$.on')"
    " WHEN 'true' THEN 1 WHEN 'false' THEN 0 WHEN 'null' THEN 0"
    " WHEN 'integer' THEN json_extract(it.value, '$.on') != 0"
    " WHEN 'real' THEN json_extract(it.value, '$.on') != 0"
    " WHEN 'text' THEN json_extract(it.value, '$.on') != ''"
    " WHEN 'array' THEN json_array_length(it.value, '$.on') > 0"
    " WHEN 'object' THEN json_extract(it.value, '$.on') != '{}'"
    " ELSE 1 END)"
)
# Entries that are not objects are skipped, as ``scoring.pool.topic_on``
# does (CASE, not AND: SQLite may evaluate AND terms in any order, and
# json_type on a bare string element is an error).
TOPIC_ON = (
    "(pc.sourced_by_topic_id IS NULL"
    " OR COALESCE(json_valid(pr.topic_filters_json), 0) = 0"
    " OR COALESCE(json_type(pr.topic_filters_json, '$.topics'), '') != 'array'"
    " OR json_array_length(pr.topic_filters_json, '$.topics') = 0"
    " OR EXISTS (SELECT 1 FROM json_each(pr.topic_filters_json, '$.topics') it"
    " WHERE CASE WHEN it.type != 'object' THEN 0"
    f" WHEN NOT {_IS_ON} THEN 0"
    f" WHEN {_IT_ID} = {_bare('pc.sourced_by_topic_id')} THEN 1"
    f" WHEN {_IT_ID} = {_bare(_PRIMARY)} THEN 1"
    f" ELSE EXISTS (SELECT 1 FROM json_each({_PAPER_TOPICS}) pt"
    f" WHERE CASE WHEN pt.type = 'object' THEN {_PT_ID} = {_IT_ID} ELSE 0 END) END))"
)


# ... and when it is not one of the interest's own seeds, by id or DOI. A
# feed paper made a seed kept its candidate row, and a scan finds the seeds
# themselves; either way the seed topped its own feed. Needs ``pc``. Same
# rule as ``scoring.pool`` (``seed_keys``) and the gathers' ``without_seeds``.
def not_seed_of(profile: str) -> str:
    """NOT_SEED against the seeds of interest ``profile`` (an SQL expression
    or ``?``): an Edit interest copy's, for the feed papers its Seeds step
    offers (FUNCTIONAL_SPEC E.11)."""
    return (
        # A seed that is the user's uploaded version of the candidate counts too.
        "NOT EXISTS (SELECT 1 FROM profile_seeds ps"
        " LEFT JOIN papers sp ON sp.openalex_id = ps.openalex_id"
        " LEFT JOIN paper_versions sv ON sv.version_id = ps.openalex_id"
        f" WHERE ps.profile_id = {profile} AND (ps.openalex_id = pc.openalex_id"
        " OR sv.canonical_openalex_id = pc.openalex_id"
        " OR (sp.doi IS NOT NULL AND lower(sp.doi) ="
        " (SELECT lower(cp.doi) FROM papers cp WHERE cp.openalex_id = pc.openalex_id))))"
    )


NOT_SEED = not_seed_of("pc.profile_id")


def insert_dedup(
    conn: sqlite3.Connection,
    *,
    profile_id: int,
    openalex_id: str,
    score: float,
    tier_used: str | None = None,
    gather_run_id: int | None = None,
    score_raw: float | None = None,
    score_max_seed: float | None = None,
    score_pct: float | None = None,
    score_reranker_raw: float | None = None,
    score_reranker_norm: float | None = None,
    score_blended: float | None = None,
    sourced_by_topic_id: str | None = None,
    reranker_query_key: str | None = None,
) -> int:
    """Insert one candidate. Returns 1 if new, 0 if already present.

    On conflict (same profile + paper), scores are refreshed but user
    triage state (``shown_at`` / ``dismissed_at`` / ``saved_at``) is
    preserved so prior decisions survive a re-gather.

    The ``score_raw`` / ``score_max_seed`` / ``score_pct`` columns
    (migration 0003) carry the selector's full breakdown when available.
    The ``score_reranker_*`` / ``score_blended`` columns (migration 0013)
    carry the reranker breakdown when a reranker is active.
    They default to ``NULL`` for callers that only have a single score.

    NOTE: the return value cannot come from ``cursor.rowcount`` — SQLite
    reports 1 for the ``DO UPDATE`` branch just as it does for a fresh
    insert, so ``rowcount`` can no longer distinguish new from resurfaced
    (``INSERT OR IGNORE`` used to return 0 on conflict). We probe the PK
    first instead; it is an indexed lookup on ``(profile_id, openalex_id)``
    so the extra read is cheap.
    """
    existed = conn.execute(
        "SELECT 1 FROM profile_candidates "
        "WHERE profile_id = ? AND openalex_id = ?",
        (profile_id, openalex_id),
    ).fetchone() is not None

    conn.execute(
        """
        INSERT INTO profile_candidates
          (profile_id, openalex_id, score, tier_used, gather_run_id,
           score_raw, score_max_seed, score_pct,
           score_reranker_raw, score_reranker_norm, score_blended,
           sourced_by_topic_id, reranker_query_key)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (profile_id, openalex_id) DO UPDATE SET
          score              = excluded.score,
          score_raw          = excluded.score_raw,
          score_max_seed     = excluded.score_max_seed,
          score_pct          = excluded.score_pct,
          -- A paper reranked once and now below the threshold is not
          -- reranked again; keep its logit for if the threshold drops.
          score_reranker_raw = COALESCE(excluded.score_reranker_raw,
                                        profile_candidates.score_reranker_raw),
          -- The key goes with the logit it describes.
          reranker_query_key = CASE WHEN excluded.score_reranker_raw IS NOT NULL
                                    THEN excluded.reranker_query_key
                                    ELSE profile_candidates.reranker_query_key END,
          score_reranker_norm= excluded.score_reranker_norm,
          score_blended      = excluded.score_blended,
          tier_used          = excluded.tier_used,
          gather_run_id      = excluded.gather_run_id,
          -- Keep the first topic that surfaced this paper; a later
          -- gather where a different topic happened to claim it first
          -- shouldn't rewrite the attribution history the UI reports on.
          sourced_by_topic_id = COALESCE(
              profile_candidates.sourced_by_topic_id,
              excluded.sourced_by_topic_id
          )
        """,
        (
            profile_id, openalex_id, score, tier_used, gather_run_id,
            score_raw, score_max_seed, score_pct,
            score_reranker_raw, score_reranker_norm, score_blended,
            sourced_by_topic_id, reranker_query_key,
        ),
    )
    conn.commit()
    return 0 if existed else 1


def mark_shown(
    conn: sqlite3.Connection, profile_id: int, openalex_ids: list[str]
) -> int:
    if not openalex_ids:
        return 0
    placeholders = ",".join("?" for _ in openalex_ids)
    cur = conn.execute(
        f"""
        UPDATE profile_candidates
        SET shown_at = datetime('now')
        WHERE profile_id = ? AND openalex_id IN ({placeholders})
              AND shown_at IS NULL
        """,
        (profile_id, *openalex_ids),
    )
    conn.commit()
    return cur.rowcount


# A paper un-saved goes back to the feed, after every other paper of its
# interest (FUNCTIONAL_SPEC 5.5); it still has to pass the bar and years.
UNSAVED_LAST = "(pc.unsaved_at IS NOT NULL)"


def set_state(
    conn: sqlite3.Connection, profile_id: int, openalex_id: str,
    column: str, on: bool | None = None, on_change=None,
) -> tuple[str | None, bool] | None:
    """Set (``on``) or toggle (``on=None``) ``saved_at`` / ``dismissed_at``.

    Returns ``(state, changed)``, or None when there is no such row.
    ``changed`` comes from the conditional UPDATE itself, so of two
    requests racing to save one card exactly one reports a change -- the
    feedback log records the save once. Setting one state clears the
    other. Toggling is for older clients: a double click toggled a save
    straight back off.

    ``on_change(state)`` runs after a real change, in the same write
    transaction: the feedback event was logged in a second one, so a save
    and a dismiss racing on one card left it dismissed with "saved" as the
    log's latest event (round 19).
    """
    other = {"saved_at": "dismissed_at", "dismissed_at": "saved_at"}[column]
    label = {"saved_at": "saved", "dismissed_at": "dismissed"}[column]
    if conn.in_transaction:
        conn.commit()
    conn.execute("BEGIN IMMEDIATE")
    try:
        return _set_state_locked(conn, profile_id, openalex_id, column, other, label, on, on_change)
    except BaseException:
        if conn.in_transaction:
            conn.rollback()
        raise


def _set_state_locked(conn, profile_id, openalex_id, column, other, label, on, on_change):
    row = conn.execute(
        f"SELECT {column} FROM profile_candidates WHERE profile_id = ? AND openalex_id = ?",
        (profile_id, openalex_id),
    ).fetchone()
    if row is None:
        conn.rollback()
        return None
    if on is None:
        on = row[column] is None
    # A save puts the paper in the Vault for good: only the Vault's delete
    # takes it out (FUNCTIONAL_SPEC 5.5). An un-save leaves it there and
    # marks it so the feed puts it last; saving again lifts that.
    if on:
        extra = (", vaulted_at = COALESCE(vaulted_at, datetime('now')), unsaved_at = NULL"
                 if column == "saved_at" else "")
        cur = conn.execute(
            f"""
            UPDATE profile_candidates
            SET {column} = datetime('now'), {other} = NULL{extra}
            WHERE profile_id = ? AND openalex_id = ? AND {column} IS NULL
            """,
            (profile_id, openalex_id),
        )
    else:
        extra = ", unsaved_at = datetime('now')" if column == "saved_at" else ""
        cur = conn.execute(
            f"""
            UPDATE profile_candidates SET {column} = NULL{extra}
            WHERE profile_id = ? AND openalex_id = ? AND {column} IS NOT NULL
            """,
            (profile_id, openalex_id),
        )
    changed = cur.rowcount > 0
    state = label if on else None
    if changed and on_change is not None:
        on_change(state)
    if conn.in_transaction:
        conn.commit()
    return state, changed


def mark_saved(
    conn: sqlite3.Connection, profile_id: int, openalex_id: str
) -> str | None:
    """Toggle save state. Setting ``saved_at`` clears any ``dismissed_at``.

    Returns the resulting state: ``"saved"`` or ``None``.
    """
    res = set_state(conn, profile_id, openalex_id, "saved_at")
    return None if res is None else res[0]


def mark_dismissed(
    conn: sqlite3.Connection, profile_id: int, openalex_id: str
) -> str | None:
    """Toggle dismiss state. Setting ``dismissed_at`` clears any ``saved_at``.

    Returns ``"dismissed"`` or ``None``.
    """
    res = set_state(conn, profile_id, openalex_id, "dismissed_at")
    return None if res is None else res[0]


def saved_for_profile(conn: sqlite3.Connection, profile_id: int) -> list[sqlite3.Row]:
    """The interest's saved papers, last saved first (FUNCTIONAL_SPEC 5.2-3).

    Every one, whatever the bar and years say now (5.4 Q1), and one made a
    seed since (5.4 Q2) with ``is_seed`` set.
    """
    return conn.execute(
        """
        SELECT pc.openalex_id, pc.saved_at, COALESCE(pc.score_raw, pc.score) AS score,
               p.title, p.doi, p.year, p.venue,
               EXISTS (SELECT 1 FROM profile_seeds ps
                       WHERE ps.profile_id = pc.profile_id AND ps.openalex_id = pc.openalex_id) AS is_seed
        FROM profile_candidates pc
        JOIN papers p USING (openalex_id)
        WHERE pc.profile_id = ? AND pc.saved_at IS NOT NULL
        ORDER BY pc.saved_at DESC, pc.openalex_id
        """,
        (profile_id,),
    ).fetchall()


def unshown_for_profile(
    conn: sqlite3.Connection, profile_id: int, limit: int = 50
) -> list[sqlite3.Row]:
    """Top-N un-triaged candidates for a profile.

    Uses ``score_blended`` (reranker output) when available, falling
    back to ``score`` (selector-only) for candidates that were gathered
    before the reranker was enabled.
    """
    return conn.execute(
        f"""
        SELECT pc.*, p.title, p.doi, p.abstract, p.year, p.venue
        FROM profile_candidates pc
        JOIN papers p USING (openalex_id)
        JOIN profiles pr ON pr.id = pc.profile_id
        WHERE pc.profile_id = ?
          AND {PASSES} AND {IN_YEARS} AND {TOPIC_ON} AND {NOT_SEED}
          AND pc.shown_at IS NULL
          AND pc.dismissed_at IS NULL
          AND (pc.snoozed_until IS NULL OR pc.snoozed_until < datetime('now'))
        ORDER BY {UNSAVED_LAST}, COALESCE(pc.score_blended, pc.score) DESC
        LIMIT ?
        """,
        (profile_id, limit),
    ).fetchall()


def count_for_profile(conn: sqlite3.Connection, profile_id: int) -> int:
    row = conn.execute(
        "SELECT count(*) AS n FROM profile_candidates WHERE profile_id = ?",
        (profile_id,),
    ).fetchone()
    return int(row["n"])


def scores_for_profile(
    conn: sqlite3.Connection, profile_id: int
) -> list[float]:
    """Raw selector cosines for every persisted candidate, descending.

    Drives the threshold histogram on the profile detail page. Reads
    ``score_raw``, not ``score``: with a reranker active ``score`` holds
    a batch-relative blend in [0, 1], and the threshold is a cosine, so
    comparing the two produced an all-or-nothing slider. Rows from
    before ``score_raw`` existed fall back to ``score``.
    """
    # Within the interest's years, as the feed: the suggestion was drawn
    # from backfilled papers the feed would never show.
    rows = conn.execute(
        f"""
        SELECT COALESCE(pc.score_raw, pc.score) AS s FROM profile_candidates pc
        JOIN papers p USING (openalex_id)
        JOIN profiles pr ON pr.id = pc.profile_id
        WHERE pc.profile_id = ? AND {NOT_SEED} AND {IN_YEARS} AND {TOPIC_ON}
        ORDER BY s DESC
        """,
        (profile_id,),
    ).fetchall()
    return [float(r["s"]) for r in rows]


def scored_papers_for_profile(
    conn: sqlite3.Connection, profile_id: int
) -> list[sqlite3.Row]:
    """Every stored candidate, in the feed or not, best first, with its title.

    The list beside the threshold slider: the score is the one the
    threshold compares (``score_raw``, as ``scores_for_profile``). Every
    year is included -- the Threshold tab filters by the range the user
    is trying out, which may be wider than the saved one; filtered here by
    the saved range, widening the range showed nothing older. The topics
    switched on do apply (TOPIC_ON): the tab does not try those out, and the
    histogram beside it (``scores_for_profile``) counts by them.
    """
    return conn.execute(
        f"""
        SELECT pc.openalex_id, COALESCE(pc.score_raw, pc.score) AS s,
               p.title, p.venue, p.year
        FROM profile_candidates pc
        JOIN papers p USING (openalex_id)
        JOIN profiles pr ON pr.id = pc.profile_id
        WHERE pc.profile_id = ? AND {NOT_SEED} AND {TOPIC_ON}
        ORDER BY s DESC
        """,
        (profile_id,),
    ).fetchall()


def mark_shown_bulk(
    conn: sqlite3.Connection,
    profile_id: int,
    openalex_ids: list[str],
    commit: bool = True,
) -> int:
    """Stamp ``shown_at = now()`` for every ``openalex_id`` in the batch.

    Like ``mark_shown`` but doesn't gate on ``shown_at IS NULL`` — used
    by ``GET /api/radar/daily`` so re-listing a card refreshes its
    last-shown timestamp instead of silently no-oping. Returns the
    number of rows touched.

    Pass ``commit=False`` to fold several profiles' stamps into one
    transaction; the caller then commits once. The daily radar does that
    — sixteen separate commits meant sixteen write locks per request.
    """
    if not openalex_ids:
        return 0
    placeholders = ",".join("?" for _ in openalex_ids)
    cur = conn.execute(
        f"""
        UPDATE profile_candidates
        SET shown_at = datetime('now')
        WHERE profile_id = ? AND openalex_id IN ({placeholders})
        """,
        (profile_id, *openalex_ids),
    )
    if commit:
        conn.commit()
    return cur.rowcount


def count_saves_dismisses_30d(
    conn: sqlite3.Connection, profile_id: int
) -> tuple[int, int]:
    """``(saves, dismisses)`` recorded in the trailing 30 days for a profile.

    Over the papers the feed lists as saved or dismissed: a paper since
    made a seed, or outside the year range, counted here and nowhere else.
    """
    row = conn.execute(
        f"""
        SELECT
          SUM(CASE WHEN pc.saved_at     >= datetime('now', '-30 days') THEN 1 ELSE 0 END) AS saves,
          SUM(CASE WHEN pc.dismissed_at >= datetime('now', '-30 days') THEN 1 ELSE 0 END) AS dismisses
        FROM profile_candidates pc
        JOIN profiles pr ON pr.id = pc.profile_id
        JOIN papers p ON p.openalex_id = pc.openalex_id
        WHERE pc.profile_id = ? AND {NOT_SEED} AND {IN_YEARS} AND {TOPIC_ON}
        """,
        (profile_id,),
    ).fetchone()
    return int(row["saves"] or 0), int(row["dismisses"] or 0)


def feed_visible(conn: sqlite3.Connection, profile_id: int, *, in_years: bool = True) -> set[str]:
    """the interest's candidates the feed can show, by the same rules as ``top_for_profile`` (without the page's own
    "published since" and bucket filters, which cold-start mode hides; ``in_years`` False as the cold-start feed): the
    cold-start results count exactly these, so a day the feed shows in full can always be finished (module checks
    12-17: a seed matched by DOI or upload, the year range)"""
    years = IN_YEARS if in_years else "1"
    return {r[0] for r in conn.execute(
        f"""SELECT pc.openalex_id FROM profile_candidates pc
            JOIN papers p USING (openalex_id)
            JOIN profiles pr ON pr.id = pc.profile_id
            WHERE pc.profile_id = ? AND {PASSES} AND {years} AND {TOPIC_ON} AND {NOT_SEED}""",
        (profile_id,),
    )}


def top_for_profile(
    conn: sqlite3.Connection,
    profile_id: int,
    *,
    limit: int = 50,
    year_from: int | None = None,
    below: bool = False,
    bucket: str | None = None,
    triaged: bool | None = None,
    in_years: bool = True,
) -> list[sqlite3.Row]:
    """Top-N candidates for the daily radar (no shown/dismissed filter).

    ``in_years`` False: no interest year range (cold-start mode: a PubMed day is new papers, user 12-17).

    ``triaged`` False keeps only papers neither saved nor dismissed, True
    only the ones that are, None both. The feed asks for the two apart: a
    triaged paper used to hold its place in an interest's share, so once
    the top share was triaged the feed showed nothing new.

    ``bucket`` keeps the cards of that bucket (``BUCKET_SQL``, the rule the
    card itself shows), filtered before the ``LIMIT`` rather than after it.

    ``below``: the papers under the threshold instead (the feed's "Below
    the bar" filter), closest to it first. They are stored but not in the
    pool, so they have no blend; that filter only ever read the feed's
    passing rows and so was always empty.

    Joins papers so the API mapper has title / doi / abstract / venue /
    year in one row, and carries the score breakdown so callers can show
    *why* a candidate ranks where it does.

    Ordering mirrors ``unshown_for_profile``: ``score_blended`` when a
    reranker produced one, else ``score``. Plain ``ORDER BY pc.score``
    happens to agree today only because ``insert_dedup`` overwrites
    ``score`` with the blended value — an implementation detail, not a
    contract. Spelling the fallback out keeps this path correct if that
    ever changes, and keeps the two read paths from silently diverging.
    """
    return conn.execute(
        f"""
        SELECT
          pc.profile_id, pc.openalex_id, pc.score, pc.tier_used,
          pc.fetched_at, pc.shown_at, pc.dismissed_at, pc.saved_at, pc.unsaved_at,
          pc.score_raw, pc.score_pct, pc.score_blended,
          pc.score_reranker_raw, pc.score_reranker_norm,
          pc.sourced_by_topic_id,
          p.title, p.doi, p.abstract, p.year, p.venue,
          p.publication_date, p.topics_json, p.authors_json
        FROM profile_candidates pc
        JOIN papers p USING (openalex_id)
        JOIN profiles pr ON pr.id = pc.profile_id
        WHERE pc.profile_id = ?
          AND {"NOT " + PASSES if below else PASSES} AND {IN_YEARS if in_years else "1"} AND {TOPIC_ON} AND {NOT_SEED}
          -- The feed's own "published since" filter, on top of the interest's range.
          AND (? IS NULL OR p.year IS NULL OR p.year >= ?)
          AND (? IS NULL OR {BUCKET_SQL} = ?)
          AND (? IS NULL OR (pc.saved_at IS NOT NULL OR pc.dismissed_at IS NOT NULL) = ?)
        ORDER BY {UNSAVED_LAST}, {"pc.score_raw" if below else "COALESCE(pc.score_blended, pc.score)"} DESC
        LIMIT ?
        """,
        (profile_id, year_from, year_from, bucket, bucket,
         triaged, None if triaged is None else int(triaged), limit),
    ).fetchall()


def feed_seed_choices(
    conn: sqlite3.Connection,
    profile_id: int,
    copy_id: int,
    *,
    query: str = "",
    limit: int | None = 100,
) -> list[sqlite3.Row]:
    """The interest's feed papers its Edit interest copy can take as seeds
    (FUNCTIONAL_SPEC E.11): in the feed as the interest is saved (above its
    threshold, in its years, not its seed), not dismissed, not a seed of
    the copy already. Saved ones first, then by score. ``query`` keeps the
    titles containing it, ignoring case; matched here, not in SQL, whose
    ``lower`` folds ASCII only ("Über" never found "über"). ``limit`` None
    is all of them.
    """
    rows = conn.execute(
        f"""
        SELECT pc.openalex_id, pc.saved_at, COALESCE(pc.score_blended, pc.score) AS score,
               p.title, p.year, p.venue, p.doi
        FROM profile_candidates pc
        JOIN papers p USING (openalex_id)
        JOIN profiles pr ON pr.id = pc.profile_id
        WHERE pc.profile_id = ?
          AND {PASSES} AND {IN_YEARS} AND {TOPIC_ON} AND {NOT_SEED} AND {not_seed_of("?")}
          AND pc.dismissed_at IS NULL
        ORDER BY (pc.saved_at IS NULL), COALESCE(pc.score_blended, pc.score) DESC, pc.openalex_id
        """,
        (profile_id, copy_id),
    ).fetchall()
    q = query.strip().casefold()
    if q:
        rows = [r for r in rows if q in (r["title"] or "").casefold()]
    return rows if limit is None else rows[:limit]


def stored_paper_keys(conn: sqlite3.Connection, profile_id: int) -> list[sqlite3.Row]:
    """``(openalex_id, doi, title, year, authors_json)`` of every paper the interest already has.

    For telling a paper a later scan brings under another OpenAlex id (a
    versioned Zenodo DOI, the preprint and the article) from a new one.
    """
    return conn.execute(
        """
        SELECT pc.openalex_id, p.doi, p.title, p.year, p.authors_json
        FROM profile_candidates pc JOIN papers p USING (openalex_id)
        WHERE pc.profile_id = ?
        """,
        (profile_id,),
    ).fetchall()


def count_untriaged_for_feed(
    conn: sqlite3.Connection,
    profile_id: int,
    *,
    year_from: int | None = None,
    in_years: bool = True,
    bucket: str | None = None,
) -> tuple[int, int]:
    """``(all, like the seeds)`` of the papers to review ``top_for_profile``
    would list without its ``LIMIT`` (the passing ones, ``triaged`` False).

    "Like the seeds" is the card's own bucket (``BUCKET_SQL``). The feed's
    counts of papers past its cap: the rows read past it held only the top
    bucket.
    """
    row = conn.execute(
        f"""
        SELECT COUNT(*) AS n,
               COALESCE(SUM({BUCKET_SQL} = 'high'), 0) AS n_high
        FROM profile_candidates pc
        JOIN papers p USING (openalex_id)
        JOIN profiles pr ON pr.id = pc.profile_id
        WHERE pc.profile_id = ?
          AND {PASSES} AND {IN_YEARS if in_years else "1"} AND {TOPIC_ON} AND {NOT_SEED}
          AND (? IS NULL OR p.year IS NULL OR p.year >= ?)
          AND (? IS NULL OR {BUCKET_SQL} = ?)
          AND pc.saved_at IS NULL AND pc.dismissed_at IS NULL
        """,
        (profile_id, year_from, year_from, bucket, bucket),
    ).fetchone()
    return int(row["n"]), int(row["n_high"])


def topic_yield_for_profile(
    conn: sqlite3.Connection,
    profile_id: int,
    *,
    since: str | None = None,
) -> list[sqlite3.Row]:
    """Per-topic tally of what each topic's gather quota brought in.

    This is the evidence behind the Step 3 toggles: without it the user
    prunes topics by name alone. ``n_saved`` / ``n_dismissed`` are the
    signal that matters — a topic that keeps yielding papers the user
    throws away is spending quota a better topic could use.

    ``since`` filters ``fetched_at`` (ISO-8601) to scope the tally to a
    recent window. Rows predating migration 0014 carry no attribution
    and are excluded.
    """
    # What reached the feed: a topic is judged by papers above the threshold
    # and in the interest's years. Not by TOPIC_ON: a switched-off topic
    # still shows what it brought, which is what switching it on brings back.
    where = ["pc.profile_id = ?", "pc.sourced_by_topic_id IS NOT NULL", PASSES, IN_YEARS, NOT_SEED]
    params: list = [profile_id]
    if since:
        where.append("pc.fetched_at >= ?")
        params.append(since)

    return conn.execute(
        f"""
        SELECT
          pc.sourced_by_topic_id           AS topic_id,
          COUNT(*)                         AS n_candidates,
          SUM(pc.saved_at IS NOT NULL)     AS n_saved,
          SUM(pc.dismissed_at IS NOT NULL) AS n_dismissed,
          SUM(pc.shown_at IS NOT NULL)     AS n_shown,
          MAX(pc.fetched_at)               AS last_fetched_at
        FROM profile_candidates pc
        JOIN profiles pr ON pr.id = pc.profile_id
        JOIN papers p ON p.openalex_id = pc.openalex_id
        WHERE {' AND '.join(where)}
        GROUP BY pc.sourced_by_topic_id
        ORDER BY n_candidates DESC
        """,
        params,
    ).fetchall()


def get_one(
    conn: sqlite3.Connection,
    profile_id: int,
    openalex_id: str,
) -> sqlite3.Row | None:
    return conn.execute(
        """
        SELECT pc.*, p.title, p.doi, p.abstract, p.year, p.venue,
               p.publication_date, p.topics_json
        FROM profile_candidates pc
        JOIN papers p USING (openalex_id)
        WHERE pc.profile_id = ? AND pc.openalex_id = ?
        """,
        (profile_id, openalex_id),
    ).fetchone()
