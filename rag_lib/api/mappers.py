"""Row → Pydantic adapters.

Thin functions that translate ``sqlite3.Row`` (from ``rag_lib.db.repos``)
into the API schemas. Routers call these so the SQL layer stays
ignorant of HTTP and the schemas stay ignorant of SQL.

Conventions:
- Every adapter takes ``row`` first and any computed values as kwargs.
- Empty / unknown fields default to safe values (empty string, empty
  list, ``"low"`` bucket) — never None where the frontend expects a
  primitive.
- ``hue`` is derived from a stable hash of the slug (no DB column).
- ``bucket`` is computed from ``score`` using the constants in
  ``schemas.py``.
- ``health`` is derived from coherence + 30d feedback counts.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from typing import Any, Iterable

from .. import calibration
# Scores beside a bar are shown rounded down; the one rule lives there.
from ..calibration import floor4  # noqa: F401 -- re-exported
from .schemas import (
    BUCKET_HIGH,
    BUCKET_MEDIUM,
    Bucket,
    Card,
    HealthStatus,
    Profile,
    Seed,
    SweepRow,
    Topic,
)


def _col(row: sqlite3.Row | dict, name: str, default=None):
    """Read a column that may not exist on rows from older schemas."""
    try:
        v = row[name]
    except (IndexError, KeyError):
        return default
    return default if v is None else v


def _hue_from_slug(slug: str) -> int:
    """Stable hash of slug into [0, 360). Avoids a DB column for hue."""
    h = hashlib.sha1(slug.encode("utf-8")).digest()
    return int.from_bytes(h[:2], "big") % 360


def _bucket_for(score: float) -> Bucket:
    """Percentile fallback: top tenth high, top third medium."""
    if score >= BUCKET_HIGH:
        return "high"
    if score >= BUCKET_MEDIUM:
        return "medium"
    return "low"


def bucket_for_similarity(
    similarity: float | None,
    *,
    threshold: float | None,
    seed_sim_min: float | None,
    percentile: float | None,
) -> Bucket:
    """Colour a card by what its similarity means for this profile.

    ``high``: at least as similar to the centroid as the least typical
    seed — "this is like your own papers". ``medium``: above the
    profile's threshold. ``low``: below it (possible when the threshold
    was raised after the gather). Without a raw similarity, or without
    a threshold to compare against, fall back to the rank percentile.
    """
    if similarity is not None and threshold is not None:
        # The threshold first: a threshold set above the least typical seed
        # made a paper under it "high", so the feed's "Below the bar" filter
        # dropped it and "Like your seeds" (passing papers only) never had it.
        if similarity < threshold:
            return "low"
        if seed_sim_min is not None and similarity >= seed_sim_min:
            return "high"
        return "medium"
    if percentile is not None:
        return _bucket_for(percentile)
    if similarity is not None:
        return _bucket_for(similarity)
    return "low"


def _health_for(
    coherence_median: float | None, n_seed: int = 0
) -> HealthStatus:
    """Calibrated: focused → ok, broad / unknown → warn, mixed → err."""
    return calibration.health_for(coherence_median, n_seed)  # type: ignore[return-value]


def profile_row_to_profile(
    row: sqlite3.Row,
    *,
    saves30: int,
    dismisses30: int,
) -> Profile:
    slug = row["slug"] if row["slug"] else row["name"]
    coh = row["coherence_median"]
    n_seed = int(row["n_seed"] or 0)
    iqr = _col(row, "coherence_iqr")
    sim_min = _col(row, "seed_sim_min")
    sim_max = _col(row, "seed_sim_max")
    researcher_id = _col(row, "researcher_id")
    return Profile(
        key=slug,
        name=row["name"],
        hue=_hue_from_slug(slug),
        health=_health_for(coh, n_seed),
        threshold=float(row["threshold"]) if row["threshold"] is not None else 0.0,
        coherence=float(coh) if coh is not None else 0.0,
        seeds=n_seed,
        saves30=saves30,
        dismisses30=dismisses30,
        isDraft=bool(row["is_draft"]),
        coherenceLabel=calibration.coherence_label(coh, iqr, n_seed),
        agreement=calibration.agreement_score(coh) if n_seed >= 2 else None,
        seedSimMin=float(sim_min) if sim_min is not None else None,
        seedSimMax=float(sim_max) if sim_max is not None else None,
        researcherId=int(researcher_id) if researcher_id is not None else None,
        yearFrom=_col(row, "year_from"),
        yearTo=_col(row, "year_to"),
    )


def _decode_topics(topics_json: str | None) -> dict[str, Any]:
    from .. import content_topics

    # Topics once guessed from a PDF's text count as none (rag_lib.content_topics).
    topics_json = content_topics.seed_topics_raw(topics_json)
    if not topics_json:
        return {"primary_topic": None, "topics": []}
    try:
        return json.loads(topics_json)
    except json.JSONDecodeError:
        return {"primary_topic": None, "topics": []}


def _topic_terms(topics_payload: dict[str, Any]) -> list[str]:
    out: list[str] = []
    primary = topics_payload.get("primary_topic")
    if primary and primary.get("display_name"):
        out.append(primary["display_name"])
    for t in topics_payload.get("topics") or []:
        if t and t.get("display_name") and t["display_name"] not in out:
            out.append(t["display_name"])
    return out


def _matched_terms(
    topics_payload: dict[str, Any],
    active_topic_ids: Iterable[str],
) -> list[str]:
    active = {t for t in active_topic_ids if t}
    if not active:
        return []
    out: list[str] = []
    primary = topics_payload.get("primary_topic")
    if primary and primary.get("id") in active and primary.get("display_name"):
        out.append(primary["display_name"])
    for t in topics_payload.get("topics") or []:
        if t and t.get("id") in active and t.get("display_name") and t["display_name"] not in out:
            out.append(t["display_name"])
    return out


def _topic_match_for(
    topics_payload: dict[str, Any],
    active_topic_ids: Iterable[str],
) -> float:
    """Fraction of the candidate's topics that overlap the profile's active set."""
    active = {t for t in active_topic_ids if t}
    if not active:
        return 0.0
    candidate_ids: set[str] = set()
    primary = topics_payload.get("primary_topic")
    if primary and primary.get("id"):
        candidate_ids.add(primary["id"])
    for t in topics_payload.get("topics") or []:
        if t and t.get("id"):
            candidate_ids.add(t["id"])
    if not candidate_ids:
        return 0.0
    overlap = len(candidate_ids & active)
    return round(overlap / len(candidate_ids), 3)


def _read_minutes(abstract: str | None) -> int:
    """Heuristic reading time. ``max(2, round(words / 200))``."""
    if not abstract:
        return 2
    words = len(abstract.split())
    return max(2, round(words / 200))


def _decode_authors(raw: str | None) -> list[str]:
    """``authors_json`` -> names; anything malformed reads as no authors."""
    if not raw:
        return []
    try:
        names = json.loads(raw)
    except (TypeError, ValueError):
        return []
    return [n for n in names if isinstance(n, str) and n] if isinstance(names, list) else []


def candidate_row_to_card(
    row: sqlite3.Row,
    *,
    profile_slug: str,
    active_topic_ids: Iterable[str],
    threshold: float | None = None,
    seed_sim_min: float | None = None,
) -> Card:
    """Build a ``Card`` from a ``profile_candidates JOIN papers`` row.

    The card's figure and its colour both come from the rank percentile.
    They used to come from ``score``, and BUCKET_HIGH / BUCKET_MEDIUM —
    0.95 and 0.925, meaning top 5% and top 7.5% — only read that way
    against a percentile. ``score`` is a similarity whose range depends
    on how the stages are normalised: raw cosines cluster around
    0.81-0.96, and a blend of two min-maxed stages measured 0.008-0.909.
    Neither reaches 0.925, so every card came out "low" — 874 of 875
    across three live profiles, with the top-ranked paper shown in grey.

    Ordering is unaffected. The query orders by ``score_blended`` and
    this only labels the rows it returns; the percentile is derived from
    that same ranking, so it is monotonic in it.

    Rows written before ``score_pct`` existed fall back to ``score``.
    """
    pct = row["score_pct"]
    score = float(pct if pct is not None else row["score"])
    raw = _col(row, "score_raw")
    similarity = float(raw) if raw is not None else None
    if _col(row, "tier_used") == "coldstart":
        # Cold-start mode (rag_lib/coldstart.py): the list is blind. ``score`` there is only the shuffle position,
        # so no figure, rank or bucket derived from it goes to the page.
        score, similarity = 0.0, None
    topics_payload = _decode_topics(row["topics_json"])
    abstract = row["abstract"] or ""
    pub_date = row["publication_date"] or ""
    if not pub_date and row["year"] is not None:
        pub_date = f"{int(row['year'])}-01-01"

    terms = _topic_terms(topics_payload)
    matched = _matched_terms(topics_payload, active_topic_ids)

    return Card(
        id=row["openalex_id"],
        title=row["title"] or "",
        # Read, not hardcoded []: papers carry authors_json (imports always
        # did; gathers do since Paper grew an authors field).
        authors=_decode_authors(_col(row, "authors_json")),
        venue=row["venue"] or "",
        date=pub_date,
        doi=row["doi"],
        openalex=row["openalex_id"],
        profile=profile_slug,
        score=floor4(score),
        similarity=floor4(similarity) if similarity is not None else None,
        bucket=bucket_for_similarity(
            similarity,
            threshold=threshold,
            seed_sim_min=seed_sim_min,
            # ``score`` is the percentile when one exists and the legacy
            # raw score otherwise; either way it is the fallback figure.
            percentile=score,
        ),
        abstract=abstract,
        mesh=[],
        terms=terms,
        matched=matched,
        topicMatch=_topic_match_for(topics_payload, active_topic_ids),
        centroidCos=floor4(similarity if similarity is not None else score),
        noveltyDelta=0.0,
        mins=_read_minutes(abstract),
    )


def seed_row_to_seed(
    row: sqlite3.Row,
    *,
    idx: int,
    coh_to_centroid: float | None = None,
    version: tuple[int, str] | None = None,
) -> Seed:
    return Seed(
        version=version[0] if version else None,
        # When this file was uploaded (CR.4): from paper_uploads when the
        # row has it, else the time version_numbers ordered it by.
        uploaded=_col(row, "uploaded_at") or (version[1] if version else None),
        source=_col(row, "source"),
        sourceResearcherId=_col(row, "source_researcher_id"),
        sourceResearcherName=_col(row, "source_researcher_name"),
        id=row["openalex_id"],
        canonicalId=_col(row, "canonical_openalex_id"),
        idx=idx,
        title=row["title"] or "",
        year=int(row["year"]) if row["year"] is not None else 0,
        coh=float(coh_to_centroid) if coh_to_centroid is not None else 0.0,
    )


def topic_filters_to_topics(topic_filters: dict | None, new: set[str] | None = None) -> list[Topic]:
    """Read the ``profiles.topic_filters_json`` blob → ``Topic[]``.

    Uses the ``topics`` level (not subfields/fields/domains); those
    levels are filter knobs the gatherer uses, not user-facing tags.

    ``on`` and ``source`` are read from the entry rather than assumed.
    They used to be hardcoded to True and dropped respectively, so the
    profile page reported every topic as gathering and every topic as
    OpenAlex's — a profile with ten of fourteen switched off displayed as
    "14 TOPICS", all unlabelled, while the gather correctly used four.
    Absent ``on`` still means on: entries written before the flag existed
    must keep participating, which is the same rule
    ``openalex_tiers.is_enabled`` applies on the gather side.

    The wizard's step-3 endpoint builds the same shape correctly in
    ``routers/profiles.py``; that divergence is why the discrepancy
    survived — the topic list looked right in the wizard and wrong only
    on the profile page.
    """
    if not topic_filters:
        return []
    items = topic_filters.get("topics") or []
    out: list[Topic] = []
    for it in items:
        tid = it.get("id") or ""
        name = it.get("display_name") or ""
        if not tid:
            continue
        out.append(Topic(
            id=tid,
            name=name,
            count=int(it.get("count") or 0),
            papers=int(it["papers"]) if it.get("papers") is not None else None,
            on=bool(it.get("on", True)),
            source=it.get("source"),
            profile=it.get("profile"),
            llm_label=it.get("llm_label"),
            umls_concept=it.get("concept") if it.get("source") == "umls" else None,
            umls_confidence=it.get("confidence") if it.get("source") == "umls" else None,
            umls_mention=it.get("mention") if it.get("source") == "umls" else None,
            # topics the seeds brought in since the list was saved (a preview)
            new=(tid in new) if new is not None else None,
            unmatched=True if it.get("unmatched") else None,
            unmatched_why=(it.get("unmatched_why") or "no_seed") if it.get("unmatched") else None,
            prosopia=it.get("prosopia") or None,
        ))
    return out


def dry_run_result_to_sweep_rows(result: dict | None) -> list[SweepRow]:
    """Translate ``rag_lib.radar.dry_run`` output into ``SweepRow[]``."""
    if not result:
        return []
    out: list[SweepRow] = []
    for thr_str, payload in (result.get("results") or {}).items():
        try:
            th = float(thr_str)
        except (TypeError, ValueError):
            continue
        n = int(payload.get("count") or 0)
        top_titles = payload.get("top_titles") or []
        top = top_titles[0] if top_titles else ""
        out.append(SweepRow(th=th, n=n, top=top))
    out.sort(key=lambda r: r.th)
    return out
