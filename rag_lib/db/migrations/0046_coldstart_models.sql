-- Cold-start LR models (user 2026-12-16; rag_lib/coldstart.py): one row per interest and version. The night's training
-- makes a new version only when the interest's labels changed (sig; positives only until 12-17); each day records the version it was recommended with, and a
-- threshold redo of that day uses that version, never a newer one.
-- weights_json: {"specter2": {"w": [...], "b": 0.1}, ...} (encoders that could not train are absent);
-- train_json: per encoder {"seeds", "saved", "dismissed", "unsaved", "missing", "skipped"?}.
CREATE TABLE coldstart_models (
    profile_id   INTEGER NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
    version      INTEGER NOT NULL,
    sig          TEXT NOT NULL,
    weights_json TEXT NOT NULL,
    train_json   TEXT NOT NULL,
    created_at   TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    PRIMARY KEY (profile_id, version)
);
ALTER TABLE coldstart_days ADD COLUMN model_version INTEGER;
