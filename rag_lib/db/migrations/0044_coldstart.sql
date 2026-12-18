-- Cold-start mode (test site, 2026-12-14; rag_lib/coldstart.py): an interest is recommended one day of new PubMed
-- records at a time, by three encoders each with its own threshold, shown blind.
-- coldstart_thresholds: the interest's current thresholds ({"specter2": 0.9, "medcpt": 0.83, "gte_large": 0.82}).
-- coldstart_days: one row per interest and day: the thresholds used, each encoder's picks, the blind list; locked
-- when the first paper of that day is saved or dismissed (nothing about the day changes after that).
CREATE TABLE IF NOT EXISTS coldstart_thresholds (
    profile_id      INTEGER PRIMARY KEY REFERENCES profiles(id) ON DELETE CASCADE,
    thresholds_json TEXT NOT NULL,
    updated_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE TABLE IF NOT EXISTS coldstart_days (
    profile_id      INTEGER NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
    day             TEXT NOT NULL,
    thresholds_json TEXT NOT NULL,
    picks_json      TEXT NOT NULL,
    items_json      TEXT NOT NULL,
    gather_run_id   INTEGER REFERENCES gather_runs(id) ON DELETE SET NULL,
    created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    locked_at       TEXT,
    PRIMARY KEY (profile_id, day)
);
