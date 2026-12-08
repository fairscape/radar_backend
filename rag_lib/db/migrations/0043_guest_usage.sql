-- Guest sandbox (rag_lib/api/guest.py): what each guest account has used of
-- its limits (uploads, scans, imports). One row per use; the rows go with
-- the account when it is deleted.
CREATE TABLE IF NOT EXISTS guest_usage (
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    action  TEXT NOT NULL,
    used_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE INDEX IF NOT EXISTS guest_usage_user ON guest_usage (user_id, action);
