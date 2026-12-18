-- Cold-start feedback (user 2026-12-16; rag_lib/coldstart.py): once an interest has a label, each new day also gets
-- one logistic-regression list per encoder. train_json: what each encoder's LR was trained on
-- ({"specter2": {"seeds": 3, "saved": 2, "dismissed": 9, "random": 2000, "missing": 0}, ...}); NULL for a day with
-- nearest-seed lists only.
ALTER TABLE coldstart_days ADD COLUMN train_json TEXT;
