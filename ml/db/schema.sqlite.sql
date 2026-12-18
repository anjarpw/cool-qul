-- cool-qul in SQLite: one file, default ml/data/cool_qul.db (SQLITE_PATH in .env).
-- Created by the Python server on start (CREATE ... IF NOT EXISTS), or by
--   python -m cool_qul.import_sqlite --apply
--
-- Text in SQLite compares byte by byte (BINARY), so Buckwalter stays case-sensitive (s = س, S = ص)
-- and nothing ignores harakat. Times are local ISO text: 2026-12-18T21:31:05.
-- Files stay outside the database:
--   RECORDS_DIR/<path_to_wav>            the trimmed take (.wav), spectrogram next to it (.npy)
--   RUNS_DIR/<run_id>/model.pt           the trained weights of a run (PyTorch state dict)

PRAGMA foreign_keys = ON;

-- 1. The words to record (Settings page)
CREATE TABLE IF NOT EXISTS prompts (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,                -- keeps the list in order
  prompt_bw   TEXT    NOT NULL UNIQUE,                          -- Buckwalter, e.g. yafoEalu
  section     TEXT    NOT NULL DEFAULT '',                      -- e.g. "three syllables", "added in settings"
  source      TEXT    NOT NULL DEFAULT 'preset' CHECK (source IN ('preset', 'added')),
  active      INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1)),   -- 0 = off: not offered for recording
  created_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now', 'localtime'))
);

-- 2. The takes (was ml/data/records/metadata.jsonl)
CREATE TABLE IF NOT EXISTS recordings (
  record_id          TEXT PRIMARY KEY,                          -- UUID
  label              TEXT NOT NULL,                             -- what was said, Buckwalter
  path_to_wav        TEXT NOT NULL UNIQUE,                      -- relative to RECORDS_DIR: 2026-12/<id>.wav
  speed              TEXT CHECK (speed IN ('slow', 'normal', 'fast')),   -- speed asked for; NULL = not asked
  recording_session  TEXT,                                      -- UUID shared by takes of one session
  created_at         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS recordings_label   ON recordings (label);
CREATE INDEX IF NOT EXISTS recordings_session ON recordings (recording_session);
CREATE INDEX IF NOT EXISTS recordings_created ON recordings (created_at);

-- 3. Training runs: one row per training, kept for good
CREATE TABLE IF NOT EXISTS training_runs (
  run_id          TEXT    PRIMARY KEY,                          -- 2026-12-18_213105
  created_at      TEXT    NOT NULL,
  finished_at     TEXT,                                         -- NULL while running
  status          TEXT    NOT NULL CHECK (status IN ('running', 'stopping', 'done', 'stopped', 'failed')),
  message         TEXT    NOT NULL DEFAULT '',                  -- the error, when failed
  epochs          INTEGER NOT NULL,                             -- planned
  epochs_done     INTEGER NOT NULL DEFAULT 0,
  lr              REAL    NOT NULL,                             -- learning rate
  batch_size      INTEGER NOT NULL,
  val_percent     INTEGER NOT NULL,                             -- share of takes held out
  takes           INTEGER NOT NULL,
  train_takes     INTEGER NOT NULL,
  val_takes       INTEGER NOT NULL,
  words           INTEGER NOT NULL,
  best_val_error  REAL,                                         -- NULL without held-out takes
  best_epoch      INTEGER,
  model_path      TEXT                                          -- the weights, e.g. ml/outputs/runs/<run_id>/model.pt
);

-- loss and held-out error after every epoch
CREATE TABLE IF NOT EXISTS training_epochs (
  run_id     TEXT    NOT NULL REFERENCES training_runs (run_id) ON DELETE CASCADE,
  epoch      INTEGER NOT NULL,
  loss       REAL    NOT NULL,
  val_error  REAL,
  PRIMARY KEY (run_id, epoch)
);

-- which takes a run trained on and which it held out (a take deleted later keeps its line here)
CREATE TABLE IF NOT EXISTS training_run_takes (
  run_id     TEXT NOT NULL REFERENCES training_runs (run_id) ON DELETE CASCADE,
  record_id  TEXT NOT NULL,
  split      TEXT NOT NULL CHECK (split IN ('train', 'val')),
  PRIMARY KEY (run_id, record_id)
);
