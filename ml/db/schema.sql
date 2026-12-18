-- cool-qul recordings database (MySQL 8)
--   mysql -u root -p < db/schema.sql     (or let the server create it on start)
--
-- utf8mb4_bin: compare text exactly. The label is Buckwalter (ASCII), where case matters:
-- "s" is س and "S" is ص, so a case-insensitive collation would merge them.

CREATE DATABASE IF NOT EXISTS cool_qul CHARACTER SET utf8mb4 COLLATE utf8mb4_bin;
USE cool_qul;

CREATE TABLE IF NOT EXISTS recordings (
  record_id    CHAR(36)      NOT NULL PRIMARY KEY,
  label        VARCHAR(255)  NOT NULL,   -- what was said, in Buckwalter, e.g. yafoEalu
  path_to_wav  VARCHAR(255)  NOT NULL,   -- relative to RECORDS_DIR; the .npy sits next to it
  speed        VARCHAR(8)    NULL,       -- asked for: slow / normal / fast; NULL for one syllable
  recording_session CHAR(36) NULL,       -- takes sliced from one continuous recording share this
  created_at   DATETIME      NOT NULL DEFAULT CURRENT_TIMESTAMP,
  INDEX idx_label (label),
  INDEX idx_session (recording_session)
) CHARACTER SET utf8mb4 COLLATE utf8mb4_bin;

CREATE TABLE IF NOT EXISTS prompts (
  id           INT           NOT NULL AUTO_INCREMENT PRIMARY KEY,  -- keeps the list in order
  prompt_bw    VARCHAR(255)  NOT NULL UNIQUE,   -- the word in Buckwalter, e.g. yafoEalu
  section      VARCHAR(64)   NOT NULL DEFAULT '',  -- e.g. "three syllables", "added in settings"
  source       VARCHAR(8)    NOT NULL DEFAULT 'preset',  -- preset (from iqro.txt) or added (settings page)
  active       TINYINT(1)    NOT NULL DEFAULT 1,  -- 0 = turned off: kept, not offered for recording
  created_at   DATETIME      NOT NULL DEFAULT CURRENT_TIMESTAMP
) CHARACTER SET utf8mb4 COLLATE utf8mb4_bin;

-- The server runs this file itself on start (CREATE ... IF NOT EXISTS), and fills an empty
-- prompts table from ml/prompts/iqro.txt.

-- Upgrading a table made before recording_session existed:
--   ALTER TABLE recordings ADD COLUMN recording_session CHAR(36) NULL AFTER speed,
--                          ADD INDEX idx_session (recording_session);
