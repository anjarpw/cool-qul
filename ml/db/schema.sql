-- cool-qul recordings database (MySQL 8)
--   mysql -u root -p < db/schema.sql
--
-- utf8mb4_bin: compare text exactly. The label is Buckwalter (ASCII), where case matters:
-- "s" is س and "S" is ص, so a case-insensitive collation would merge them.

CREATE DATABASE IF NOT EXISTS cool_qul CHARACTER SET utf8mb4 COLLATE utf8mb4_bin;
USE cool_qul;

CREATE TABLE IF NOT EXISTS recordings (
  record_id    CHAR(36)      NOT NULL PRIMARY KEY,
  label        VARCHAR(255)  NOT NULL,   -- what was said, in Buckwalter, e.g. yafoEalu
  path_to_wav  VARCHAR(255)  NOT NULL,   -- relative to RECORDS_DIR; the .npy sits next to it
  speed        VARCHAR(8)    NULL,       -- measured: slow / normal / fast; NULL for one syllable
  created_at   DATETIME      NOT NULL DEFAULT CURRENT_TIMESTAMP,
  INDEX idx_label (label)
) CHARACTER SET utf8mb4 COLLATE utf8mb4_bin;
