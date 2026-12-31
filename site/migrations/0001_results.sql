PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY,
  received_at TEXT NOT NULL,
  build_id TEXT NOT NULL,
  suite_id TEXT NOT NULL,
  kernel_family TEXT NOT NULL,
  precision TEXT NOT NULL,
  gpu TEXT NOT NULL,
  browser TEXT NOT NULL,
  os TEXT NOT NULL,
  driver TEXT NOT NULL,
  device_type TEXT NOT NULL,
  power_source TEXT NOT NULL,
  profile TEXT NOT NULL CHECK (profile IN ('validated','extrapolated')),
  score REAL NOT NULL CHECK (score > 0),
  raw_key TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS runs_comparison ON runs(build_id, suite_id, kernel_family, precision, score DESC);
CREATE TABLE IF NOT EXISTS case_results (
  run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
  case_id TEXT NOT NULL,
  median_us REAL NOT NULL CHECK (median_us > 0),
  tflops REAL NOT NULL CHECK (tflops > 0),
  cv REAL NOT NULL CHECK (cv >= 0),
  kernel TEXT NOT NULL,
  extrapolated INTEGER NOT NULL CHECK (extrapolated IN (0,1)),
  PRIMARY KEY (run_id, case_id)
);
