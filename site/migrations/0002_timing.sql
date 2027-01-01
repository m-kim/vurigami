-- Existing submissions required GPU timestamps. Keep their R2 keys valid.
ALTER TABLE runs ADD COLUMN timing TEXT NOT NULL DEFAULT 'gpu' CHECK (timing IN ('gpu','host'));
ALTER TABLE runs ADD COLUMN submatrix_type TEXT NOT NULL DEFAULT '16x16x16';
UPDATE runs SET submatrix_type='4x4x16' WHERE kernel_family='portable-wgsl-f16-f32-v1';
CREATE INDEX runs_timing_score ON runs(build_id,suite_id,kernel_family,precision,timing,score DESC,received_at);
CREATE INDEX runs_timing_recent ON runs(build_id,suite_id,kernel_family,precision,timing,received_at DESC);
CREATE TABLE run_records (
  run_id TEXT PRIMARY KEY REFERENCES runs(id) ON DELETE CASCADE,
  payload TEXT NOT NULL CHECK (json_valid(payload))
);
