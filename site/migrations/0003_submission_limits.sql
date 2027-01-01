CREATE TABLE IF NOT EXISTS submission_limits (
  minute INTEGER NOT NULL,
  client TEXT NOT NULL,
  attempts INTEGER NOT NULL CHECK (attempts BETWEEN 1 AND 6),
  PRIMARY KEY (minute, client)
);
