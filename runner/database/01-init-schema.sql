-- Designate PostgreSQL schema
-- Applied automatically on first container start via docker-entrypoint-initdb.d

CREATE TABLE IF NOT EXISTS participants (
    participant_id   TEXT PRIMARY KEY,
    raw_data         JSONB,
    processed_data   JSONB,
    treatment        TEXT,
    assignment_probs JSONB,
    model_version    TEXT,
    response         TEXT,
    created_at       TIMESTAMPTZ DEFAULT now(),
    response_time    TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS model_checkpoints (
    id           SERIAL PRIMARY KEY,
    version_time TIMESTAMPTZ NOT NULL UNIQUE
);

CREATE INDEX IF NOT EXISTS idx_participants_created_at
    ON participants(created_at);
CREATE INDEX IF NOT EXISTS idx_participants_response_time
    ON participants(response_time);
CREATE INDEX IF NOT EXISTS idx_model_checkpoints_version_time
    ON model_checkpoints(version_time);
