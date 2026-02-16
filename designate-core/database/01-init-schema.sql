-- PASSEXP Database Schema
-- This file initializes the PostgreSQL database for the PASSEXP system

-- Create participants table
CREATE TABLE IF NOT EXISTS participants (
    participant_id TEXT PRIMARY KEY,
    raw_data TEXT,  -- JSON string of raw covariates
    processed_data TEXT,  -- JSON string of normalized covariates  
    treatment TEXT,  -- Assigned treatment
    assignment_probs JSONB,  -- Model's treatment probability distribution
    model_version TEXT,  -- Version of model used
    response TEXT,  -- User's submitted response
    created_at TIMESTAMPTZ DEFAULT timezone('UTC', now()),  -- Input submission time (UTC)
    response_time TIMESTAMPTZ  -- Final response time (UTC)
);

-- Create model checkpoints table
CREATE TABLE IF NOT EXISTS model_checkpoints (
    id SERIAL PRIMARY KEY,
    version_time TIMESTAMPTZ NOT NULL  -- Timestamp when model was trained (UTC)
);

-- Create indices for performance
CREATE INDEX IF NOT EXISTS idx_participants_created_at ON participants(created_at);
CREATE INDEX IF NOT EXISTS idx_participants_response_time ON participants(response_time);
CREATE INDEX IF NOT EXISTS idx_model_checkpoints_version_time ON model_checkpoints(version_time);

-- Insert some sample data for testing (optional)
-- INSERT INTO participants (participant_id, raw_data, processed_data) 
-- VALUES ('test_participant_1', '{"age": "25"}', '{"age": 0.5}') 
-- ON CONFLICT (participant_id) DO NOTHING;