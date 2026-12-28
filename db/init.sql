CREATE TABLE IF NOT EXISTS request_audit_logs (
    id BIGSERIAL PRIMARY KEY,
    request_id VARCHAR(64) NOT NULL UNIQUE,
    complexity VARCHAR(32) NOT NULL,
    selected_tier VARCHAR(32) NOT NULL,
    model_name VARCHAR(128) NOT NULL,
    routing_preference VARCHAR(32) NOT NULL,
    fallback_used BOOLEAN NOT NULL DEFAULT FALSE,
    status VARCHAR(32) NOT NULL,
    prompt_length INTEGER NOT NULL,
    max_tokens INTEGER NOT NULL,
    latency_ms DOUBLE PRECISION NOT NULL,
    estimated_cost_usd DOUBLE PRECISION NOT NULL,
    routing_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_audit_created_at ON request_audit_logs (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_audit_selected_tier ON request_audit_logs (selected_tier);
CREATE INDEX IF NOT EXISTS idx_audit_status ON request_audit_logs (status);
