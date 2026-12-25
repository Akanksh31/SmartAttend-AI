-- ============================================================
--  Migration 003 — Add audit_log table
--  Provides a tamper-evident event trail for attendance marking,
--  spoof detections, and admin actions.
-- ============================================================

CREATE TABLE IF NOT EXISTS audit_log (
    id          BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    event_type  VARCHAR(50)     NOT NULL,
    entity      VARCHAR(50),
    entity_id   INT UNSIGNED,
    description TEXT,
    created_at  DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    INDEX idx_audit_event (event_type),
    INDEX idx_audit_time  (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- Example event_type values:
--   STUDENT_REGISTERED, ATTENDANCE_MARKED, SPOOF_DETECTED,
--   PREDICTION_RUN, MODEL_TRAINED, SUBJECT_CREATED
