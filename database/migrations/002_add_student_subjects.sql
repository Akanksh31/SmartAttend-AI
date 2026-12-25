-- ============================================================
--  Migration 002 — Add student_subjects enrolment table
--  Separates enrolment from the students table so students can
--  be enrolled in multiple subjects independently.
--
--  NOTE: Already included in 001_initial_schema.sql.
--  This migration is a standalone no-op guard — safe to re-run.
-- ============================================================

CREATE TABLE IF NOT EXISTS student_subjects (
    id          INT UNSIGNED NOT NULL AUTO_INCREMENT,
    student_id  INT UNSIGNED NOT NULL,
    subject_id  INT UNSIGNED NOT NULL,
    enrolled_at DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    UNIQUE KEY uq_enrolment (student_id, subject_id),
    CONSTRAINT fk_ss_student_002 FOREIGN KEY (student_id)
        REFERENCES students(id) ON DELETE CASCADE,
    CONSTRAINT fk_ss_subject_002 FOREIGN KEY (subject_id)
        REFERENCES subjects(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
