-- ============================================================
--  Migration 001 — Initial Schema
--  Creates all core tables from scratch.
--
--  Apply:   python scripts/migrate.py up
--  Revert:  python scripts/migrate.py down 001
-- ============================================================

-- ── UP ────────────────────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS students (
    id              INT UNSIGNED    NOT NULL AUTO_INCREMENT,
    student_id      VARCHAR(20)     NOT NULL,
    name            VARCHAR(100)    NOT NULL,
    email           VARCHAR(120)    NOT NULL,
    phone           VARCHAR(15),
    department      VARCHAR(60)     NOT NULL,
    semester        TINYINT UNSIGNED NOT NULL,
    photo_path      VARCHAR(255),
    embedding_path  VARCHAR(255),
    is_active       TINYINT(1)      NOT NULL DEFAULT 1,
    created_at      DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at      DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP
                                    ON UPDATE CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    UNIQUE KEY uq_students_student_id (student_id),
    UNIQUE KEY uq_students_email      (email),
    INDEX idx_students_department_sem (department, semester)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS subjects (
    id              INT UNSIGNED    NOT NULL AUTO_INCREMENT,
    subject_code    VARCHAR(20)     NOT NULL,
    subject_name    VARCHAR(100)    NOT NULL,
    department      VARCHAR(60)     NOT NULL,
    semester        TINYINT UNSIGNED NOT NULL,
    total_classes   SMALLINT UNSIGNED NOT NULL DEFAULT 0,
    faculty_name    VARCHAR(100),
    is_active       TINYINT(1)      NOT NULL DEFAULT 1,
    created_at      DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    UNIQUE KEY uq_subjects_code (subject_code),
    INDEX idx_subjects_department_sem (department, semester)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS student_subjects (
    id          INT UNSIGNED NOT NULL AUTO_INCREMENT,
    student_id  INT UNSIGNED NOT NULL,
    subject_id  INT UNSIGNED NOT NULL,
    enrolled_at DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    UNIQUE KEY uq_enrolment (student_id, subject_id),
    CONSTRAINT fk_ss_student FOREIGN KEY (student_id)
        REFERENCES students(id) ON DELETE CASCADE,
    CONSTRAINT fk_ss_subject FOREIGN KEY (subject_id)
        REFERENCES subjects(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS attendance_records (
    id            INT UNSIGNED    NOT NULL AUTO_INCREMENT,
    student_id    INT UNSIGNED    NOT NULL,
    subject_id    INT UNSIGNED    NOT NULL,
    session_date  DATE            NOT NULL,
    session_slot  VARCHAR(20)     NOT NULL,
    status        ENUM('present','absent','late') NOT NULL DEFAULT 'present',
    confidence    FLOAT,
    is_spoofed    TINYINT(1)      NOT NULL DEFAULT 0,
    marked_at     DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    UNIQUE KEY uq_attendance_session
        (student_id, subject_id, session_date, session_slot),
    INDEX idx_ar_subject_date (subject_id, session_date),
    INDEX idx_ar_student      (student_id),
    CONSTRAINT fk_ar_student FOREIGN KEY (student_id)
        REFERENCES students(id) ON DELETE CASCADE,
    CONSTRAINT fk_ar_subject FOREIGN KEY (subject_id)
        REFERENCES subjects(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS attendance_predictions (
    id                      INT UNSIGNED NOT NULL AUTO_INCREMENT,
    student_id              INT UNSIGNED NOT NULL,
    subject_id              INT UNSIGNED NOT NULL,
    predicted_percentage    FLOAT        NOT NULL,
    risk_level              ENUM('low','medium','high') NOT NULL,
    prediction_type         ENUM('end_of_semester','trend','what_if') NOT NULL,
    what_if_classes_added   SMALLINT     NOT NULL DEFAULT 0,
    model_version           VARCHAR(20),
    created_at              DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    INDEX idx_ap_student_subject (student_id, subject_id),
    CONSTRAINT fk_ap_student FOREIGN KEY (student_id)
        REFERENCES students(id) ON DELETE CASCADE,
    CONSTRAINT fk_ap_subject FOREIGN KEY (subject_id)
        REFERENCES subjects(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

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

-- ── DOWN (rollback) ───────────────────────────────────────────────
-- Uncomment and run manually if you need to revert this migration.
--
-- SET FOREIGN_KEY_CHECKS = 0;
-- DROP TABLE IF EXISTS audit_log;
-- DROP TABLE IF EXISTS attendance_predictions;
-- DROP TABLE IF EXISTS attendance_records;
-- DROP TABLE IF EXISTS student_subjects;
-- DROP TABLE IF EXISTS subjects;
-- DROP TABLE IF EXISTS students;
-- SET FOREIGN_KEY_CHECKS = 1;
