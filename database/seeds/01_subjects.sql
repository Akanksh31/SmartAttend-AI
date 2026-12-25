-- ============================================================
--  Seed 01 — Sample Subjects
--  Populates a realistic set of subjects for CS Semester 5.
--  Run after applying all migrations.
--
--  Usage:
--    mysql -u root -p smart_attendance < database/seeds/01_subjects.sql
-- ============================================================

USE smart_attendance;

INSERT IGNORE INTO subjects
    (subject_code, subject_name, department, semester, total_classes, faculty_name)
VALUES
    ('CS501', 'Operating Systems',           'Computer Science', 5, 45, 'Dr. Sharma'),
    ('CS502', 'Database Management Systems', 'Computer Science', 5, 45, 'Prof. Mehta'),
    ('CS503', 'Computer Networks',           'Computer Science', 5, 45, 'Dr. Patel'),
    ('CS504', 'Artificial Intelligence',     'Computer Science', 5, 40, 'Prof. Rao'),
    ('CS505', 'Software Engineering',        'Computer Science', 5, 40, 'Dr. Nair'),
    ('IT501', 'Web Technologies',            'Information Technology', 5, 40, 'Prof. Singh'),
    ('IT502', 'Cloud Computing',             'Information Technology', 5, 40, 'Dr. Gupta');
