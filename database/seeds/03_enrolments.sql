-- ============================================================
--  Seed 03 — Sample Enrolments
--  Enrols all CS students in CS subjects, IT students in IT subjects.
--  Uses subqueries to stay ID-independent.
-- ============================================================

USE smart_attendance;

-- CS students → CS subjects
INSERT IGNORE INTO student_subjects (student_id, subject_id)
SELECT s.id, sub.id
FROM   students s
JOIN   subjects sub ON sub.department = s.department AND sub.semester = s.semester
WHERE  s.department = 'Computer Science';

-- IT students → IT subjects
INSERT IGNORE INTO student_subjects (student_id, subject_id)
SELECT s.id, sub.id
FROM   students s
JOIN   subjects sub ON sub.department = s.department AND sub.semester = s.semester
WHERE  s.department = 'Information Technology';
