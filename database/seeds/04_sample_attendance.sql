-- ============================================================
--  Seed 04 — Sample Attendance Records
--  Generates realistic attendance data for the past 4 weeks
--  so the analytics and prediction modules have something to
--  work with from day one.
--
--  Pattern:
--    Most students attend ~80% of classes.
--    CS2021005 (Karthik) has low attendance (~55%) — good for
--    testing at-risk detection and prediction.
-- ============================================================

USE smart_attendance;

-- Helper: insert one record safely (IGNORE skips duplicates)
-- Format: student_id ref, subject_id ref, date, slot, status, confidence

-- ── CS501 Operating Systems  (Mon/Wed/Fri 09:00-10:00) ───────────

-- Week 1
INSERT IGNORE INTO attendance_records (student_id, subject_id, session_date, session_slot, status, confidence)
SELECT s.id, sub.id, '2024-10-07', '09:00-10:00',
       IF(s.student_id = 'CS2021005', 'absent', 'present'),
       IF(s.student_id = 'CS2021005', NULL, ROUND(0.85 + RAND()*0.14, 4))
FROM students s, subjects sub
WHERE sub.subject_code = 'CS501' AND s.department = 'Computer Science';

INSERT IGNORE INTO attendance_records (student_id, subject_id, session_date, session_slot, status, confidence)
SELECT s.id, sub.id, '2024-10-09', '09:00-10:00',
       IF(s.student_id IN ('CS2021005','CS2021007'), 'absent', 'present'),
       IF(s.student_id IN ('CS2021005','CS2021007'), NULL, ROUND(0.85 + RAND()*0.14, 4))
FROM students s, subjects sub
WHERE sub.subject_code = 'CS501' AND s.department = 'Computer Science';

INSERT IGNORE INTO attendance_records (student_id, subject_id, session_date, session_slot, status, confidence)
SELECT s.id, sub.id, '2024-10-11', '09:00-10:00',
       IF(s.student_id = 'CS2021005', 'absent', 'present'),
       IF(s.student_id = 'CS2021005', NULL, ROUND(0.85 + RAND()*0.14, 4))
FROM students s, subjects sub
WHERE sub.subject_code = 'CS501' AND s.department = 'Computer Science';

-- Week 2
INSERT IGNORE INTO attendance_records (student_id, subject_id, session_date, session_slot, status, confidence)
SELECT s.id, sub.id, '2024-10-14', '09:00-10:00', 'present',
       ROUND(0.85 + RAND()*0.14, 4)
FROM students s, subjects sub
WHERE sub.subject_code = 'CS501' AND s.department = 'Computer Science';

INSERT IGNORE INTO attendance_records (student_id, subject_id, session_date, session_slot, status, confidence)
SELECT s.id, sub.id, '2024-10-16', '09:00-10:00',
       IF(s.student_id = 'CS2021005', 'absent', 'present'),
       IF(s.student_id = 'CS2021005', NULL, ROUND(0.85 + RAND()*0.14, 4))
FROM students s, subjects sub
WHERE sub.subject_code = 'CS501' AND s.department = 'Computer Science';

INSERT IGNORE INTO attendance_records (student_id, subject_id, session_date, session_slot, status, confidence)
SELECT s.id, sub.id, '2024-10-18', '09:00-10:00',
       IF(s.student_id IN ('CS2021005','CS2021003'), 'absent', 'present'),
       IF(s.student_id IN ('CS2021005','CS2021003'), NULL, ROUND(0.85 + RAND()*0.14, 4))
FROM students s, subjects sub
WHERE sub.subject_code = 'CS501' AND s.department = 'Computer Science';

-- NOTE: Additional weeks and subjects follow the same pattern.
-- Add more rows here when expanding test coverage.
-- A full generator script lives at: scripts/generate_seed_data.py
