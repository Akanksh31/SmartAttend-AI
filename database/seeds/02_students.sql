-- ============================================================
--  Seed 02 — Sample Students
--  Creates 10 test students for development and testing.
--
--  NOTE: photo_path and embedding_path are NULL here; they are
--  set during the registration module workflow.
-- ============================================================

USE smart_attendance;

INSERT IGNORE INTO students
    (student_id, name, email, phone, department, semester)
VALUES
    ('CS2021001', 'Aarav Sharma',    'aarav.sharma@college.edu',    '9876543201', 'Computer Science', 5),
    ('CS2021002', 'Priya Mehta',     'priya.mehta@college.edu',     '9876543202', 'Computer Science', 5),
    ('CS2021003', 'Rohan Patel',     'rohan.patel@college.edu',     '9876543203', 'Computer Science', 5),
    ('CS2021004', 'Sneha Reddy',     'sneha.reddy@college.edu',     '9876543204', 'Computer Science', 5),
    ('CS2021005', 'Karthik Nair',    'karthik.nair@college.edu',    '9876543205', 'Computer Science', 5),
    ('CS2021006', 'Ananya Singh',    'ananya.singh@college.edu',    '9876543206', 'Computer Science', 5),
    ('CS2021007', 'Vivek Gupta',     'vivek.gupta@college.edu',     '9876543207', 'Computer Science', 5),
    ('CS2021008', 'Meera Joshi',     'meera.joshi@college.edu',     '9876543208', 'Computer Science', 5),
    ('IT2021001', 'Arjun Verma',     'arjun.verma@college.edu',     '9876543209', 'Information Technology', 5),
    ('IT2021002', 'Divya Krishnan',  'divya.krishnan@college.edu',  '9876543210', 'Information Technology', 5);
