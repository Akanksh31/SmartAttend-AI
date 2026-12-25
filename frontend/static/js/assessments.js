/**
 * assessments.js
 * =========================================================================
 * Client controller for AI-Based Assessment & Assignment Management
 * Manages assignments, submissions, Random Forest ML analysis,
 * AI recommendations, and interactive Chart.js analytics.
 */

(function () {
  "use strict";

  // State
  let currentStudentId = null;
  let studentsList = [];
  let subjectsList = [];
  let assignmentsList = [];
  let chartFeatureImp = null;
  let chartTimeline = null;
  let chartSubjectPerf = null;
  let chartActualVsPred = null;

  // DOM Elements
  const selectActiveStudent = document.getElementById("select-active-student");
  const badgeStudentDept = document.getElementById("badge-student-dept");
  const badgeHistoricalAvg = document.getElementById("badge-historical-avg");
  const badgePredictedMarks = document.getElementById("badge-predicted-marks");
  const btnRefreshAll = document.getElementById("btn-refresh-all");
  const btnOpenCreateModal = document.getElementById("btn-open-create-modal");

  const filterAssignmentSubject = document.getElementById("filter-assignment-subject");
  const assignmentsGrid = document.getElementById("assignments-grid");
  const labelAssignmentCount = document.getElementById("label-assignment-count");

  const formSubmitAssignment = document.getElementById("form-submit-assignment");
  const submitAssignmentSelect = document.getElementById("submit-assignment-select");
  const submitFileInput = document.getElementById("submit-file-input");
  const submitTextInput = document.getElementById("submit-text-input");
  const submissionsTableBody = document.getElementById("submissions-table-body");
  const badgeSubmissionsCount = document.getElementById("badge-submissions-count");

  // Modals (lazily instantiated to protect against script order or missing globals)
  let modalCreateAssignment = null;
  let modalGradeSubmission = null;
  let modalViewAssignment = null;

  function getModalCreate() {
    if (!modalCreateAssignment && typeof bootstrap !== "undefined" && bootstrap.Modal) {
      const el = document.getElementById("modal-create-assignment");
      if (el) modalCreateAssignment = new bootstrap.Modal(el);
    }
    return modalCreateAssignment;
  }

  function getModalGrade() {
    if (!modalGradeSubmission && typeof bootstrap !== "undefined" && bootstrap.Modal) {
      const el = document.getElementById("modal-grade-submission");
      if (el) modalGradeSubmission = new bootstrap.Modal(el);
    }
    return modalGradeSubmission;
  }

  function getModalView() {
    if (!modalViewAssignment && typeof bootstrap !== "undefined" && bootstrap.Modal) {
      const el = document.getElementById("modal-view-assignment");
      if (el) modalViewAssignment = new bootstrap.Modal(el);
    }
    return modalViewAssignment;
  }

  const formCreateAssignment = document.getElementById("form-create-assignment");
  const createAsgnId = document.getElementById("create-asgn-id");
  const modalCreateHeading = document.getElementById("modal-create-heading");
  const btnSaveAssignment = document.getElementById("btn-save-assignment");
  const createAsgnSubject = document.getElementById("create-asgn-subject");
  const createAsgnTitle = document.getElementById("create-asgn-title");
  const createAsgnDesc = document.getElementById("create-asgn-desc");
  const createAsgnIssueDate = document.getElementById("create-asgn-issue-date");
  const createAsgnDeadline = document.getElementById("create-asgn-deadline");
  const createAsgnMaxMarks = document.getElementById("create-asgn-max-marks");
  const createAsgnTargetType = document.getElementById("create-asgn-target-type");
  const boxTargetStudent = document.getElementById("box-target-student");
  const createAsgnTargetStudent = document.getElementById("create-asgn-target-student");

  const formGradeSubmission = document.getElementById("form-grade-submission");
  const gradeSubmissionId = document.getElementById("grade-submission-id");
  const gradeModalStudentName = document.getElementById("grade-modal-student-name");
  const gradeModalAssignmentTitle = document.getElementById("grade-modal-assignment-title");
  const gradeModalMaxMarks = document.getElementById("grade-modal-max-marks");
  const gradeInputMarks = document.getElementById("grade-input-marks");
  const gradeInputFeedback = document.getElementById("grade-input-feedback");

  const viewModalTitle = document.getElementById("view-modal-title");
  const viewModalSubject = document.getElementById("view-modal-subject");
  const viewModalDeadline = document.getElementById("view-modal-deadline");
  const viewModalMaxMarks = document.getElementById("view-modal-max-marks");
  const viewModalDesc = document.getElementById("view-modal-desc");
  const viewModalSubmissionsCount = document.getElementById("view-modal-submissions-count");
  const viewModalSubmissionsBody = document.getElementById("view-modal-submissions-body");

  // Recommendations containers
  const containerAiRecommendations = document.getElementById("container-ai-recommendations");
  const containerRevisionPriorities = document.getElementById("container-revision-priorities");
  const containerStrengths = document.getElementById("container-strengths");
  const containerWeakSubjects = document.getElementById("container-weak-subjects");
  const containerWeakTopics = document.getElementById("container-weak-topics");

  // Performance KPI elements
  const kpiPredictedMarks = document.getElementById("kpi-predicted-marks");
  const kpiPredictedTier = document.getElementById("kpi-predicted-tier");
  const kpiHistoricalAvg = document.getElementById("kpi-historical-avg");
  const kpiTrendDir = document.getElementById("kpi-trend-dir");
  const kpiTrendVal = document.getElementById("kpi-trend-val");
  const kpiDataSource = document.getElementById("kpi-data-source");

  // ── Init ─────────────────────────────────────────────────────────────────
  async function init() {
    wireEvents();
    await Promise.all([loadStudents(), loadSubjects()]);
    if (currentStudentId) {
      loadAllStudentData(currentStudentId);
    }
  }

  function wireEvents() {
    if (selectActiveStudent) {
      selectActiveStudent.addEventListener("change", (e) => {
        currentStudentId = parseInt(e.target.value) || null;
        if (currentStudentId) {
          updateStudentHeaderBadge();
          loadAllStudentData(currentStudentId);
        }
      });
    }

    if (btnRefreshAll) {
      btnRefreshAll.addEventListener("click", () => {
        if (currentStudentId) loadAllStudentData(currentStudentId);
      });
    }

    if (btnOpenCreateModal) {
      btnOpenCreateModal.addEventListener("click", () => {
        if (formCreateAssignment) formCreateAssignment.reset();
        if (createAsgnId) createAsgnId.value = "";
        if (modalCreateHeading) modalCreateHeading.textContent = "Create New Assignment";
        if (btnSaveAssignment) btnSaveAssignment.textContent = "Save & Publish";
        if (boxTargetStudent) boxTargetStudent.classList.add("d-none");
        // Set default issue date = today, deadline = today + 7 days
        const today = new Date().toISOString().split("T")[0];
        const nextWeek = new Date(Date.now() + 7 * 86400000).toISOString().split("T")[0];
        createAsgnIssueDate.value = today;
        createAsgnDeadline.value = nextWeek;
        getModalCreate()?.show();
      });
    }

    if (createAsgnTargetType) {
      createAsgnTargetType.addEventListener("change", (e) => {
        if (e.target.value === "student") {
          boxTargetStudent.classList.remove("d-none");
        } else {
          boxTargetStudent.classList.add("d-none");
        }
      });
    }

    if (filterAssignmentSubject) {
      filterAssignmentSubject.addEventListener("change", () => {
        loadAssignments(filterAssignmentSubject.value);
      });
    }

    if (formCreateAssignment) {
      formCreateAssignment.addEventListener("submit", handleCreateAssignment);
    }

    if (formSubmitAssignment) {
      formSubmitAssignment.addEventListener("submit", handleSubmitAssignment);
    }

    if (formGradeSubmission) {
      formGradeSubmission.addEventListener("submit", handleGradeSubmission);
    }

    // Refresh charts on tab activation
    const tabButtons = document.querySelectorAll('#assessmentTabs button[data-bs-toggle="tab"]');
    tabButtons.forEach(btn => {
      btn.addEventListener("shown.bs.tab", () => {
        if (chartFeatureImp) chartFeatureImp.resize();
        if (chartTimeline) chartTimeline.resize();
        if (chartSubjectPerf) chartSubjectPerf.resize();
        if (chartActualVsPred) chartActualVsPred.resize();
      });
    });
  }

  // ── Data Loading ──────────────────────────────────────────────────────────
  async function loadStudents() {
    try {
      let res = await fetch("/api/assessment/students");
      if (!res.ok) {
        res = await fetch("/api/registration/students");
      }
      const json = await res.json();
      if (!res.ok || !json.success) {
        throw new Error(json.message || "Failed to retrieve student profiles");
      }

      studentsList = json.data || [];

      if (studentsList.length === 0) {
        if (selectActiveStudent) {
          selectActiveStudent.innerHTML = `<option value="">No registered students found</option>`;
        }
        if (createAsgnTargetStudent) {
          createAsgnTargetStudent.innerHTML = `<option value="">No students available</option>`;
        }
        if (assignmentsGrid) {
          assignmentsGrid.innerHTML = `
            <div class="col-12 text-center py-5">
              <i class="bi bi-people fs-1 text-muted"></i>
              <p class="text-muted mt-2">No registered students found in database.</p>
            </div>
          `;
        }
        if (labelAssignmentCount) {
          labelAssignmentCount.textContent = "0 assignments";
        }
        return;
      }

      if (selectActiveStudent) {
        selectActiveStudent.innerHTML = studentsList.map(s => {
          return `<option value="${s.id}">${escapeHtml(s.name)} [${escapeHtml(s.student_id)}]</option>`;
        }).join("");
      }

      if (createAsgnTargetStudent) {
        createAsgnTargetStudent.innerHTML = `<option value="">Select student...</option>` + studentsList.map(s => {
          return `<option value="${s.id}">${escapeHtml(s.name)} (${escapeHtml(s.student_id)})</option>`;
        }).join("");
      }

      currentStudentId = studentsList[0].id;
      if (selectActiveStudent) {
        selectActiveStudent.value = currentStudentId;
      }
      updateStudentHeaderBadge();
    } catch (err) {
      console.error("Could not load students:", err);
      if (selectActiveStudent) {
        selectActiveStudent.innerHTML = `<option value="">Failed to load student profiles</option>`;
      }
      if (assignmentsGrid) {
        assignmentsGrid.innerHTML = `
          <div class="col-12 text-center text-danger py-4">
            <i class="bi bi-exclamation-triangle fs-1"></i>
            <p class="mt-2 mb-0">Failed to load student profiles: ${escapeHtml(err.message)}</p>
          </div>
        `;
      }
      if (labelAssignmentCount) {
        labelAssignmentCount.textContent = "Error loading profiles";
      }
    }
  }

  async function loadSubjects() {
    try {
      let res = await fetch("/api/assessment/subjects");
      if (!res.ok) {
        res = await fetch("/api/subjects");
      }
      const json = await res.json();
      if (!res.ok || !json.success) return;
      subjectsList = json.data || [];

      const opts = subjectsList.map(s => {
        return `<option value="${s.id}">${escapeHtml(s.subject_code)} – ${escapeHtml(s.subject_name)}</option>`;
      }).join("");

      if (filterAssignmentSubject) {
        filterAssignmentSubject.innerHTML = `<option value="">All Subjects</option>` + opts;
      }
      if (createAsgnSubject) {
        createAsgnSubject.innerHTML = `<option value="">Select subject...</option>` + opts;
      }
    } catch (err) {
      console.warn("Could not load subjects:", err);
    }
  }

  function updateStudentHeaderBadge() {
    const student = studentsList.find(s => s.id === currentStudentId);
    if (student && badgeStudentDept) {
      badgeStudentDept.textContent = `Dept: ${student.department || 'CSE'}`;
    }
  }

  async function loadAllStudentData(studentId) {
    await Promise.all([
      loadAssignments(filterAssignmentSubject ? filterAssignmentSubject.value : ""),
      loadPerformanceAnalysis(studentId),
      loadRecommendations(studentId),
      loadAnalytics(studentId),
    ]);
  }

  // ── TAB 1: Assignments ───────────────────────────────────────────────────
  async function loadAssignments(subjectFilter = "") {
    try {
      let url = `/api/assessment/assignments?student_id=${currentStudentId || ''}`;
      if (subjectFilter) url += `&subject_id=${subjectFilter}`;

      const res = await fetch(url);
      const json = await res.json();
      if (!res.ok || !json.success) throw new Error(json.message);

      assignmentsList = json.data || [];
      renderAssignmentsGrid(assignmentsList);
      updateSubmitAssignmentSelect(assignmentsList);

      if (labelAssignmentCount) {
        labelAssignmentCount.textContent = `Showing ${assignmentsList.length} assignment(s)`;
      }
    } catch (err) {
      console.error("Error loading assignments:", err);
      assignmentsGrid.innerHTML = `<div class="col-12 text-center text-danger py-4">Failed to load assignments: ${escapeHtml(err.message)}</div>`;
    }
  }

  function renderAssignmentsGrid(assignments) {
    if (!assignments || assignments.length === 0) {
      assignmentsGrid.innerHTML = `
        <div class="col-12 text-center py-5">
          <i class="bi bi-journal-x fs-1 text-muted"></i>
          <p class="text-muted mt-2">No assignments found for the selected criteria.</p>
        </div>
      `;
      return;
    }

    assignmentsGrid.innerHTML = assignments.map(a => {
      const statusBadge = getStatusBadge(a.student_status);
      const isOverdue = a.student_status === "overdue";
      const isGraded = a.student_status === "graded";
      const isSubmitted = a.student_status === "submitted" || a.student_status === "resubmitted";

      let marksPill = "";
      if (a.student_submission && a.student_submission.marks_awarded != null) {
        marksPill = `<span class="badge bg-success-subtle text-success border border-success-subtle ms-2">Score: ${a.student_submission.marks_awarded} / ${a.max_marks}</span>`;
      }

      return `
        <div class="col-md-6 col-lg-4">
          <div class="card border-0 shadow-sm h-100 assessment-card">
            <div class="card-body">
              <div class="d-flex justify-content-between align-items-start mb-2">
                <span class="badge bg-primary-subtle text-primary border border-primary-subtle">${escapeHtml(a.subject_code || 'General')}</span>
                <div>${statusBadge} ${marksPill}</div>
              </div>
              <h5 class="fw-bold text-dark mb-1">${escapeHtml(a.title)}</h5>
              <p class="text-muted small mb-3 text-truncate-2" style="min-height: 38px;">${escapeHtml(a.description || 'No description provided.')}</p>
              
              <div class="p-2 rounded bg-light border mb-3 small">
                <div class="d-flex justify-content-between text-muted mb-1">
                  <span><i class="bi bi-calendar-event me-1"></i>Deadline:</span>
                  <strong class="${isOverdue ? 'text-danger' : 'text-dark'}">${escapeHtml(a.deadline)}</strong>
                </div>
                <div class="d-flex justify-content-between text-muted">
                  <span><i class="bi bi-award me-1"></i>Maximum Marks:</span>
                  <strong class="text-dark">${a.max_marks} pts</strong>
                </div>
              </div>

              <div class="d-flex justify-content-between align-items-center gap-2 pt-2 border-top">
                <button type="button" class="btn btn-outline-primary btn-sm flex-grow-1 btn-view-assignment" data-asgn-id="${a.id}">
                  <i class="bi bi-eye me-1"></i>Details
                </button>
                <button type="button" class="btn btn-outline-secondary btn-sm btn-edit-assignment" data-asgn-id="${a.id}" title="Edit Assignment">
                  <i class="bi bi-pencil"></i>
                </button>
                <button type="button" class="btn btn-outline-danger btn-sm btn-delete-assignment" data-asgn-id="${a.id}" title="Delete Assignment">
                  <i class="bi bi-trash"></i>
                </button>
              </div>
            </div>
          </div>
        </div>
      `;
    }).join("");

    // Wire assignment card buttons
    assignmentsGrid.querySelectorAll(".btn-view-assignment").forEach(btn => {
      btn.addEventListener("click", () => {
        const id = parseInt(btn.getAttribute("data-asgn-id"));
        openViewAssignmentModal(id);
      });
    });

    assignmentsGrid.querySelectorAll(".btn-edit-assignment").forEach(btn => {
      btn.addEventListener("click", () => {
        const id = parseInt(btn.getAttribute("data-asgn-id"));
        const asgn = assignmentsList.find(x => x.id === id);
        if (asgn) openEditAssignmentModal(asgn);
      });
    });

    assignmentsGrid.querySelectorAll(".btn-delete-assignment").forEach(btn => {
      btn.addEventListener("click", () => {
        const id = parseInt(btn.getAttribute("data-asgn-id"));
        handleDeleteAssignment(id);
      });
    });
  }

  function updateSubmitAssignmentSelect(assignments) {
    if (!submitAssignmentSelect) return;
    submitAssignmentSelect.innerHTML = `<option value="">Choose an assignment...</option>` +
      assignments.map(a => {
        return `<option value="${a.id}">[${escapeHtml(a.subject_code || 'General')}] ${escapeHtml(a.title)} (Due: ${a.deadline})</option>`;
      }).join("");
  }

  function getStatusBadge(status) {
    const s = String(status || "pending").toLowerCase();
    if (s === "graded") return `<span class="badge badge-graded"><i class="bi bi-check-circle me-1"></i>Graded</span>`;
    if (s === "submitted" || s === "resubmitted") return `<span class="badge badge-submitted"><i class="bi bi-clock-history me-1"></i>Submitted</span>`;
    if (s === "overdue") return `<span class="badge badge-overdue"><i class="bi bi-exclamation-circle me-1"></i>Overdue</span>`;
    return `<span class="badge badge-pending"><i class="bi bi-hourglass-split me-1"></i>Pending</span>`;
  }

  // ── TAB 2: Submissions & Grading ─────────────────────────────────────────
  async function openViewAssignmentModal(assignmentId) {
    try {
      const res = await fetch(`/api/assessment/assignments/${assignmentId}?student_id=${currentStudentId || ''}`);
      const json = await res.json();
      if (!res.ok || !json.success) throw new Error(json.message);

      const a = json.data;
      viewModalTitle.textContent = a.title;
      viewModalSubject.textContent = a.subject_name ? `${a.subject_code}: ${a.subject_name}` : a.subject_code;
      viewModalDeadline.textContent = a.deadline;
      viewModalMaxMarks.textContent = a.max_marks;
      viewModalDesc.textContent = a.description || "No description provided.";
      viewModalSubmissionsCount.textContent = (a.submissions || []).length;

      const subs = a.submissions || [];
      if (subs.length === 0) {
        viewModalSubmissionsBody.innerHTML = `<tr><td colspan="5" class="text-center text-muted py-3">No student submissions recorded for this assignment yet.</td></tr>`;
      } else {
        viewModalSubmissionsBody.innerHTML = subs.map(sub => {
          const fileLink = sub.file_name ? `<a href="/api/assessment/submissions/download/${sub.id}" class="text-primary fw-semibold"><i class="bi bi-file-earmark-arrow-down me-1"></i>Download</a>` : `<span class="text-muted">Text answer only</span>`;
          const marksDisp = sub.marks_awarded != null ? `<strong>${sub.marks_awarded}</strong> / ${a.max_marks}` : `<span class="text-muted">Not graded</span>`;

          return `
            <tr>
              <td><strong>${escapeHtml(sub.student_name || 'Student')}</strong> <span class="text-muted">(${escapeHtml(sub.student_code || '')})</span></td>
              <td>${getStatusBadge(sub.status)}</td>
              <td>${marksDisp}</td>
              <td>${fileLink}</td>
              <td>
                <button type="button" class="btn btn-sm btn-outline-success py-0 px-2 btn-open-grade" data-sub-id="${sub.id}" data-student="${escapeHtml(sub.student_name)}" data-asgn="${escapeHtml(a.title)}" data-max="${a.max_marks}">
                  <i class="bi bi-award me-1"></i>Grade
                </button>
              </td>
            </tr>
          `;
        }).join("");

        viewModalSubmissionsBody.querySelectorAll(".btn-open-grade").forEach(b => {
          b.addEventListener("click", () => {
            getModalView()?.hide();
            openGradeModal(
              parseInt(b.getAttribute("data-sub-id")),
              b.getAttribute("data-student"),
              b.getAttribute("data-asgn"),
              parseFloat(b.getAttribute("data-max"))
            );
          });
        });
      }

      getModalView()?.show();
    } catch (err) {
      alert("Could not load assignment details: " + err.message);
    }
  }

  function openGradeModal(submissionId, studentName, asgnTitle, maxMarks) {
    gradeSubmissionId.value = submissionId;
    gradeModalStudentName.textContent = studentName || "Student";
    gradeModalAssignmentTitle.textContent = asgnTitle || "Assignment";
    gradeModalMaxMarks.textContent = maxMarks || 100;
    gradeInputMarks.max = maxMarks || 100;
    gradeInputMarks.value = "";
    gradeInputFeedback.value = "";
    getModalGrade()?.show();
  }

  async function handleGradeSubmission(e) {
    e.preventDefault();
    const subId = parseInt(gradeSubmissionId.value);
    const marks = parseFloat(gradeInputMarks.value);
    const feedback = gradeInputFeedback.value;

    try {
      const res = await fetch(`/api/assessment/submissions/${subId}/grade`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ marks_awarded: marks, feedback: feedback, graded_by: "Faculty" }),
      });
      const json = await res.json();
      if (!res.ok || !json.success) throw new Error(json.message);

      getModalGrade()?.hide();
      alert("Submission successfully graded!");
      if (currentStudentId) loadAllStudentData(currentStudentId);
    } catch (err) {
      alert("Failed to grade submission: " + err.message);
    }
  }

  function openEditAssignmentModal(asgn) {
    if (!asgn) return;
    if (formCreateAssignment) formCreateAssignment.reset();
    if (createAsgnId) createAsgnId.value = asgn.id;
    if (modalCreateHeading) modalCreateHeading.textContent = "Edit Assignment";
    if (btnSaveAssignment) btnSaveAssignment.textContent = "Save Changes";
    if (createAsgnSubject) createAsgnSubject.value = asgn.subject_id;
    if (createAsgnTitle) createAsgnTitle.value = asgn.title || "";
    if (createAsgnDesc) createAsgnDesc.value = asgn.description || "";
    if (createAsgnIssueDate) createAsgnIssueDate.value = asgn.issue_date || "";
    if (createAsgnDeadline) createAsgnDeadline.value = asgn.deadline || "";
    if (createAsgnMaxMarks) createAsgnMaxMarks.value = asgn.max_marks || 100;
    if (createAsgnTargetType) {
      createAsgnTargetType.value = asgn.target_type || "all";
      if (asgn.target_type === "student") {
        if (boxTargetStudent) boxTargetStudent.classList.remove("d-none");
        if (createAsgnTargetStudent) createAsgnTargetStudent.value = asgn.target_student_id || "";
      } else {
        if (boxTargetStudent) boxTargetStudent.classList.add("d-none");
      }
    }
    getModalCreate()?.show();
  }

  async function handleCreateAssignment(e) {
    e.preventDefault();
    const editingId = createAsgnId ? createAsgnId.value : "";
    const isEdit = Boolean(editingId);

    const payload = {
      subject_id: parseInt(createAsgnSubject.value),
      title: createAsgnTitle.value.trim(),
      description: createAsgnDesc.value.trim(),
      issue_date: createAsgnIssueDate.value,
      deadline: createAsgnDeadline.value,
      max_marks: parseFloat(createAsgnMaxMarks.value || 100),
      target_type: createAsgnTargetType.value,
      target_student_id: createAsgnTargetType.value === "student" ? parseInt(createAsgnTargetStudent.value) : null,
    };

    try {
      const url = isEdit ? `/api/assessment/assignments/${editingId}` : "/api/assessment/assignments";
      const method = isEdit ? "PUT" : "POST";
      const res = await fetch(url, {
        method: method,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const json = await res.json();
      if (!res.ok || !json.success) throw new Error(json.message);

      formCreateAssignment.reset();
      if (createAsgnId) createAsgnId.value = "";
      getModalCreate()?.hide();
      alert(isEdit ? "Assignment successfully updated!" : "Assignment successfully created!");
      loadAssignments(filterAssignmentSubject ? filterAssignmentSubject.value : "");
    } catch (err) {
      alert((isEdit ? "Could not update assignment: " : "Could not create assignment: ") + err.message);
    }
  }

  async function handleDeleteAssignment(assignmentId) {
    if (!confirm("Are you sure you want to delete this assignment and all associated student submissions?")) {
      return;
    }
    try {
      const res = await fetch(`/api/assessment/assignments/${assignmentId}`, { method: "DELETE" });
      const json = await res.json();
      if (!res.ok || !json.success) throw new Error(json.message);

      alert("Assignment deleted successfully.");
      loadAssignments(filterAssignmentSubject ? filterAssignmentSubject.value : "");
    } catch (err) {
      alert("Failed to delete assignment: " + err.message);
    }
  }

  async function handleSubmitAssignment(e) {
    e.preventDefault();
    const asgnId = submitAssignmentSelect.value;
    if (!asgnId) {
      alert("Please select an assignment to submit.");
      return;
    }

    const formData = new FormData();
    formData.append("student_id", currentStudentId);
    if (submitTextInput.value.trim()) {
      formData.append("submission_text", submitTextInput.value.trim());
    }
    if (submitFileInput.files && submitFileInput.files[0]) {
      formData.append("file", submitFileInput.files[0]);
    }

    try {
      const res = await fetch(`/api/assessment/assignments/${asgnId}/submit`, {
        method: "POST",
        body: formData,
      });
      const json = await res.json();
      if (!res.ok || !json.success) throw new Error(json.message);

      alert("Assignment submitted successfully!");
      formSubmitAssignment.reset();
      loadAllStudentData(currentStudentId);
    } catch (err) {
      alert("Failed to submit assignment: " + err.message);
    }
  }

  // ── TAB 3: ML Performance Analysis ───────────────────────────────────────
  async function loadPerformanceAnalysis(studentId) {
    try {
      const res = await fetch(`/api/assessment/student/${studentId}/performance`);
      const json = await res.json();
      if (!res.ok || !json.success) throw new Error(json.message);

      const data = json.data;
      if (kpiPredictedMarks) kpiPredictedMarks.textContent = `${data.predicted_marks}%`;
      if (badgePredictedMarks) badgePredictedMarks.textContent = `Predicted: ${data.predicted_marks}%`;
      if (kpiHistoricalAvg) kpiHistoricalAvg.textContent = `${data.historical_average}%`;
      if (badgeHistoricalAvg) badgeHistoricalAvg.textContent = `Avg Marks: ${data.historical_average}%`;

      if (kpiTrendDir) {
        kpiTrendDir.textContent = capitalize(data.trend_direction);
        kpiTrendDir.className = data.trend_direction === "improving" ? "fw-bold text-success mb-0" :
          (data.trend_direction === "declining" ? "fw-bold text-danger mb-0" : "fw-bold text-dark mb-0");
      }

      if (kpiTrendVal) {
        const sign = data.trend_value > 0 ? "+" : "";
        kpiTrendVal.textContent = `${sign}${data.trend_value}%`;
      }

      if (kpiDataSource) {
        kpiDataSource.textContent = data.is_synthetic ?
          "Source: Baseline Synthesized Patterns" : "Source: Real Student Assessment Records";
        kpiDataSource.className = data.is_synthetic ? "text-warning small mt-1" : "text-success small mt-1";
      }

      renderFeatureImportanceChart(data.influencing_factors || []);
    } catch (err) {
      console.warn("Could not load ML performance analysis:", err);
      if (kpiPredictedMarks) kpiPredictedMarks.textContent = "--%";
      if (badgePredictedMarks) badgePredictedMarks.textContent = "Predicted: --%";
      if (kpiHistoricalAvg) kpiHistoricalAvg.textContent = "--%";
      if (badgeHistoricalAvg) badgeHistoricalAvg.textContent = "Avg Marks: --%";
      if (kpiDataSource) kpiDataSource.textContent = "Data unavailable";
    }
  }

  function renderFeatureImportanceChart(factors) {
    const ctx = document.getElementById("chart-feature-importance");
    if (!ctx) return;

    const labels = factors.map(f => f.factor_name);
    const dataVals = factors.map(f => f.importance_pct);

    if (chartFeatureImp) chartFeatureImp.destroy();

    chartFeatureImp = new Chart(ctx, {
      type: "bar",
      data: {
        labels: labels,
        datasets: [{
          label: "Importance Weight (%)",
          data: dataVals,
          backgroundColor: [
            "#0d6efd", "#0dcaf0", "#198754", "#ffc107", "#6f42c1", "#fd7e14", "#d63384"
          ],
          borderRadius: 6,
        }]
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (context) => ` Influence: ${context.parsed.x}% on final marks`
            }
          }
        },
        scales: {
          x: {
            beginAtZero: true,
            max: Math.max(...dataVals, 40) + 5,
            ticks: { callback: v => `${v}%` }
          }
        }
      }
    });
  }

  // ── TAB 4: AI Assessment Recommendations ──────────────────────────────────
  async function loadRecommendations(studentId) {
    try {
      const res = await fetch(`/api/assessment/student/${studentId}/recommendations`);
      const json = await res.json();
      if (!res.ok || !json.success) throw new Error(json.message);

      const data = json.data;

      // 1. Core AI Recommendations
      if (containerAiRecommendations) {
        const recs = data.recommendations || [];
        if (recs.length === 0) {
          containerAiRecommendations.innerHTML = `<div class="text-muted small py-2">No recommendations available.</div>`;
        } else {
          containerAiRecommendations.innerHTML = recs.map(r => {
            return `
              <div class="alert alert-light border border-primary-subtle d-flex align-items-start gap-2 mb-2 p-3 rounded">
                <i class="bi bi-stars text-primary fs-5 mt-1"></i>
                <div class="small text-dark">${escapeHtml(r)}</div>
              </div>
            `;
          }).join("");
        }
      }

      // 2. Revision Priorities
      if (containerRevisionPriorities) {
        const priors = data.revision_priorities || [];
        if (priors.length === 0) {
          containerRevisionPriorities.innerHTML = `<div class="text-muted small py-2">No critical revision priorities detected.</div>`;
        } else {
          containerRevisionPriorities.innerHTML = priors.map(p => {
            return `
              <div class="d-flex justify-content-between align-items-center p-2 rounded bg-light border mb-2">
                <div>
                  <span class="badge bg-danger me-2">${escapeHtml(p.priority)} Priority</span>
                  <strong class="text-dark">${escapeHtml(p.item)}</strong>
                  <div class="text-muted small mt-1">${escapeHtml(p.detail)}</div>
                </div>
              </div>
            `;
          }).join("");
        }
      }

      // 3. Strengths
      if (containerStrengths) {
        const strengths = data.strengths || [];
        if (strengths.length === 0) {
          containerStrengths.innerHTML = `<div class="text-muted small py-1">No subjects &ge; 75% average recorded yet.</div>`;
        } else {
          containerStrengths.innerHTML = strengths.map(s => {
            return `
              <div class="d-flex justify-content-between align-items-center p-2 rounded bg-success-subtle border border-success-subtle mb-2">
                <span class="fw-semibold text-success"><i class="bi bi-check-circle me-1"></i>${escapeHtml(s.subject)}</span>
                <span class="badge bg-success">${s.average_pct}% Avg</span>
              </div>
            `;
          }).join("");
        }
      }

      // 4. Low-Scoring Subjects
      if (containerWeakSubjects) {
        const weakSubjs = data.weaknesses || [];
        if (weakSubjs.length === 0) {
          containerWeakSubjects.innerHTML = `<div class="text-muted small py-1">All subjects currently maintaining satisfactory averages (&ge; 60%).</div>`;
        } else {
          containerWeakSubjects.innerHTML = weakSubjs.map(w => {
            return `
              <div class="d-flex justify-content-between align-items-center p-2 rounded bg-danger-subtle border border-danger-subtle mb-2">
                <span class="fw-semibold text-danger"><i class="bi bi-exclamation-triangle me-1"></i>${escapeHtml(w.subject)}</span>
                <span class="badge bg-danger">${w.average_pct}% Avg</span>
              </div>
            `;
          }).join("");
        }
      }

      // 5. Weak Topics
      if (containerWeakTopics) {
        const weakTops = data.weak_topics || [];
        if (weakTops.length === 0) {
          containerWeakTopics.innerHTML = `<div class="text-muted small py-1">No specific topic vulnerabilities identified.</div>`;
        } else {
          containerWeakTopics.innerHTML = weakTops.map(t => {
            const badgeClass = t.severity === "Critical" ? "bg-danger" : "bg-warning text-dark";
            return `
              <div class="d-flex justify-content-between align-items-center p-2 rounded bg-light border mb-2">
                <div>
                  <div class="fw-semibold text-dark">${escapeHtml(t.topic)}</div>
                  <span class="badge ${badgeClass} small mt-1">${escapeHtml(t.severity)}</span>
                </div>
                <div class="text-end">
                  <span class="fw-bold text-dark">${t.average_score}%</span>
                  <div class="text-muted small">Topic Avg</div>
                </div>
              </div>
            `;
          }).join("");
        }
      }

    } catch (err) {
      console.warn("Could not load recommendations:", err);
      if (containerAiRecommendations) {
        containerAiRecommendations.innerHTML = `<div class="text-muted small py-2">Recommendations currently unavailable.</div>`;
      }
      if (containerRevisionPriorities) {
        containerRevisionPriorities.innerHTML = `<div class="text-muted small py-2">No revision priorities available.</div>`;
      }
      if (containerStrengths) {
        containerStrengths.innerHTML = `<div class="text-muted small py-1">No data available.</div>`;
      }
      if (containerWeakSubjects) {
        containerWeakSubjects.innerHTML = `<div class="text-muted small py-1">No data available.</div>`;
      }
      if (containerWeakTopics) {
        containerWeakTopics.innerHTML = `<div class="text-muted small py-1">No data available.</div>`;
      }
    }
  }

  // ── TAB 5: Assessment Analytics ──────────────────────────────────────────
  async function loadAnalytics(studentId) {
    try {
      const res = await fetch(`/api/assessment/analytics?student_id=${studentId}`);
      const json = await res.json();
      if (!res.ok || !json.success) throw new Error(json.message);

      const data = json.data;

      // Populate Submissions Table in Tab 2
      renderSubmissionsTable(data.timeline_trends || []);

      // Render Charts
      renderSubjectPerformanceChart(data.subject_performance || []);
      renderPerformanceTimelineChart(data.timeline_trends || []);
      renderActualVsPredictedChart(data.predicted_vs_actual || []);
    } catch (err) {
      console.warn("Could not load analytics:", err);
      if (submissionsTableBody) {
        submissionsTableBody.innerHTML = `<tr><td colspan="6" class="text-center text-muted py-4">Analytics data currently unavailable.</td></tr>`;
      }
    }
  }

  function renderSubmissionsTable(timeline) {
    if (!submissionsTableBody) return;
    if (!timeline || timeline.length === 0) {
      submissionsTableBody.innerHTML = `<tr><td colspan="6" class="text-center text-muted py-4">No completed assessments or submissions recorded.</td></tr>`;
      if (badgeSubmissionsCount) badgeSubmissionsCount.textContent = "0 items";
      return;
    }

    if (badgeSubmissionsCount) badgeSubmissionsCount.textContent = `${timeline.length} items`;

    submissionsTableBody.innerHTML = timeline.map(item => {
      const isGood = item.score >= 70;
      const scoreBadge = `<span class="badge ${isGood ? 'bg-success' : 'bg-warning text-dark'}">${item.score}%</span>`;

      return `
        <tr>
          <td><strong class="text-dark">${escapeHtml(item.title)}</strong></td>
          <td><span class="badge bg-light text-dark border">${escapeHtml(item.subject_code)}</span></td>
          <td><span class="badge badge-graded text-capitalize">${escapeHtml(item.type)}</span></td>
          <td>${scoreBadge}</td>
          <td><span class="text-muted small">Graded & Verified</span></td>
          <td>
            <span class="text-muted small"><i class="bi bi-calendar3 me-1"></i>${item.date}</span>
          </td>
        </tr>
      `;
    }).join("");
  }

  function renderSubjectPerformanceChart(subjs) {
    const ctx = document.getElementById("chart-subject-performance");
    if (!ctx) return;

    const labels = subjs.map(s => s.subject_code);
    const dataVals = subjs.map(s => s.average);

    if (chartSubjectPerf) chartSubjectPerf.destroy();

    chartSubjectPerf = new Chart(ctx, {
      type: "bar",
      data: {
        labels: labels,
        datasets: [{
          label: "Subject Average (%)",
          data: dataVals,
          backgroundColor: dataVals.map(v => v >= 75 ? "#198754" : (v < 60 ? "#dc3545" : "#0d6efd")),
          borderRadius: 6,
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: {
            beginAtZero: true,
            max: 100,
            ticks: { callback: v => `${v}%` }
          }
        }
      }
    });
  }

  function renderPerformanceTimelineChart(timeline) {
    const ctx = document.getElementById("chart-performance-timeline");
    if (!ctx) return;

    const labels = timeline.map(t => t.date);
    const dataVals = timeline.map(t => t.score);

    if (chartTimeline) chartTimeline.destroy();

    chartTimeline = new Chart(ctx, {
      type: "line",
      data: {
        labels: labels,
        datasets: [{
          label: "Assessment Score (%)",
          data: dataVals,
          borderColor: "#0d6efd",
          backgroundColor: "rgba(13, 110, 253, 0.1)",
          fill: true,
          tension: 0.3,
          pointBackgroundColor: "#0d6efd",
          pointRadius: 5,
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: {
            beginAtZero: true,
            max: 100,
            ticks: { callback: v => `${v}%` }
          }
        }
      }
    });
  }

  function renderActualVsPredictedChart(pairs) {
    const ctx = document.getElementById("chart-actual-vs-predicted");
    if (!ctx) return;

    const labels = pairs.map((p, idx) => `Test ${idx + 1}`);
    const actualData = pairs.map(p => p.actual_marks);
    const predData = pairs.map(p => p.predicted_marks);

    if (chartActualVsPred) chartActualVsPred.destroy();

    chartActualVsPred = new Chart(ctx, {
      type: "bar",
      data: {
        labels: labels,
        datasets: [
          {
            label: "Actual Marks (%)",
            data: actualData,
            backgroundColor: "#198754",
            borderRadius: 4,
          },
          {
            label: "Predicted Marks (%)",
            data: predData,
            backgroundColor: "#0d6efd",
            borderRadius: 4,
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: {
            beginAtZero: true,
            max: 100,
            ticks: { callback: v => `${v}%` }
          }
        }
      }
    });
  }

  // ── Helpers ──────────────────────────────────────────────────────────────
  function escapeHtml(str) {
    if (str == null) return "";
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  function capitalize(str) {
    if (!str) return "";
    return str.charAt(0).toUpperCase() + str.slice(1);
  }

  // Bootstrap initialization
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
