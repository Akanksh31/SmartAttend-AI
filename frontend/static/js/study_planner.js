/**
 * AI Study Planner Frontend Controller
 * ====================================
 * Restored Clean & Simple Study Planner with Automatic Makeup Scheduling:
 *  - Dynamically loads subjects from database into simple subject cards.
 *  - Configures daily study hours, session length, breaks, and generates conflict-free timetables.
 *  - Automatic Makeup Study Scheduling: when a student misses a lecture, the missed topic
 *    is placed in a suitable study slot and marked with a clean "Makeup Session" badge.
 *  - Displays a simple notification explaining why the timetable was adjusted.
 *  - Displays a compact "Missed Topics / Makeup Sessions" section with Mark Completed action.
 */

"use strict";

document.addEventListener("DOMContentLoaded", () => {
  // Elements - Form & Subject Configuration
  const subjectsLoading = document.getElementById("subjects-loading");
  const subjectsContainer = document.getElementById("subjects-container");
  const noSubjectsAlert = document.getElementById("no-subjects-alert");
  const btnSelectAll = document.getElementById("btn-select-all-subjects");

  const studentSelect = document.getElementById("student-select");
  const badgeAttendancePct = document.getElementById("badge-attendance-pct");
  const badgeMissedAlert = document.getElementById("badge-missed-alert");

  const makeupAlertBanner = document.getElementById("makeup-alert-banner");
  const makeupAlertMessage = document.getElementById("makeup-alert-message");
  const makeupSessionsCard = document.getElementById("makeup-sessions-card");
  const makeupPendingCount = document.getElementById("makeup-pending-count");
  const makeupTopicsList = document.getElementById("makeup-topics-list");

  const fieldDailyHours = document.getElementById("field-daily-hours");
  const fieldSessionDur = document.getElementById("field-session-dur");
  const fieldBreakDur = document.getElementById("field-break-dur");
  const fieldStartTime = document.getElementById("field-start-time");
  const fieldEndTime = document.getElementById("field-end-time");

  const btnGeneratePlan = document.getElementById("btn-generate-plan");
  const btnResetForm = document.getElementById("btn-reset-form");
  const btnPrintTimetable = document.getElementById("btn-print-timetable");
  const btnExportText = document.getElementById("btn-export-text");

  const errorAlert = document.getElementById("planner-error-alert");
  const errorTitle = document.getElementById("planner-error-title");
  const errorMessage = document.getElementById("planner-error-message");
  const warningsContainer = document.getElementById("planner-warnings-container");

  const emptyState = document.getElementById("planner-empty-state");
  const loadingState = document.getElementById("planner-loading-state");
  const resultsContainer = document.getElementById("planner-results-container");

  const statStudyTime = document.getElementById("stat-study-time");
  const statSessionsCount = document.getElementById("stat-sessions-count");
  const statBreakTime = document.getElementById("stat-break-time");
  const statEndTime = document.getElementById("stat-end-time");

  const timetableTbody = document.getElementById("timetable-tbody");
  const rankedSubjectsContainer = document.getElementById("ranked-subjects-container");
  const printDateDisplay = document.getElementById("print-date-display");

  let fetchedSubjects = [];
  let fetchedStudents = [];
  let currentStudentId = null;
  let currentStudentPlan = null;
  let latestPlanResult = null;

  // Initialize today's date for display
  const today = new Date();
  const todayStr = today.toISOString().split("T")[0];
  if (printDateDisplay) {
    printDateDisplay.textContent = `Generated on ${today.toLocaleDateString(undefined, {
      weekday: "long",
      year: "numeric",
      month: "long",
      day: "numeric",
    })}`;
  }

  // Helper: Escape HTML
  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // Helper: Format minutes into "Xh Ym"
  function formatMinutes(totalMins) {
    if (!totalMins || totalMins <= 0) return "0m";
    const h = Math.floor(totalMins / 60);
    const m = totalMins % 60;
    if (h > 0 && m > 0) return `${h}h ${m}m`;
    if (h > 0) return `${h}h`;
    return `${m}m`;
  }

  // Helper: Future date string
  function getFutureDateStr(daysOffset) {
    const d = new Date();
    d.setDate(d.getDate() + daysOffset);
    return d.toISOString().split("T")[0];
  }

  // ── 1. Fetch Students & Initialize ──────────────────────────────────────
  async function init() {
    await loadSubjects();
    await loadStudents();
    wireEvents();
  }

  // ── 2. Load Subjects from DB ────────────────────────────────────────────
  async function loadSubjects() {
    try {
      subjectsLoading.classList.remove("d-none");
      subjectsContainer.classList.add("d-none");
      noSubjectsAlert.classList.add("d-none");

      const res = await fetch("/api/study-planner/subjects");
      const json = await res.json();

      if (!res.ok || !json.success) {
        throw new Error(json.message || "Failed to load subjects.");
      }

      fetchedSubjects = json.data || [];
      renderSubjectCards(fetchedSubjects);
    } catch (err) {
      console.error("Error loading subjects:", err);
      showError("Subject Loading Failed", err.message || "Could not retrieve subjects.");
      subjectsLoading.classList.add("d-none");
    }
  }

  // ── 3. Render Subject Input Cards ───────────────────────────────────────
  function renderSubjectCards(subjects) {
    subjectsLoading.classList.add("d-none");

    if (!subjects || subjects.length === 0) {
      noSubjectsAlert.classList.remove("d-none");
      return;
    }

    subjectsContainer.innerHTML = "";
    subjectsContainer.classList.remove("d-none");

    subjects.forEach((subj, idx) => {
      const code = subj.subject_code;
      const name = subj.subject_name;
      const dept = subj.department || "General";
      const sem = subj.semester ? `Sem ${subj.semester}` : "";
      const defaultDate = getFutureDateStr(7 + (idx * 3));

      const card = document.createElement("div");
      card.className = "card border subject-card p-3 selected";
      card.dataset.code = code;
      card.dataset.name = name;

      card.innerHTML = `
        <div class="d-flex justify-content-between align-items-center mb-2">
          <div class="form-check form-switch mb-0">
            <input class="form-check-input subject-toggle" type="checkbox" id="toggle-${code}" checked />
            <label class="form-check-label fw-bold text-dark cursor-pointer ms-1" for="toggle-${code}">
              ${esc(code)} — ${esc(name)}
            </label>
          </div>
          <span class="badge bg-light text-secondary border small">${esc(dept)} ${esc(sem)}</span>
        </div>

        <div class="subject-fields-wrapper mt-3 pt-2 border-top">
          <div class="row g-2 mb-2">
            <div class="col-sm-6">
              <label class="form-label small fw-semibold mb-1">
                Exam Date <span class="text-danger">*</span>
              </label>
              <input type="date" class="form-control form-control-sm input-exam-date" value="${defaultDate}" min="${todayStr}" required />
            </div>
            <div class="col-sm-6">
              <label class="form-label small fw-semibold mb-1">Confidence</label>
              <select class="form-select form-select-sm select-confidence">
                <option value="low">Low (Needs high focus)</option>
                <option value="medium" selected>Medium (Moderate focus)</option>
                <option value="high">High (Confident)</option>
              </select>
            </div>
          </div>

          <div class="row g-2 mb-2">
            <div class="col-sm-7">
              <div class="d-flex justify-content-between align-items-center mb-1">
                <label class="form-label small fw-semibold mb-0">Syllabus Covered</label>
                <span class="badge bg-primary-subtle text-primary small syllabus-val-badge">60%</span>
              </div>
              <input type="range" class="form-range input-syllabus-range" min="0" max="100" step="5" value="60" />
            </div>
            <div class="col-sm-5">
              <label class="form-label small fw-semibold mb-1">Quiz Score (%)</label>
              <input type="number" class="form-control form-control-sm input-quiz-score" min="0" max="100" placeholder="Optional" />
            </div>
          </div>

          <div class="mb-0">
            <label class="form-label small fw-semibold mb-1">Weak / Priority Topics</label>
            <input type="text" class="form-control form-control-sm input-weak-topics" placeholder="e.g. SQL Joins, Dynamic Programming" />
            <div class="form-text small" style="font-size: 0.72rem;">Separate multiple topics with commas.</div>
          </div>
        </div>
      `;

      const rangeInput = card.querySelector(".input-syllabus-range");
      const rangeBadge = card.querySelector(".syllabus-val-badge");
      rangeInput.addEventListener("input", (e) => {
        rangeBadge.textContent = `${e.target.value}%`;
      });

      const toggle = card.querySelector(".subject-toggle");
      const wrapper = card.querySelector(".subject-fields-wrapper");
      toggle.addEventListener("change", () => {
        if (toggle.checked) {
          card.classList.add("selected");
          wrapper.classList.remove("d-none");
        } else {
          card.classList.remove("selected");
          wrapper.classList.add("d-none");
        }
      });

      subjectsContainer.appendChild(card);
    });
  }

  // ── 4. Load Students ───────────────────────────────────────────────────
  async function loadStudents() {
    if (!studentSelect) return;
    try {
      const res = await fetch("/api/study-planner/students");
      const json = await res.json();
      if (!res.ok || !json.success) return;

      fetchedStudents = json.data || [];
      if (fetchedStudents.length === 0) {
        studentSelect.innerHTML = `<option value="">No registered students</option>`;
        return;
      }

      studentSelect.innerHTML = fetchedStudents.map((s) => {
        let attText = "No classes";
        if (s.total_classes > 0 && s.attendance_percentage != null) {
          attText = `${Number(s.attendance_percentage).toFixed(1)}% Att`;
        }
        const missedTag = s.missed_classes > 0 ? ` (${s.missed_classes} missed)` : "";
        return `<option value="${s.id}">${esc(s.name)} [${esc(s.student_id)}] — ${attText}${missedTag}</option>`;
      }).join("");

      // Select student with missed classes first, or first student
      const missedStudent = fetchedStudents.find((s) => s.missed_classes > 0);
      currentStudentId = missedStudent ? missedStudent.id : fetchedStudents[0].id;
      studentSelect.value = currentStudentId;

      await loadStudentPlanDetails(currentStudentId);
    } catch (err) {
      console.warn("Could not load students for planner:", err);
    }
  }

  // ── 4b. Update Subject Cards with Synced Attendance Data ────────────────
  function updateSubjectCardsWithAttendance(subjectsMap) {
    if (!subjectsMap || !subjectsContainer) return;
    const cards = subjectsContainer.querySelectorAll(".subject-card");
    cards.forEach((card) => {
      const code = card.dataset.code;
      const subjObj = fetchedSubjects.find((s) => s.subject_code === code);
      const attData = subjObj
        ? (subjectsMap[subjObj.id] || Object.values(subjectsMap).find((s) => s.subject_code === code))
        : Object.values(subjectsMap).find((s) => s.subject_code === code);

      if (!attData) return;

      // Header attendance pill
      let pill = card.querySelector(".subject-attendance-pill");
      if (!pill) {
        pill = document.createElement("span");
        pill.className = "badge small subject-attendance-pill ms-2";
        const headerBadge = card.querySelector(".card > div:first-child > span.badge, .subject-card > div:first-child > span.badge");
        if (headerBadge) {
          headerBadge.insertAdjacentElement("beforebegin", pill);
        }
      }

      if (attData.total_conducted > 0) {
        const pctStr = attData.attendance_percentage != null ? `${attData.attendance_percentage}%` : 'N/A';
        pill.textContent = `Att: ${pctStr} (${attData.present_count}/${attData.total_conducted})`;
        pill.className = `badge small subject-attendance-pill ms-2 ${attData.is_at_risk ? 'bg-danger-subtle text-danger border border-danger-subtle' : 'bg-success-subtle text-success border border-success-subtle'}`;
        pill.title = `Conducted: ${attData.total_conducted}, Present: ${attData.present_count}, Absent: ${attData.absent_count}, Late: ${attData.late_count}`;
      } else {
        pill.textContent = "No classes yet";
        pill.className = "badge bg-light text-muted border small subject-attendance-pill ms-2";
      }

      // Missed session alert notice inside the card
      let missedAlert = card.querySelector(".subject-missed-alert");
      if (attData.missed_sessions && attData.missed_sessions.length > 0) {
        if (!missedAlert) {
          missedAlert = document.createElement("div");
          missedAlert.className = "subject-missed-alert small text-danger mt-2 pt-2 border-top";
          const wrapper = card.querySelector(".subject-fields-wrapper");
          if (wrapper) wrapper.appendChild(missedAlert);
        }
        const missedDates = attData.missed_sessions.map((m) => m.session_date).slice(0, 3).join(", ");
        missedAlert.innerHTML = `<i class="bi bi-exclamation-triangle-fill me-1"></i><strong>${attData.missed_sessions.length} missed class(es):</strong> ${missedDates}${attData.missed_sessions.length > 3 ? '...' : ''}`;
        missedAlert.classList.remove("d-none");
      } else if (missedAlert) {
        missedAlert.classList.add("d-none");
      }
    });
  }

  // ── 5. Load Active Student Study Plan & Makeup Tasks ───────────────────
  async function loadStudentPlanDetails(studentId) {
    if (!studentId) return;
    try {
      const res = await fetch(`/api/study-planner/plan/${studentId}`);
      const json = await res.json();
      if (!res.ok || !json.success) return;

      currentStudentPlan = json.data || {};
      const plan = currentStudentPlan.revised_plan || currentStudentPlan.original_plan;
      const attSummary = currentStudentPlan.attendance_summary || {};

      // Update Attendance badge
      if (badgeAttendancePct) {
        const attPct = currentStudentPlan.attendance_percentage != null
          ? currentStudentPlan.attendance_percentage
          : attSummary.overall_attendance_pct;
        const totalClasses = currentStudentPlan.total_classes != null
          ? currentStudentPlan.total_classes
          : (attSummary.total_classes || 0);

        if (totalClasses === 0) {
          badgeAttendancePct.textContent = "Attendance: No classes";
          badgeAttendancePct.className = "badge bg-light text-muted border px-2 py-1";
        } else {
          const formatted = Number(attPct || 0).toFixed(1);
          badgeAttendancePct.textContent = `Attendance: ${formatted}% (Synced from Mark Attendance)`;
          badgeAttendancePct.className = parseFloat(formatted) < 75
            ? "badge bg-danger-subtle text-danger border border-danger-subtle px-2 py-1"
            : "badge bg-light text-dark border px-2 py-1";
        }
      }

      // Update Attended / Missed detail badge
      const badgeDetail = document.getElementById("badge-attendance-detail");
      if (badgeDetail) {
        const totalClasses = currentStudentPlan.total_classes != null
          ? currentStudentPlan.total_classes
          : (attSummary.total_classes || 0);
        const totalAtt = currentStudentPlan.total_attended != null
          ? currentStudentPlan.total_attended
          : (attSummary.total_attended || 0);
        const totalMiss = currentStudentPlan.missed_classes_count != null
          ? currentStudentPlan.missed_classes_count
          : (attSummary.total_missed || 0);
        if (totalClasses > 0) {
          badgeDetail.textContent = `Attended: ${totalAtt} | Missed: ${totalMiss}`;
          badgeDetail.classList.remove("d-none");
        } else {
          badgeDetail.classList.add("d-none");
        }
      }

      // Update Missed badge
      if (badgeMissedAlert) {
        const totalMissed = currentStudentPlan.missed_classes_count != null
          ? currentStudentPlan.missed_classes_count
          : (attSummary.total_missed || 0);
        if (totalMissed > 0) {
          badgeMissedAlert.textContent = `${totalMissed} Missed Class${totalMissed === 1 ? '' : 'es'}`;
          badgeMissedAlert.classList.remove("d-none");
        } else {
          badgeMissedAlert.classList.add("d-none");
        }
      }

      // Sync subject cards with per-subject attendance stats
      updateSubjectCardsWithAttendance(attSummary.subjects || {});

      // Check for Makeup / Missed Topics
      renderMakeupNoticeAndTasks(currentStudentPlan);

      // If plan has timetable, render it
      if (plan && plan.timetable && plan.timetable.length > 0) {
        renderPlanResults(plan);
      }
    } catch (err) {
      console.warn("Could not load student plan:", err);
    }
  }

  // ── 6. Render Missed Classes – Portions to Cover ────────────────────────
  function renderMakeupNoticeAndTasks(planData) {
    const pendingTasks = planData.pending_tasks || [];
    const completedTasks = planData.completed_tasks || [];
    const allTasks = [...pendingTasks, ...completedTasks];
    const notification = planData.latest_notification || (planData.notifications && planData.notifications[0]) || null;
    const timetable = (planData.revised_plan && planData.revised_plan.timetable) || planData.timetable || [];
    const hasMakeupSession = timetable.some(s => s.is_recovery_session || s.is_makeup_session || s.is_makeup);

    // 1. Notification Banner
    if (makeupAlertBanner && makeupAlertMessage) {
      if (pendingTasks.length > 0 || hasMakeupSession) {
        let msg = notification ? notification.message : null;
        if (!msg) {
          const firstTask = pendingTasks[0];
          const clsStr = (firstTask && firstTask.class_number) ? `Class ${firstTask.class_number} ` : "";
          const topStr = firstTask ? (firstTask.topic_name || "lecture") : "lecture";
          const subStr = firstTask ? (firstTask.subject_name || firstTask.subject_code || "study") : "study";
          msg = `Your ${subStr} study session has been adjusted because you missed ${clsStr}(${topStr}).`;
        }
        makeupAlertMessage.textContent = msg;
        makeupAlertBanner.classList.remove("d-none");
      } else {
        makeupAlertBanner.classList.add("d-none");
      }
    }

    // 2. Missed Classes – Portions to Cover Card
    if (makeupSessionsCard && makeupTopicsList) {
      if (allTasks.length === 0) {
        makeupSessionsCard.classList.add("d-none");
      } else {
        makeupSessionsCard.classList.remove("d-none");
        const totalMissedCount = planData.missed_classes_count != null ? planData.missed_classes_count : allTasks.length;
        if (makeupPendingCount) {
          makeupPendingCount.textContent = `${totalMissedCount} Missed Class${totalMissedCount === 1 ? '' : 'es'} (${pendingTasks.length} Pending)`;
          makeupPendingCount.className = pendingTasks.length > 0
            ? "badge bg-danger text-white"
            : "badge bg-success text-white";
        }

        // Group tasks by subject
        const bySubject = {};
        allTasks.forEach(t => {
          const subjKey = t.subject_name || t.subject_code || "Unknown Subject";
          if (!bySubject[subjKey]) {
            bySubject[subjKey] = [];
          }
          bySubject[subjKey].push(t);
        });

        let html = "";
        for (const [subjName, tasks] of Object.entries(bySubject)) {
          const subMissed = tasks.filter(t => t.source === "missed_class").length || tasks.length;
          html += `
            <div class="p-3 rounded bg-light border mb-2">
              <div class="fw-bold text-dark mb-2 d-flex justify-content-between align-items-center">
                <span><i class="bi bi-book me-1 text-primary"></i>${esc(subjName)} – ${subMissed} missed class${subMissed === 1 ? '' : 'es'}</span>
                <span class="badge bg-secondary-subtle text-secondary small">${tasks.filter(t => t.status === 'pending').length} Pending</span>
              </div>
              <div class="d-flex flex-column gap-2">
          `;

          tasks.forEach(t => {
            const clsNumStr = t.class_number ? `Class ${t.class_number} – ` : "";
            const topicStr = (t.topic_name && t.topic_name.trim() && t.topic_name !== "Topic not recorded") ? esc(t.topic_name) : "Topic needs to be mapped";
            const dateStr = t.missed_date ? ` (${esc(t.missed_date)})` : "";
            const isPending = t.status === "pending";

            if (isPending) {
              html += `
                <div class="d-flex justify-content-between align-items-center p-2 rounded bg-white border border-warning shadow-sm">
                  <div>
                    <span class="badge bg-danger me-1">Makeup</span>
                    <strong class="text-dark">${clsNumStr}${topicStr}</strong>
                    <span class="badge bg-warning text-dark ms-2">Pending</span>
                    <span class="text-muted small ms-1">${dateStr}</span>
                  </div>
                  <div class="d-flex align-items-center gap-2">
                    <button type="button" class="btn btn-sm btn-outline-success py-0 px-2 btn-complete-task" data-task-id="${t.id}">
                      <i class="bi bi-check-lg me-1"></i>Mark Completed
                    </button>
                  </div>
                </div>
              `;
            } else {
              html += `
                <div class="d-flex justify-content-between align-items-center p-2 rounded bg-white border text-muted">
                  <div>
                    <span class="badge bg-success me-1"><i class="bi bi-check2"></i></span>
                    <span class="text-decoration-line-through">${clsNumStr}${topicStr}</span>
                    <span class="badge bg-light text-secondary border ms-2">Completed</span>
                    <span class="small ms-1">${dateStr}</span>
                  </div>
                </div>
              `;
            }
          });

          html += `
              </div>
            </div>
          `;
        }

        makeupTopicsList.innerHTML = html;

        // Bind Mark Complete buttons
        makeupTopicsList.querySelectorAll(".btn-complete-task").forEach(btn => {
          btn.addEventListener("click", async (e) => {
            const taskId = e.currentTarget.getAttribute("data-task-id");
            await markTaskCompleted(taskId);
          });
        });
      }
    }
  }

  // ── 7. Mark Makeup Topic Completed ─────────────────────────────────────
  async function markTaskCompleted(taskId) {
    if (!taskId || !currentStudentId) return;
    try {
      const res = await fetch(`/api/study-planner/tasks/${taskId}/complete`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ student_id: currentStudentId }),
      });
      const json = await res.json();
      if (!res.ok || !json.success) throw new Error(json.message);

      // Reload updated plan
      await loadStudentPlanDetails(currentStudentId);
    } catch (err) {
      console.error("Error completing makeup task:", err);
      alert("Could not update task: " + err.message);
    }
  }

  // ── 8. Render Timetable & Priority Results ──────────────────────────────
  function renderPlanResults(planData) {
    emptyState.classList.add("d-none");
    loadingState.classList.add("d-none");
    resultsContainer.classList.remove("d-none");

    const timetable = planData.timetable || [];
    const summary = planData.summary || {};
    const ranked = planData.ranked_subjects || [];
    const warnings = planData.warnings || [];

    // 1. KPI Stats
    if (statStudyTime) statStudyTime.textContent = formatMinutes(summary.total_study_minutes);
    if (statSessionsCount) statSessionsCount.textContent = summary.sessions_count || 0;
    if (statBreakTime) statBreakTime.textContent = formatMinutes(summary.total_break_minutes);
    if (statEndTime) statEndTime.textContent = summary.schedule_end || "--:--";

    // 2. Timetable Rows
    if (timetableTbody) {
      if (timetable.length === 0) {
        timetableTbody.innerHTML = `<tr><td colspan="4" class="text-center py-4 text-muted">No timetable sessions generated.</td></tr>`;
      } else {
        timetableTbody.innerHTML = timetable.map((item) => {
          if (item.type === "break") {
            return `
              <tr class="timetable-row-break">
                <td class="timetable-time"><i class="bi bi-cup-hot text-secondary me-1"></i>${esc(item.start_time)} – ${esc(item.end_time)}</td>
                <td><span class="badge bg-secondary-subtle text-secondary">${item.duration_minutes}m Rest Break</span></td>
                <td><span class="text-muted fw-semibold">${esc(item.subject_name)}</span></td>
                <td class="d-none d-md-table-cell text-muted small">${esc(item.action_guidance)}</td>
              </tr>
            `;
          }

          const isMakeup = item.is_recovery_session || item.is_makeup_session || item.is_makeup;
          const rowClass = isMakeup ? "timetable-row-makeup" : "";
          const clsLabel = item.class_number ? ` (Class ${item.class_number})` : "";
          const typeBadge = isMakeup
            ? `<span class="badge bg-danger text-white"><i class="bi bi-clock-history me-1"></i>Makeup Session${esc(clsLabel)}</span>`
            : `<span class="badge bg-primary text-white">Study (${item.duration_minutes}m)</span>`;

          const priorityBadge = getPriorityBadge(item.priority_level);
          const topicPrefix = (isMakeup && item.class_number) ? `Class ${item.class_number} – ` : "";

          return `
            <tr class="${rowClass}">
              <td class="timetable-time"><i class="bi bi-clock me-1 text-primary"></i>${esc(item.start_time)} – ${esc(item.end_time)}</td>
              <td>${typeBadge} ${priorityBadge}</td>
              <td>
                <div class="fw-semibold text-dark">${esc(item.subject_code)}: ${esc(item.subject_name)}</div>
                <div class="small ${isMakeup ? 'text-danger fw-bold' : 'text-primary'} mt-1">
                  <i class="bi bi-bullseye me-1"></i>${isMakeup ? 'Makeup Topic' : 'Focus'}: <strong>${esc(topicPrefix)}${esc(item.focus_topic)}</strong>
                </div>
              </td>
              <td class="d-none d-md-table-cell small text-muted">${esc(item.action_guidance)}</td>
            </tr>
          `;
        }).join("");
      }
    }

    // 3. Subject Priority Analysis
    if (rankedSubjectsContainer) {
      if (ranked.length === 0) {
        rankedSubjectsContainer.innerHTML = `<div class="text-muted small">No subjects analyzed.</div>`;
      } else {
        rankedSubjectsContainer.innerHTML = ranked.map((s) => {
          const daysText = s.days_until_exam != null ? `in ${s.days_until_exam} day(s)` : s.exam_date || "";
          return `
            <div class="card p-2 mb-2 border shadow-sm">
              <div class="d-flex justify-content-between align-items-center">
                <span class="fw-bold text-dark">${esc(s.subject_code)} — ${esc(s.subject_name)}</span>
                ${getPriorityBadge(s.priority_level)}
              </div>
              <div class="d-flex justify-content-between text-muted small mt-1">
                <span><i class="bi bi-calendar-event me-1"></i>Exam: ${esc(daysText)}</span>
                <span>Daily Recommended: <strong>${s.recommended_daily_minutes || 0} min</strong></span>
              </div>
            </div>
          `;
        }).join("");
      }
    }

    // 4. Warnings
    if (warningsContainer) {
      if (warnings.length === 0) {
        warningsContainer.classList.add("d-none");
        warningsContainer.innerHTML = "";
      } else {
        warningsContainer.classList.remove("d-none");
        warningsContainer.innerHTML = warnings.map(w => `
          <div class="alert alert-warning border-0 shadow-sm py-2 px-3 small mb-2 d-flex align-items-center">
            <i class="bi bi-info-circle-fill me-2 text-warning"></i><span>${esc(w)}</span>
          </div>
        `).join("");
      }
    }
  }

  function getPriorityBadge(priority) {
    const p = String(priority || "Medium").toLowerCase();
    if (p === "high") return `<span class="badge priority-badge-high">High Priority</span>`;
    if (p === "low") return `<span class="badge priority-badge-low">Low Priority</span>`;
    if (p === "completed") return `<span class="badge priority-badge-completed">Completed</span>`;
    return `<span class="badge priority-badge-medium">Medium Priority</span>`;
  }

  // ── 9. Generate Plan Submission ─────────────────────────────────────────
  async function handleGeneratePlan() {
    clearErrors();
    const cards = document.querySelectorAll(".subject-card");
    const selectedSubjects = [];

    cards.forEach((card) => {
      const toggle = card.querySelector(".subject-toggle");
      if (toggle && toggle.checked) {
        const code = card.dataset.code;
        const name = card.dataset.name;
        const examDate = card.querySelector(".input-exam-date").value;
        const conf = card.querySelector(".select-confidence").value;
        const syllabus = parseFloat(card.querySelector(".input-syllabus-range").value || "60");
        const quizVal = card.querySelector(".input-quiz-score").value;
        const weakVal = card.querySelector(".input-weak-topics").value;

        selectedSubjects.push({
          subject_code: code,
          subject_name: name,
          exam_date: examDate,
          confidence_level: conf,
          syllabus_completion: syllabus,
          quiz_score: quizVal ? parseFloat(quizVal) : null,
          weak_topics: weakVal || null,
        });
      }
    });

    if (selectedSubjects.length === 0) {
      showError("No Subjects Selected", "Please select and enable at least one subject to build a study timetable.");
      return;
    }

    const dailyHours = parseFloat(fieldDailyHours.value || "3.0");
    const sessionDur = parseInt(fieldSessionDur.value || "45");
    const breakDur = parseInt(fieldBreakDur.value || "10");
    const startTime = fieldStartTime.value || "09:00";
    const endTime = fieldEndTime.value || null;

    const payload = {
      student_id: currentStudentId,
      subjects: selectedSubjects,
      daily_study_hours: dailyHours,
      session_duration: sessionDur,
      break_duration: breakDur,
      start_time: startTime,
      end_time: endTime,
    };

    // Show loading
    emptyState.classList.add("d-none");
    resultsContainer.classList.add("d-none");
    loadingState.classList.remove("d-none");

    try {
      const res = await fetch("/api/study-planner/plan", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      const json = await res.json();
      if (!res.ok || !json.success) {
        throw new Error(json.message || "Failed to generate study timetable.");
      }

      latestPlanResult = json.data;
      renderPlanResults(latestPlanResult);
      renderMakeupNoticeAndTasks(latestPlanResult);

      // Update student badges dynamically
      if (badgeAttendancePct) {
        const attSummary = latestPlanResult.attendance_summary || {};
        const attPct = latestPlanResult.attendance_percentage != null
          ? latestPlanResult.attendance_percentage
          : attSummary.overall_attendance_pct;
        const totalClasses = latestPlanResult.total_classes != null
          ? latestPlanResult.total_classes
          : (attSummary.total_classes || 0);

        if (totalClasses === 0) {
          badgeAttendancePct.textContent = "Attendance: No classes";
          badgeAttendancePct.className = "badge bg-light text-muted border px-2 py-1";
        } else {
          const formatted = Number(attPct || 0).toFixed(1);
          badgeAttendancePct.textContent = `Attendance: ${formatted}%`;
          badgeAttendancePct.className = parseFloat(formatted) < 75
            ? "badge bg-danger-subtle text-danger border border-danger-subtle px-2 py-1"
            : "badge bg-light text-dark border px-2 py-1";
        }
      }

      if (badgeMissedAlert) {
        const totalMissed = latestPlanResult.missed_classes_count != null
          ? latestPlanResult.missed_classes_count
          : ((latestPlanResult.attendance_summary && latestPlanResult.attendance_summary.total_missed) || 0);
        if (totalMissed > 0) {
          badgeMissedAlert.textContent = `${totalMissed} Missed Class${totalMissed === 1 ? '' : 'es'}`;
          badgeMissedAlert.classList.remove("d-none");
        } else {
          badgeMissedAlert.classList.add("d-none");
        }
      }
    } catch (err) {
      console.error("Error generating plan:", err);
      loadingState.classList.add("d-none");
      emptyState.classList.remove("d-none");
      showError("Scheduling Error", err.message || "Could not generate plan.");
    }
  }

  // ── 10. Wire Events ─────────────────────────────────────────────────────
  function wireEvents() {
    if (studentSelect) {
      studentSelect.addEventListener("change", async (e) => {
        currentStudentId = parseInt(e.target.value) || null;
        if (currentStudentId) {
          await loadStudentPlanDetails(currentStudentId);
        }
      });
    }

    if (btnGeneratePlan) {
      btnGeneratePlan.addEventListener("click", handleGeneratePlan);
    }

    if (btnSelectAll) {
      btnSelectAll.addEventListener("click", () => {
        const toggles = document.querySelectorAll(".subject-toggle");
        const allChecked = Array.from(toggles).every((t) => t.checked);
        toggles.forEach((t) => {
          t.checked = !allChecked;
          t.dispatchEvent(new Event("change"));
        });
        btnSelectAll.textContent = allChecked ? "Select All" : "Deselect All";
      });
    }

    if (btnResetForm) {
      btnResetForm.addEventListener("click", () => {
        fieldDailyHours.value = "3.0";
        fieldSessionDur.value = "45";
        fieldBreakDur.value = "10";
        fieldStartTime.value = "09:00";
        fieldEndTime.value = "";
      });
    }

    if (btnExportText) {
      btnExportText.addEventListener("click", () => {
        if (!currentStudentPlan && !latestPlanResult) return;
        const plan = (currentStudentPlan && (currentStudentPlan.revised_plan || currentStudentPlan.original_plan)) || latestPlanResult;
        const timetable = plan.timetable || [];
        let out = `SmartAttend Daily Study Timetable\n=================================\n\n`;
        timetable.forEach(t => {
          if (t.type === "break") {
            out += `[${t.start_time} - ${t.end_time}] BREAK: ${t.subject_name}\n`;
          } else {
            const isMk = t.is_recovery_session || t.is_makeup_session;
            out += `[${t.start_time} - ${t.end_time}] ${t.subject_code} - ${t.subject_name}${isMk ? ' [MAKEUP]' : ''}\n`;
            out += `  Focus: ${t.focus_topic}\n`;
          }
        });
        navigator.clipboard.writeText(out).then(() => {
          alert("Timetable copied to clipboard!");
        }).catch(() => {
          alert("Could not access clipboard.");
        });
      });
    }

    if (btnPrintTimetable) {
      btnPrintTimetable.addEventListener("click", () => {
        window.print();
      });
    }
  }

  function showError(title, msg) {
    if (errorAlert) {
      errorTitle.textContent = title;
      errorMessage.textContent = msg;
      errorAlert.classList.remove("d-none");
    }
  }

  function clearErrors() {
    if (errorAlert) errorAlert.classList.add("d-none");
  }

  // Initialize controller
  init();
});
