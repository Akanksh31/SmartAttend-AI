/**
 * dashboard.js
 * ============
 * Fetches real-time KPI data, weekly trends, attendance distribution,
 * recent attendance activity from /api/analytics/overview, and
 * active attendance-adaptive study plan summary from /api/study-planner/dashboard-summary.
 */

"use strict";

let weeklyChart = null;
let distributionChart = null;

document.addEventListener("DOMContentLoaded", () => {
  loadDashboardData();

  // Periodically refresh dashboard every 30s when tab is active
  setInterval(() => {
    if (document.visibilityState === "visible") {
      loadDashboardData();
    }
  }, 30000);
});

// Refresh when navigating back from Mark Attendance via browser history (bfcache)
window.addEventListener("pageshow", (event) => {
  if (event.persisted) {
    loadDashboardData();
  }
});

/**
 * Fetch overview analytics from backend and update all dashboard components.
 */
async function loadDashboardData() {
  try {
    const res = await fetch("/api/analytics/overview");
    if (!res.ok) {
      console.warn("Dashboard overview API returned status:", res.status);
      return;
    }

    const json = await res.json();
    const data = json.data || {};

    // 1. Update KPI cards
    renderKPIs(data.kpis || {});

    // 2. Render weekly trend chart
    renderWeeklyTrendChart(data.weekly_trend || {});

    // 3. Render attendance distribution chart
    renderDistributionChart(data.distribution || {});

    // 4. Render recent attendance activity table
    renderRecentActivity(data.recent_activity || []);

    // 5. Load Study Planner summary & alert
    loadStudyPlannerSummary();

  } catch (err) {
    console.error("Error loading dashboard data:", err);
  }
}

/**
 * Render the four top KPI cards.
 */
function renderKPIs(kpis) {
  const elTotal   = document.getElementById("kpi-total-students");
  const elPresent = document.getElementById("kpi-present-today");
  const elAtRisk  = document.getElementById("kpi-at-risk");
  const elSub     = document.getElementById("kpi-subjects");

  if (elTotal)   elTotal.textContent   = kpis.total_students   ?? 0;
  if (elPresent) elPresent.textContent = kpis.present_today    ?? 0;
  if (elAtRisk)  elAtRisk.textContent  = kpis.at_risk_students ?? 0;
  if (elSub)     elSub.textContent     = kpis.active_subjects  ?? 0;
}

/**
 * Render Weekly Attendance Trend line chart.
 */
function renderWeeklyTrendChart(weeklyData) {
  const canvas = document.getElementById("chart-weekly-trend");
  if (!canvas || typeof Chart === "undefined") return;

  const labels = weeklyData.labels || ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
  const points = weeklyData.data || [0, 0, 0, 0, 0, 0];

  if (weeklyChart) {
    weeklyChart.destroy();
    weeklyChart = null;
  }

  weeklyChart = new Chart(canvas, {
    type: "line",
    data: {
      labels: labels,
      datasets: [{
        label: "Attendance %",
        data: points,
        borderColor: "#0d6efd",
        backgroundColor: "rgba(13, 110, 253, 0.12)",
        fill: true,
        tension: 0.35,
        pointBackgroundColor: "#0d6efd",
        pointBorderColor: "#fff",
        pointBorderWidth: 2,
        pointRadius: 4,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: {
          min: 0,
          max: 100,
          ticks: { callback: (v) => `${v}%` },
          grid: { color: "#f0f0f0" },
        },
        x: { grid: { display: false } },
      },
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: (ctx) => ` Attendance: ${ctx.parsed.y}%`,
          },
        },
      },
    },
  });
}

/**
 * Render Attendance Distribution doughnut chart.
 */
function renderDistributionChart(distData) {
  const canvas = document.getElementById("chart-distribution");
  if (!canvas || typeof Chart === "undefined") return;

  const labels = distData.labels || ["Present", "Late", "Absent"];
  const counts = distData.data   || [0, 0, 0];

  if (distributionChart) {
    distributionChart.destroy();
    distributionChart = null;
  }

  distributionChart = new Chart(canvas, {
    type: "doughnut",
    data: {
      labels: labels,
      datasets: [{
        data: counts,
        backgroundColor: ["#198754", "#ffc107", "#dc3545"],
        hoverOffset: 4,
        borderWidth: 2,
        borderColor: "#ffffff",
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          position: "bottom",
          labels: { boxWidth: 12, padding: 12 },
        },
        tooltip: {
          callbacks: {
            label: (ctx) => ` ${ctx.label}: ${ctx.raw} record(s)`,
          },
        },
      },
      cutout: "65%",
    },
  });
}

/**
 * Render Recent Attendance Activity table.
 */
function renderRecentActivity(records) {
  const tbody = document.querySelector("#table-recent-activity tbody");
  if (!tbody) return;

  if (!records || records.length === 0) {
    tbody.innerHTML = `<tr><td colspan="5" class="text-center text-muted py-3">No attendance records yet</td></tr>`;
    return;
  }

  tbody.innerHTML = records.map((r) => {
    const statusBadges = {
      present: `<span class="badge bg-success">Present</span>`,
      late:    `<span class="badge bg-warning text-dark">Late</span>`,
      absent:  `<span class="badge bg-danger">Absent</span>`,
    };
    const badge = statusBadges[r.status] || `<span class="badge bg-secondary">${esc(r.status)}</span>`;
    const confText = r.confidence != null ? `${r.confidence}%` : "—";

    return `
      <tr>
        <td>
          <span class="font-monospace fw-semibold">${esc(r.student_id)}</span>
          <span class="text-muted small ms-1">${esc(r.student_name)}</span>
        </td>
        <td>
          <span class="font-monospace">${esc(r.subject_code)}</span>
          <span class="text-muted small ms-1">${esc(r.subject_name)}</span>
        </td>
        <td>
          <span>${esc(r.time)}</span>
          <span class="text-muted small">(${esc(r.session_date)})</span>
        </td>
        <td class="text-muted small">${confText}</td>
        <td>${badge}</td>
      </tr>
    `;
  }).join("");
}

/**
 * Load compact study planner summary and attendance alert for dashboard.
 */
async function loadStudyPlannerSummary() {
  try {
    const res = await fetch("/api/study-planner/dashboard-summary");
    if (!res.ok) return;
    const json = await res.json();
    const data = json.data || {};

    const section = document.getElementById("dashboard-study-planner-section");
    if (!section) return;

    if (!data.has_active_plan) {
      section.classList.add("d-none");
      return;
    }
    section.classList.remove("d-none");

    const heading = document.getElementById("dash-planner-student-heading");
    const explanation = document.getElementById("dash-planner-explanation");
    const chipsContainer = document.getElementById("dash-planner-chips");
    const icon = document.getElementById("dash-planner-icon");
    const pendingCount = document.getElementById("dash-pending-count");
    const pendingList = document.getElementById("dash-pending-tasks-list");
    const sessionsList = document.getElementById("dash-today-sessions-list");

    if (heading) heading.textContent = `Adaptive Plan: ${esc(data.student_name)} (${esc(data.student_code)})`;
    if (explanation) explanation.textContent = data.adjustment_reason || "Study timetable optimized for attendance and exam readiness.";

    if (pendingCount) pendingCount.textContent = `${data.pending_tasks_count || 0} pending`;

    if (chipsContainer) {
      const chips = [];
      if (data.total_missed_classes > 0) {
        chips.push(`<span class="badge bg-danger text-white"><i class="bi bi-calendar-x me-1"></i>${data.total_missed_classes} Missed Class(es)</span>`);
      }
      if (data.at_risk_subjects && data.at_risk_subjects.length > 0) {
        data.at_risk_subjects.forEach(s => {
          const pct = s.attendance_pct != null ? `${s.attendance_pct.toFixed(0)}%` : "0%";
          chips.push(`<span class="badge bg-warning text-dark"><i class="bi bi-exclamation-triangle me-1"></i>${esc(s.subject_code || s.code)}: Low Attendance (${pct})</span>`);
        });
      }
      if (chips.length === 0) {
        chips.push(`<span class="badge bg-success text-white"><i class="bi bi-check-circle me-1"></i>Regular Attendance Pace</span>`);
        if (icon) {
          icon.className = "bi bi-check-circle-fill fs-4 text-success flex-shrink-0";
        }
      } else {
        if (icon) {
          icon.className = "bi bi-exclamation-triangle-fill fs-4 text-warning flex-shrink-0";
        }
      }
      chipsContainer.innerHTML = chips.join("");
    }

    if (pendingList) {
      const tasks = data.pending_tasks_preview || [];
      if (tasks.length === 0) {
        pendingList.innerHTML = `<div class="text-muted small py-2"><i class="bi bi-check2 me-1 text-success"></i>No pending missed lecture topics.</div>`;
      } else {
        pendingList.innerHTML = tasks.map(t => `
          <div class="d-flex justify-content-between align-items-center p-2 rounded bg-white border">
            <div>
              <span class="badge bg-primary-subtle text-primary me-1">${esc(t.subject_code)}</span>
              <span class="fw-semibold text-dark">${esc(t.topic_name)}</span>
            </div>
            <span class="badge bg-light text-secondary border">${t.estimated_minutes}m</span>
          </div>
        `).join("");
      }
    }

    if (sessionsList) {
      const sessions = data.today_sessions_preview || [];
      if (sessions.length === 0) {
        sessionsList.innerHTML = `<div class="text-muted small py-2">No sessions scheduled for today.</div>`;
      } else {
        sessionsList.innerHTML = sessions.map(s => {
          const recBadge = s.is_recovery_session
            ? `<span class="badge bg-danger text-white me-1">Recovery</span>`
            : `<span class="badge bg-primary-subtle text-primary me-1">Study</span>`;
          return `
            <div class="d-flex justify-content-between align-items-center p-2 rounded bg-light border ${s.is_recovery_session ? 'border-danger' : ''}">
              <div>
                <span class="fw-bold font-monospace text-dark me-2">${esc(s.start_time)} – ${esc(s.end_time)}</span>
                ${recBadge}
                <span class="fw-semibold">${esc(s.subject_code)}</span>: <span class="text-muted">${esc(s.focus_topic)}</span>
              </div>
              <span class="badge bg-secondary-subtle text-secondary">${s.duration_minutes}m</span>
            </div>
          `;
        }).join("");
      }
    }

  } catch (err) {
    console.warn("Could not load study planner summary on dashboard:", err);
  }
}

/**
 * HTML escape helper.
 */
function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}
