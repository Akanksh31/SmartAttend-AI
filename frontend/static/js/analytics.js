/**
 * analytics.js
 * ============
 * Renders live subject-wise average attendance, attendance trend over time,
 * and populates the at-risk student table from /api/analytics endpoints.
 */

"use strict";

document.addEventListener("DOMContentLoaded", () => {
  const btnFilter = document.getElementById("btn-apply-filter");
  if (btnFilter) {
    btnFilter.addEventListener("click", loadAnalytics);
  }

  // Populate subject & department dropdowns
  loadFilterOptions();

  // Load initial analytics
  loadAnalytics();
});

/**
 * Load subjects and departments to populate filter dropdowns.
 */
async function loadFilterOptions() {
  try {
    const res = await fetch("/api/attendance/session-setup");
    if (!res.ok) return;
    const json = await res.json();
    const subjects = json.data?.subjects || [];

    const subSelect = document.getElementById("filter-subject");
    if (subSelect) {
      const existingOptions = `<option value="">All Subjects</option>`;
      subSelect.innerHTML = existingOptions + subjects.map((s) =>
        `<option value="${s.id}">${esc(s.subject_code)} — ${esc(s.subject_name)}</option>`
      ).join("");
    }

    const deptSelect = document.getElementById("filter-dept");
    if (deptSelect) {
      const depts = Array.from(new Set(subjects.map((s) => s.department).filter(Boolean)));
      if (depts.length > 0) {
        deptSelect.innerHTML = `<option value="">All Departments</option>` +
          depts.map((d) => `<option value="${esc(d)}">${esc(d)}</option>`).join("");
      }
    }
  } catch (err) {
    console.warn("Could not load analytics filter options:", err);
  }
}

/**
 * Fetch overview, trend, and at-risk data from backend.
 */
async function loadAnalytics() {
  const dept = document.getElementById("filter-dept")?.value || "";
  const sem  = document.getElementById("filter-sem")?.value  || "";
  const sub  = document.getElementById("filter-subject")?.value || "";

  const queryParams = new URLSearchParams();
  if (dept) queryParams.set("department", dept);
  if (sem)  queryParams.set("semester", sem);
  if (sub)  queryParams.set("subject_id", sub);

  const qs = queryParams.toString() ? `?${queryParams.toString()}` : "";

  try {
    // 1. Fetch overview (for subject-wise bars)
    const resOverview = await fetch(`/api/analytics/overview${qs}`);
    if (resOverview.ok) {
      const json = await resOverview.json();
      renderSubjectwiseChart(json.data?.subject_wise || []);
    }

    // 2. Fetch trend points
    const resTrend = await fetch(`/api/analytics/trend${qs}`);
    if (resTrend.ok) {
      const json = await resTrend.json();
      renderTrendChart(json.data || []);
    }

    // 3. Fetch at-risk students
    const resAtRisk = await fetch(`/api/analytics/at-risk${qs}`);
    if (resAtRisk.ok) {
      const json = await resAtRisk.json();
      const atRiskStudents = json.data || [];
      renderAtRiskTable(atRiskStudents);
      const badge = document.getElementById("badge-at-risk-count");
      if (badge) badge.textContent = atRiskStudents.length;
    }

  } catch (err) {
    console.error("Error loading analytics:", err);
  }
}

/**
 * Render Subject-wise Bar Chart.
 */
function renderSubjectwiseChart(data) {
  const canvas = document.getElementById("chart-subjectwise");
  if (!canvas || typeof Chart === "undefined") return;

  if (canvas._chartInstance) {
    canvas._chartInstance.destroy();
    canvas._chartInstance = null;
  }

  const labels = data.map((d) => d.subject_code || d.subject || "—");
  const points = data.map((d) => d.avg ?? 0);

  canvas._chartInstance = new Chart(canvas, {
    type: "bar",
    data: {
      labels: labels,
      datasets: [{
        label: "Average Attendance %",
        data: points,
        backgroundColor: "#0d6efd",
        borderRadius: 4,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: (ctx) => ` Avg Attendance: ${ctx.parsed.y}%`,
          },
        },
      },
      scales: {
        y: {
          beginAtZero: true,
          max: 100,
          ticks: {
            callback: (val) => val + "%",
          },
        },
      },
    },
  });
}

/**
 * Render Chronological Trend Line Chart.
 */
function renderTrendChart(data) {
  const canvas = document.getElementById("chart-trend");
  if (!canvas || typeof Chart === "undefined") return;

  if (canvas._chartInstance) {
    canvas._chartInstance.destroy();
    canvas._chartInstance = null;
  }

  const labels = data.map((d) => d.date);
  const points = data.map((d) => d.value ?? 0);

  canvas._chartInstance = new Chart(canvas, {
    type: "line",
    data: {
      labels: labels,
      datasets: [{
        label: "Attendance Rate %",
        data: points,
        borderColor: "#198754",
        backgroundColor: "rgba(25, 135, 84, 0.1)",
        tension: 0.3,
        fill: true,
        pointRadius: 3,
        pointHoverRadius: 5,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        tooltip: {
          callbacks: {
            label: (ctx) => ` Attendance: ${ctx.parsed.y}%`,
          },
        },
      },
      scales: {
        y: {
          beginAtZero: true,
          max: 100,
          ticks: {
            callback: (val) => val + "%",
          },
        },
      },
    },
  });
}

/**
 * Render At-Risk Student Table.
 */
function renderAtRiskTable(students) {
  const tbody = document.querySelector("#table-at-risk tbody");
  if (!tbody) return;

  if (!students || students.length === 0) {
    tbody.innerHTML = `<tr><td colspan="6" class="text-center text-muted py-3">No at-risk students found</td></tr>`;
    return;
  }

  tbody.innerHTML = students.map((s) => {
    const riskLower = String(s.risk || "").toLowerCase();
    const badgeCls = riskLower === "critical"
      ? "bg-danger"
      : "bg-warning text-dark";

    const neededText = s.classes_needed > 0
      ? `<span class="badge bg-warning-subtle text-dark">${s.classes_needed} class(es)</span>`
      : `<span class="text-muted small">—</span>`;

    return `
      <tr>
        <td><code>${esc(s.student_id)}</code></td>
        <td class="fw-semibold">${esc(s.name)}</td>
        <td><code>${esc(s.subject)}</code> <span class="text-muted small">${esc(s.subject_name || "")}</span></td>
        <td class="fw-semibold text-danger">${s.percentage.toFixed(1)}%</td>
        <td>${neededText}</td>
        <td><span class="badge ${badgeCls}">${esc(s.risk)}</span></td>
      </tr>
    `;
  }).join("");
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
