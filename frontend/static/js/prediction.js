/**
 * prediction.js  —  Attendance Prediction & What-If Simulation
 * ============================================================
 * Connects frontend UI to /api/prediction/predict and /api/prediction/what-if.
 * Features:
 *   - Auto-populates student and subject dropdowns
 *   - Calculates real attendance %, risk classification, shortage recovery
 *   - Renders Chart.js cumulative trend line with 75% threshold guide
 *   - Renders subject-wise summary table
 *   - Runs interactive what-if simulation for attending more classes
 */

"use strict";

let trendChart = null;

document.addEventListener("DOMContentLoaded", () => {
  // Wire button event listeners
  document.getElementById("btn-predict").addEventListener("click", runPrediction);
  document.getElementById("btn-whatif").addEventListener("click", runWhatIf);

  // Load available subjects and students
  loadOptions();
});

/**
 * Load active students and subjects to populate form inputs
 */
async function loadOptions() {
  try {
    const res = await fetch("/api/prediction/options");
    if (!res.ok) return;

    const json = await res.json();
    const data = json.data || {};

    // 1. Populate Subject dropdown
    const subSelect = document.getElementById("pred-subject");
    if (subSelect && data.subjects) {
      subSelect.innerHTML = `<option value="">Select subject</option>` +
        data.subjects.map(s =>
          `<option value="${s.id}">${esc(s.subject_code)} — ${esc(s.subject_name)}</option>`
        ).join("");

      if (data.subjects.length > 0) {
        subSelect.selectedIndex = 1; // select first subject by default
      }
    }

    // 2. Populate Student datalist & input
    const studentList = document.getElementById("pred-student-list");
    const studentInput = document.getElementById("pred-student-id");
    if (studentList && data.students) {
      studentList.innerHTML = data.students.map(st =>
        `<option value="${esc(st.student_id)}">${esc(st.name)}</option>`
      ).join("");

      if (data.students.length > 0 && !studentInput.value) {
        studentInput.value = data.students[0].student_id;
      }
    }

    // Run initial prediction if student and subject are pre-selected
    if (studentInput?.value && subSelect?.value) {
      runPrediction();
    }
  } catch (err) {
    console.warn("Could not load options:", err);
  }
}

/**
 * Run attendance prediction and shortage calculation
 */
async function runPrediction() {
  const studentId = document.getElementById("pred-student-id").value.trim();
  const subjectId = document.getElementById("pred-subject").value;

  if (!studentId || !subjectId) {
    if (typeof showToast === "function") {
      showToast("Please enter a Student ID and select a Subject.", "warning");
    }
    return;
  }

  const btn = document.getElementById("btn-predict");
  btn.disabled = true;
  btn.innerHTML = `<span class="spinner-border spinner-border-sm me-1"></span>Calculating...`;

  try {
    const url = `/api/prediction/predict?student_id=${encodeURIComponent(studentId)}&subject_id=${encodeURIComponent(subjectId)}`;
    const res = await fetch(url);
    const json = await res.json();

    if (!res.ok) {
      if (typeof showToast === "function") {
        showToast(json.message || "Failed to calculate prediction.", "danger");
      }
      return;
    }

    const data = json.data;
    renderSummaryCards(data);
    renderAdviceBox(data);
    renderMLPrediction(data.ml_prediction);
    renderTrendChart(data);
    renderSubjectWiseTable(data.subject_wise);

  } catch (err) {
    if (typeof showToast === "function") {
      showToast("Network error calculating prediction.", "danger");
    }
  } finally {
    btn.disabled = false;
    btn.innerHTML = `<i class="bi bi-lightning-charge me-1"></i>Predict`;
  }
}

/**
 * Render the three top summary cards: Current %, Predicted %, Risk Level
 */
function renderSummaryCards(data) {
  const currentEl   = document.getElementById("pred-current");
  const predictedEl = document.getElementById("pred-predicted");
  const riskEl      = document.getElementById("pred-risk");

  currentEl.textContent   = `${data.current_percentage.toFixed(1)}%`;
  predictedEl.textContent = `${data.predicted_percentage.toFixed(1)}%`;

  const badgeMap = {
    low:      { label: "SAFE",             cls: "text-success" },
    medium:   { label: "WARNING",          cls: "text-warning" },
    high:     { label: "CRITICAL",         cls: "text-danger" },
    no_data:  { label: "NO DATA",          cls: "text-secondary" },
  };

  const badge = badgeMap[data.risk_level] || { label: data.risk_level.toUpperCase(), cls: "text-secondary" };
  riskEl.textContent = badge.label;
  riskEl.className   = `fw-bold fs-3 ${badge.cls}`;
}

/**
 * Render attendance advice and shortage recovery guidance
 */
function renderAdviceBox(data) {
  const box   = document.getElementById("pred-advice-box");
  const icon  = document.getElementById("pred-advice-icon");
  const title = document.getElementById("pred-advice-title");
  const text  = document.getElementById("pred-advice-text");

  if (!box) return;
  box.classList.remove("d-none");

  if (!data.is_mathematically_possible) {
    box.className     = "alert alert-danger border shadow-sm p-3 mb-3";
    icon.className    = "bi bi-exclamation-triangle-fill fs-3 me-3 text-danger";
    title.textContent = "Attendance Shortage — Action Required";
    text.textContent  = data.explanation;
  } else if (data.classes_needed_for_75 > 0) {
    box.className     = "alert alert-warning border shadow-sm p-3 mb-3";
    icon.className    = "bi bi-exclamation-circle-fill fs-3 me-3 text-warning";
    title.textContent = `Shortage Warning — ${data.classes_needed_for_75} Class(es) Needed`;
    text.textContent  = data.explanation;
  } else if (data.classes_can_afford_to_miss > 0) {
    box.className     = "alert alert-success border shadow-sm p-3 mb-3";
    icon.className    = "bi bi-shield-check fs-3 me-3 text-success";
    title.textContent = `Attendance Safe — Buffer of ${data.classes_can_afford_to_miss} Class(es)`;
    text.textContent  = data.explanation;
  } else {
    box.className     = "alert alert-info border shadow-sm p-3 mb-3";
    icon.className    = "bi bi-info-circle-fill fs-3 me-3 text-info";
    title.textContent = "Attendance Status";
    text.textContent  = data.explanation;
  }
}

/**
 * Render the dedicated Traditional ML Prediction Card (Logistic Regression + Gradient Descent)
 */
function renderMLPrediction(mlData) {
  const card = document.getElementById("ml-prediction-card");
  if (!card) return;

  const badgeEl = document.getElementById("ml-model-badge");
  const trainedView = document.getElementById("ml-trained-view");
  const untrainedView = document.getElementById("ml-untrained-view");

  if (!mlData || !mlData.model_available || mlData.status !== "trained") {
    // Untrained or waiting state
    if (badgeEl) {
      badgeEl.className = "badge bg-secondary";
      badgeEl.textContent = "Untrained (Awaiting Semester Data)";
    }
    if (trainedView) trainedView.classList.add("d-none");
    if (untrainedView) untrainedView.classList.remove("d-none");

    const featDisplay = document.getElementById("ml-raw-features-display");
    if (featDisplay) {
      if (mlData && mlData.input_features) {
        featDisplay.innerHTML = Object.entries(mlData.input_features)
          .map(([k, v]) => `<div><span class="text-primary">${esc(k)}</span>: <strong>${v}</strong></div>`)
          .join("");
      } else {
        featDisplay.textContent = "ML classifier standby. Real feature extraction active upon query.";
      }
    }
    return;
  }

  // Trained ML model view
  if (badgeEl) {
    badgeEl.className = "badge bg-success";
    badgeEl.textContent = esc(mlData.model_version || "LogisticRegression_GD");
  }
  if (trainedView) trainedView.classList.remove("d-none");
  if (untrainedView) untrainedView.classList.add("d-none");

  // P(Safe) & P(Risk)
  const pSafe = (mlData.p_safe * 100);
  const pSafeBar = document.getElementById("ml-prob-safe-bar");
  const pSafeVal = document.getElementById("ml-prob-safe-val");
  const riskBadge = document.getElementById("ml-risk-badge");

  if (pSafeBar) {
    pSafeBar.style.width = `${Math.min(100, Math.max(0, pSafe))}%`;
    if (pSafe >= 60) {
      pSafeBar.className = "progress-bar bg-success";
    } else if (pSafe >= 30) {
      pSafeBar.className = "progress-bar bg-warning";
    } else {
      pSafeBar.className = "progress-bar bg-danger";
    }
  }

  if (pSafeVal) {
    pSafeVal.textContent = `${pSafe.toFixed(1)}%`;
  }

  if (riskBadge) {
    if (mlData.ml_risk_level === "low") {
      riskBadge.className = "badge bg-success px-3 py-2 fs-6";
      riskBadge.textContent = "SAFE (Low Risk)";
    } else if (mlData.ml_risk_level === "medium") {
      riskBadge.className = "badge bg-warning text-dark px-3 py-2 fs-6";
      riskBadge.textContent = "MODERATE RISK";
    } else {
      riskBadge.className = "badge bg-danger px-3 py-2 fs-6";
      riskBadge.textContent = "HIGH RISK (Shortage Likely)";
    }
  }

  // Feature weights table
  const tbody = document.getElementById("ml-features-tbody");
  if (tbody && mlData.input_features && mlData.weights) {
    const featureLabels = {
      current_percentage: "Current Attendance %",
      classes_remaining: "Classes Remaining",
      recent_trend: "Recent 14-Day Trend %",
      absence_streak: "Max Absence Streak",
      day_of_week_pattern: "Mon/Fri Absence Ratio",
    };

    tbody.innerHTML = Object.keys(mlData.input_features).map(k => {
      const label = featureLabels[k] || k;
      const val = mlData.input_features[k];
      const w = mlData.weights[k] ?? 0;
      let impact = `<span class="badge bg-light text-dark">Neutral</span>`;
      if (w > 0.05) {
        impact = `<span class="badge bg-success text-white">+ Protects</span>`;
      } else if (w < -0.05) {
        impact = `<span class="badge bg-danger text-white">- Increases Risk</span>`;
      }
      return `
        <tr>
          <td><code>${esc(k)}</code> <span class="text-muted small">(${esc(label)})</span></td>
          <td class="fw-semibold">${val}</td>
          <td><code>${w >= 0 ? "+" : ""}${w.toFixed(4)}</code></td>
          <td>${impact}</td>
        </tr>
      `;
    }).join("");
  }
}

/**
 * Render Subject-wise prediction table
 */
function renderSubjectWiseTable(subjectList) {
  const tbody = document.querySelector("#table-subjectwise-pred tbody");
  if (!tbody) return;

  if (!subjectList || subjectList.length === 0) {
    tbody.innerHTML = `<tr><td colspan="5" class="text-center text-muted py-3">No subjects available</td></tr>`;
    return;
  }

  tbody.innerHTML = subjectList.map(s => {
    let riskBadge = `<span class="badge bg-secondary">—</span>`;
    if (s.risk_level === "low") {
      riskBadge = `<span class="badge bg-success">Safe</span>`;
    } else if (s.risk_level === "medium") {
      riskBadge = `<span class="badge bg-warning text-dark">Warning</span>`;
    } else if (s.risk_level === "high") {
      riskBadge = `<span class="badge bg-danger">Critical</span>`;
    } else if (s.risk_level === "no_data") {
      riskBadge = `<span class="badge bg-secondary">No Classes</span>`;
    }

    let neededHtml = "—";
    if (!s.is_possible) {
      neededHtml = `<span class="text-danger fw-semibold"><i class="bi bi-x-circle me-1"></i>Impossible</span>`;
    } else if (s.classes_needed > 0) {
      neededHtml = `<span class="badge bg-warning text-dark">${s.classes_needed} class(es) needed</span>`;
    } else if (s.total_conducted > 0) {
      neededHtml = `<span class="text-success small"><i class="bi bi-check-circle me-1"></i>Safe (can miss ${s.can_miss})</span>`;
    } else {
      neededHtml = `<span class="text-muted small">No classes held</span>`;
    }

    return `
      <tr>
        <td><code>${esc(s.subject_code)}</code> — ${esc(s.subject_name)}</td>
        <td class="fw-semibold">${s.current_percentage.toFixed(1)}% <span class="text-muted small">(${s.attended_classes}/${s.total_conducted})</span></td>
        <td>${s.predicted_percentage.toFixed(1)}%</td>
        <td>${riskBadge}</td>
        <td>${neededHtml}</td>
      </tr>
    `;
  }).join("");
}

/**
 * Render Chart.js attendance trend line with 75% threshold
 */
function renderTrendChart(data) {
  const canvas = document.getElementById("chart-pred-trend");
  if (!canvas || typeof Chart === "undefined") return;

  const trendData = data.trend || [];

  if (trendChart) {
    trendChart.destroy();
    trendChart = null;
  }

  if (trendData.length === 0) {
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.font = "13px Inter, sans-serif";
    ctx.fillStyle = "#888";
    ctx.textAlign = "center";
    ctx.fillText("No attendance history recorded yet for this subject.", canvas.width / 2, 60);
    return;
  }

  const labels = trendData.map(t => `#${t.class_number} (${t.session_date})`);
  const points = trendData.map(t => t.cumulative_percentage);
  const threshLine = new Array(trendData.length).fill(75.0);

  trendChart = new Chart(canvas, {
    type: "line",
    data: {
      labels: labels,
      datasets: [
        {
          label: "Cumulative Attendance %",
          data: points,
          borderColor: "#0d6efd",
          backgroundColor: "rgba(13, 110, 253, 0.1)",
          fill: true,
          tension: 0.2,
          pointRadius: 4,
          pointHoverRadius: 6,
        },
        {
          label: "75% Threshold",
          data: threshLine,
          borderColor: "#dc3545",
          borderDash: [5, 5],
          pointRadius: 0,
          fill: false,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: {
          min: 0,
          max: 100,
          ticks: {
            callback: (val) => val + "%",
          },
        },
      },
      plugins: {
        tooltip: {
          callbacks: {
            label: (ctx) => `${ctx.dataset.label}: ${ctx.parsed.y}%`,
          },
        },
      },
    },
  });
}

/**
 * Run What-If simulation
 */
async function runWhatIf() {
  const studentId = document.getElementById("pred-student-id").value.trim();
  const subjectId = document.getElementById("pred-subject").value;
  const extraVal  = document.getElementById("whatif-classes").value;
  const extra     = parseInt(extraVal, 10);

  if (!studentId || !subjectId) {
    if (typeof showToast === "function") {
      showToast("Please enter a Student ID and select a Subject.", "warning");
    }
    return;
  }

  if (isNaN(extra) || extra < 0) {
    if (typeof showToast === "function") {
      showToast("Please enter a valid non-negative number of classes.", "warning");
    }
    return;
  }

  const btn = document.getElementById("btn-whatif");
  btn.disabled = true;

  try {
    const url = `/api/prediction/what-if?student_id=${encodeURIComponent(studentId)}&subject_id=${encodeURIComponent(subjectId)}&extra_classes=${extra}`;
    const res = await fetch(url);
    const json = await res.json();

    if (!res.ok) {
      if (typeof showToast === "function") {
        showToast(json.message || "What-if simulation failed.", "danger");
      }
      return;
    }

    const data = json.data;
    const resultContainer = document.getElementById("whatif-result");
    const msgEl = document.getElementById("whatif-msg");

    resultContainer.classList.remove("d-none");

    const isSafe = data.predicted_percentage >= 75.0;
    msgEl.className = isSafe
      ? "alert alert-success p-2 small mb-0"
      : "alert alert-warning p-2 small mb-0";

    msgEl.innerHTML = `
      <div class="fw-semibold mb-1">${esc(data.message)}</div>
      <div class="text-muted small">
        Projected: <strong>${data.projected_attended} / ${data.projected_conducted}</strong> classes
        (${data.predicted_percentage.toFixed(1)}%)
      </div>
    `;

  } catch (err) {
    if (typeof showToast === "function") {
      showToast("Network error running what-if simulation.", "danger");
    }
  } finally {
    btn.disabled = false;
  }
}

/**
 * HTML escaping helper
 */
function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}
