/**
 * learnmap.js
 * ===========
 * Frontend client logic for LearnMap AI:
 * - Robust input validation across 5 core study behaviour dimensions
 * - Disables submit button during processing to prevent duplicate submissions
 * - Handles asynchronous API calls to /api/learnmap/analyze
 * - Shows green success alert on successful completion
 * - Shows red error alert only when an actual error occurs
 * - Renders assigned learning group, key observations, practical recommendations,
 *   weekly study plan, helpful tips, and metric comparison against group average
 */

document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("learnmap-form");
  const btnAnalyze = document.getElementById("btn-analyze");
  const btnReset = document.getElementById("btn-reset");

  const statePlaceholder = document.getElementById("state-placeholder");
  const stateLoading = document.getElementById("state-loading");
  const stateError = document.getElementById("state-error");
  const stateSuccess = document.getElementById("state-success");
  const stateResults = document.getElementById("state-results");

  const errorTitle = document.getElementById("error-title");
  const errorMessage = document.getElementById("error-message");
  const successTitle = document.getElementById("success-title");
  const successMessage = document.getElementById("success-message");

  // Results elements
  const resGroupName = document.getElementById("res-group-name");
  const resGroupBadge = document.getElementById("res-group-badge");
  const resMatchPct = document.getElementById("res-match-pct");
  const resPatternSummary = document.getElementById("res-pattern-summary");
  const resObservationsList = document.getElementById("res-observations-list");

  const resRecommendationsList = document.getElementById("res-recommendations-list");
  const resPlanList = document.getElementById("res-plan-list");
  const resTipsCard = document.getElementById("res-tips-card");
  const resTipsList = document.getElementById("res-tips-list");

  const metricBarsContainer = document.getElementById("metric-bars-container");

  const originalBtnHtml = btnAnalyze ? btnAnalyze.innerHTML : '<i class="bi bi-compass me-1"></i>Analyse Study Habits';

  function showLoading() {
    if (statePlaceholder) statePlaceholder.classList.add("d-none");
    if (stateError) stateError.classList.add("d-none");
    if (stateSuccess) stateSuccess.classList.add("d-none");
    if (stateResults) stateResults.classList.add("d-none");
    if (stateLoading) stateLoading.classList.remove("d-none");

    if (btnAnalyze) {
      btnAnalyze.disabled = true;
      btnAnalyze.innerHTML = '<span class="spinner-border spinner-border-sm me-2" role="status" aria-hidden="true"></span>Analysing...';
    }
  }

  function hideLoading() {
    if (stateLoading) stateLoading.classList.add("d-none");
    if (btnAnalyze) {
      btnAnalyze.disabled = false;
      btnAnalyze.innerHTML = originalBtnHtml;
    }
  }

  function showError(title, msg) {
    hideLoading();
    if (stateResults) stateResults.classList.add("d-none");
    if (stateSuccess) stateSuccess.classList.add("d-none");
    if (statePlaceholder) statePlaceholder.classList.add("d-none");

    if (errorTitle) errorTitle.textContent = title || "Analysis Could Not Complete";
    if (errorMessage) errorMessage.textContent = msg || "An error occurred while analyzing study habits.";
    if (stateError) stateError.classList.remove("d-none");
  }

  function showSuccess(msg) {
    if (successTitle) successTitle.textContent = "Analysis Complete";
    if (successMessage) successMessage.textContent = msg || "Here are your study profile results and personalized recommendations.";
    if (stateSuccess) stateSuccess.classList.remove("d-none");
  }

  function resetView() {
    if (form) form.reset();
    if (stateResults) stateResults.classList.add("d-none");
    if (stateLoading) stateLoading.classList.add("d-none");
    if (stateError) stateError.classList.add("d-none");
    if (stateSuccess) stateSuccess.classList.add("d-none");
    if (statePlaceholder) statePlaceholder.classList.remove("d-none");
    if (btnAnalyze) {
      btnAnalyze.disabled = false;
      btnAnalyze.innerHTML = originalBtnHtml;
    }
  }

  if (btnReset) {
    btnReset.addEventListener("click", resetView);
  }

  if (form) {
    form.addEventListener("submit", async (e) => {
      e.preventDefault();

      // Read form inputs (5 features)
      const studyHoursEl = document.getElementById("field-study-hours");
      const revisionFreqEl = document.getElementById("field-revision-freq");
      const practicalFreqEl = document.getElementById("field-practical-freq");
      const attendanceEl = document.getElementById("field-attendance");
      const marksEl = document.getElementById("field-marks");

      const studyHoursVal = studyHoursEl ? studyHoursEl.value : "";
      const revisionFreqVal = revisionFreqEl ? revisionFreqEl.value : "";
      const practicalFreqVal = practicalFreqEl ? practicalFreqEl.value : "";
      const attendanceVal = attendanceEl ? attendanceEl.value : "";
      const marksVal = marksEl ? marksEl.value : "";

      const studyHours = parseFloat(studyHoursVal);
      const revisionFreq = parseInt(revisionFreqVal, 10);
      const practicalFreq = parseInt(practicalFreqVal, 10);
      const attendance = parseFloat(attendanceVal);
      const marks = parseFloat(marksVal);

      // Client-side validation
      if (isNaN(studyHours) || studyHours < 0.0 || studyHours > 80.0) {
        showError("Invalid Input", "Please enter valid weekly study hours between 0.0 and 80.0 hours per week.");
        return;
      }
      if (isNaN(revisionFreq) || revisionFreq < 1 || revisionFreq > 4) {
        showError("Invalid Input", "Please select how often you review course material.");
        return;
      }
      if (isNaN(practicalFreq) || practicalFreq < 1 || practicalFreq > 4) {
        showError("Invalid Input", "Please select how often you engage in practical or lab activities.");
        return;
      }
      if (isNaN(attendance) || attendance < 0.0 || attendance > 100.0) {
        showError("Invalid Input", "Please enter a valid attendance percentage between 0.0% and 100.0%.");
        return;
      }
      if (isNaN(marks) || marks < 0.0 || marks > 100.0) {
        showError("Invalid Input", "Please enter valid assessment marks between 0.0 and 100.0%.");
        return;
      }

      const payload = {
        study_hours_per_week: studyHours,
        revision_frequency: revisionFreq,
        practical_frequency: practicalFreq,
        attendance_percentage: attendance,
        current_marks: marks,
      };

      showLoading();

      try {
        const response = await fetch("/api/learnmap/analyze", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "Accept": "application/json",
          },
          body: JSON.stringify(payload),
        });

        let resData;
        try {
          resData = await response.json();
        } catch (jsonErr) {
          showError("Response Error", "Server returned a non-JSON or malformed response.");
          return;
        }

        const isSuccess = response.ok && (resData.status === "success" || resData.success === true);

        if (!isSuccess) {
          const errMsg = resData.message || (resData.details ? String(resData.details) : "Failed to analyze study habits.");
          showError("Analysis Could Not Complete", errMsg);
          return;
        }

        // Render success notice and analysis results
        hideLoading();
        showSuccess(resData.message || "Here are your study profile results and personalized recommendations.");
        renderAnalysisResults(resData.data);

      } catch (err) {
        showError("Network Error", "Unable to communicate with the LearnMap AI service. Please check your network or server status.");
      } finally {
        if (btnAnalyze) {
          btnAnalyze.disabled = false;
          btnAnalyze.innerHTML = originalBtnHtml;
        }
      }
    });
  }

  function renderAnalysisResults(data) {
    if (!data) return;

    const group = data.learning_group || {};
    const observations = data.key_observations || [];
    const recs = data.practical_recommendations || [];
    const plan = data.weekly_study_plan || [];
    const tips = data.helpful_tips || [];
    const comp = data.metric_comparison || {};

    // 1. Learning Group Card
    if (resGroupName) resGroupName.textContent = group.name || "Learning Group";
    if (resGroupBadge) {
      resGroupBadge.textContent = group.name || "Learning Group";
      resGroupBadge.className = `badge fs-6 px-3 py-2 bg-${group.badge_class || "primary"}`;
    }
    if (resMatchPct) {
      const matchVal = group.match_percentage !== undefined ? group.match_percentage : 85;
      resMatchPct.textContent = `${matchVal}% Profile Match`;
    }
    if (resPatternSummary) {
      resPatternSummary.textContent = data.study_pattern_summary || "";
    }

    // Key Observations List
    if (resObservationsList) {
      resObservationsList.innerHTML = "";
      observations.forEach((item) => {
        const li = document.createElement("li");
        li.className = "col-sm-6 mb-1";
        li.innerHTML = `<i class="bi bi-check2-circle text-primary me-2"></i><span>${escapeHtml(item)}</span>`;
        resObservationsList.appendChild(li);
      });
    }

    // 2. Three Practical Recommendations
    if (resRecommendationsList) {
      resRecommendationsList.innerHTML = "";
      recs.forEach((item) => {
        const li = document.createElement("li");
        li.className = "mb-2";
        li.innerHTML = `<i class="bi bi-lightbulb-fill text-primary me-2"></i><span>${escapeHtml(item)}</span>`;
        resRecommendationsList.appendChild(li);
      });
    }

    // 3. Suggested Weekly Study Plan
    if (resPlanList) {
      resPlanList.innerHTML = "";
      plan.forEach((item) => {
        const li = document.createElement("li");
        li.className = "mb-2";
        li.innerHTML = `<i class="bi bi-calendar-check text-success me-2"></i><span>${escapeHtml(item)}</span>`;
        resPlanList.appendChild(li);
      });
    }

    // 4. Contextual Helpful Tips (show if present, otherwise hide)
    if (resTipsCard && resTipsList) {
      if (tips && tips.length > 0) {
        resTipsList.innerHTML = "";
        tips.forEach((tip) => {
          const li = document.createElement("li");
          li.className = "mb-2 text-dark";
          li.innerHTML = `<i class="bi bi-info-circle-fill text-warning me-2"></i><span>${escapeHtml(tip)}</span>`;
          resTipsList.appendChild(li);
        });
        resTipsCard.classList.remove("d-none");
      } else {
        resTipsCard.classList.add("d-none");
      }
    }

    // 5. Metric Comparison Breakdown
    if (metricBarsContainer) {
      renderMetricBars(comp);
    }

    // Display the results container
    if (stateResults) {
      stateResults.classList.remove("d-none");
    }
  }

  function renderMetricBars(comp) {
    if (!metricBarsContainer) return;
    metricBarsContainer.innerHTML = "";

    const metricsConfig = [
      { key: "study_hours", label: "Weekly Study Time", unit: "hrs/wk", max: 40 },
      { key: "attendance", label: "Lecture Attendance", unit: "%", max: 100 },
      { key: "marks", label: "Current Marks", unit: "%", max: 100 },
      { key: "revision_frequency", label: "Revision Frequency", unit: "/ 4", max: 4 },
      { key: "practical_frequency", label: "Practical Activity", unit: "/ 4", max: 4 },
    ];

    metricsConfig.forEach((cfg) => {
      const item = comp[cfg.key];
      if (!item) return;

      const studentVal = item.student;
      const clusterVal = item.cluster_avg;

      const studentPct = Math.min(100, Math.max(5, (studentVal / cfg.max) * 100));
      const clusterPct = Math.min(100, Math.max(5, (clusterVal / cfg.max) * 100));

      const col = document.createElement("div");
      col.className = "col-md-6";
      col.innerHTML = `
        <div class="p-3 border rounded-3 bg-light">
          <div class="d-flex justify-content-between align-items-center mb-1">
            <span class="fw-semibold small">${escapeHtml(cfg.label)}</span>
            <span class="badge bg-primary-subtle text-primary border border-primary-subtle small">${studentVal} ${escapeHtml(cfg.unit)} (You)</span>
          </div>
          <div class="progress mb-2" style="height: 10px;">
            <div class="progress-bar bg-primary" role="progressbar" style="width: ${studentPct}%" aria-valuenow="${studentVal}" aria-valuemin="0" aria-valuemax="${cfg.max}"></div>
          </div>
          <div class="d-flex justify-content-between small text-muted">
            <span>Learning Group Average: <strong>${clusterVal} ${escapeHtml(cfg.unit)}</strong></span>
            <span>Ref Max: ${cfg.max}</span>
          </div>
          <div class="progress" style="height: 6px;">
            <div class="progress-bar bg-secondary opacity-50" role="progressbar" style="width: ${clusterPct}%" aria-valuenow="${clusterVal}" aria-valuemin="0" aria-valuemax="${cfg.max}"></div>
          </div>
        </div>
      `;
      metricBarsContainer.appendChild(col);
    });
  }

  function escapeHtml(str) {
    if (!str) return "";
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }
});
