/**
 * academic.js
 * ===========
 * Frontend client logic for Academic Performance Prediction.
 * Connects UI form controls (Academic & Attendance Metrics) to the
 * /api/academic/predict endpoint.
 */

document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("academic-form");
  const submitBtn = document.getElementById("btn-submit-predict");

  // Result Elements
  const resPlaceholder = document.getElementById("res-placeholder");
  const resContent = document.getElementById("res-content");
  const resGrade = document.getElementById("res-grade");
  const resPercentage = document.getElementById("res-percentage");
  const resBandBadge = document.getElementById("res-band-badge");
  const resModelInfo = document.getElementById("res-model-info");
  const resMae = document.getElementById("res-mae");
  const resRmse = document.getElementById("res-rmse");
  const resR2 = document.getElementById("res-r2");
  const resFeaturesList = document.getElementById("res-features-list");
  const benchmarkTbody = document.getElementById("benchmark-tbody");

  // ── Gather Form Data ─────────────────────────────────────────────────
  function gatherFormData() {
    const g1Val = parseFloat(document.getElementById("field-G1").value);
    const g2Val = parseFloat(document.getElementById("field-G2").value);
    const failuresVal = parseInt(document.getElementById("field-failures").value, 10);
    const studytimeVal = parseInt(document.getElementById("field-studytime").value, 10);

    if (isNaN(g1Val) || g1Val < 0 || g1Val > 20) {
      throw new Error("First Period Grade (G1) must be a valid number between 0 and 20.");
    }
    if (isNaN(g2Val) || g2Val < 0 || g2Val > 20) {
      throw new Error("Second Period Grade (G2) must be a valid number between 0 and 20.");
    }
    if (isNaN(failuresVal) || failuresVal < 0 || failuresVal > 4) {
      throw new Error("Past Failures must be between 0 and 4.");
    }
    if (isNaN(studytimeVal) || studytimeVal < 1 || studytimeVal > 4) {
      throw new Error("Study Time must be selected between 1 and 4.");
    }

    return {
      G1: g1Val,
      G2: g2Val,
      failures: failuresVal,
      studytime: studytimeVal,
      mode: "mid"
    };
  }

  // ── Render Prediction Result ─────────────────────────────────────────
  function displayResult(result) {
    resPlaceholder.classList.add("d-none");
    resContent.classList.remove("d-none");

    resGrade.textContent = `${result.predicted_grade.toFixed(1)} / 20`;
    resPercentage.textContent = `Continuous Equivalent: ${result.percentage}%`;

    // Qualitative Band Badge
    resBandBadge.textContent = result.qualitative_band;
    resBandBadge.className = `badge px-3 py-2 fs-6 bg-${result.band_css}`;

    // Expected Error Information
    resModelInfo.innerHTML = `<strong>${result.model_name}</strong> &bull; Trained on Academic &amp; Attendance Data`;
    resMae.textContent = `±${result.expected_error.test_mae.toFixed(2)} pts`;
    resRmse.textContent = result.expected_error.test_rmse.toFixed(2);
    resR2.textContent = `${result.expected_error.test_r2 >= 0 ? '+' : ''}${result.expected_error.test_r2.toFixed(3)}`;

    // Relative Coefficient Magnitude Breakdown
    resFeaturesList.innerHTML = "";
    if (result.top_features && result.top_features.length > 0) {
      const featureLabels = {
        G2: "Second Period Grade (G2)",
        G1: "First Period Grade (G1)",
        failures: "Past Class Failures (failures)",
        studytime: "Weekly Study Time (studytime)"
      };

      result.top_features.forEach((feat, index) => {
        const pct = (feat.importance * 100).toFixed(1);
        const displayName = featureLabels[feat.feature] || feat.feature;
        const signInfo = feat.coefficient !== undefined ? (feat.coefficient >= 0 ? "+&beta;" : "-&beta;") : "";

        const div = document.createElement("div");
        div.className = "mb-2 p-2 border rounded-2 bg-light";
        div.innerHTML = `
          <div class="d-flex justify-content-between align-items-center small mb-1">
            <span class="text-dark fw-medium">${index + 1}. ${displayName}</span>
            <span class="badge bg-secondary-subtle text-dark">${pct}% ${signInfo ? `<span class="text-muted small ms-1">(${signInfo})</span>` : ''}</span>
          </div>
          <div class="progress" style="height: 7px;">
            <div class="progress-bar ${index === 0 ? 'bg-primary' : (index === 1 ? 'bg-info' : (index === 2 ? 'bg-warning' : 'bg-secondary'))}"
                 role="progressbar"
                 style="width: ${Math.max(4, Math.min(100, parseFloat(pct)))}%"
                 aria-valuenow="${pct}" aria-valuemin="0" aria-valuemax="100"></div>
          </div>
        `;
        resFeaturesList.appendChild(div);
      });
    }

    // Smooth scroll to result on mobile screens
    if (window.innerWidth < 992) {
      resContent.scrollIntoView({ behavior: "smooth" });
    }
  }

  // ── Handle Form Submit ───────────────────────────────────────────────
  form.addEventListener("submit", async (e) => {
    e.preventDefault();

    let payload;
    try {
      payload = gatherFormData();
    } catch (err) {
      alert(err.message);
      return;
    }

    submitBtn.disabled = true;
    const originalText = submitBtn.innerHTML;
    submitBtn.innerHTML = `<span class="spinner-border spinner-border-sm me-2"></span>Computing Prediction...`;

    try {
      const response = await fetch("/api/academic/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      const resJson = await response.json();

      if (!response.ok || resJson.status !== "success") {
        throw new Error(resJson.message || "Failed to calculate academic prediction.");
      }

      displayResult(resJson.data);
    } catch (err) {
      alert(`Prediction Error: ${err.message}`);
    } finally {
      submitBtn.disabled = false;
      submitBtn.innerHTML = originalText;
    }
  });

  // ── Dynamic Benchmark Table Synchronization ──────────────────────────
  async function loadBenchmarkMetadata() {
    try {
      const res = await fetch("/api/academic/metadata");
      if (res.ok) {
        const json = await res.json();
        if (json.status === "success" && json.data && json.data.scenarios) {
          const scen = json.data.scenarios["setting_a_mid_semester"];
          if (scen && scen.models) {
            benchmarkTbody.innerHTML = "";
            const modelOrder = ["Linear_Regression", "Random_Forest", "Decision_Tree"];
            modelOrder.forEach(key => {
              const m = scen.models[key];
              if (!m) return;
              const tr = document.createElement("tr");
              const isBest = (m.model_name === scen.best_model);
              tr.innerHTML = `
                <td class="ps-3 ${isBest ? 'fw-bold text-primary' : ''}">
                  ${m.model_name} ${isBest ? '<i class="bi bi-star-fill text-warning ms-1"></i>' : ''}
                </td>
                <td>${m.cv_mae_mean.toFixed(3)}</td>
                <td>${m.test_mae.toFixed(3)}</td>
                <td class="pe-3 ${m.test_r2 > 0.5 ? 'text-success fw-bold' : 'text-primary'}">
                  ${m.test_r2 >= 0 ? '+' : ''}${m.test_r2.toFixed(3)}
                </td>
              `;
              benchmarkTbody.appendChild(tr);
            });
          }
        }
      }
    } catch (err) {
      console.warn("Could not load dynamic benchmark table:", err);
    }
  }

  loadBenchmarkMetadata();
});
