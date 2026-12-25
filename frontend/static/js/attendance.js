"use strict";

/**
 * attendance.js  —  Mark Attendance page with Face Recognition & AI Study Planner Sync
 * ====================================================================================
 * Workflow:
 *   1. Faculty selects Subject, Date, Slot, Lecture #, and Topic taught.
 *   2. Faculty starts camera attendance -> YuNet face detection & SFace recognition.
 *   3. Recognized students are marked Present automatically in real time.
 *   4. Undetected students are tracked in the live Remaining counter (never marked absent early).
 *   5. Faculty clicks "Finish Attendance" -> Review modal shows Detected Present & Undetected.
 *   6. Faculty confirms -> Saves all attendance; absent students get automatic AI Study Planner makeup tasks.
 *   7. Fallback: Faculty can click "Mark Manually (No Camera)" to open the review roster directly.
 */

// ── State ─────────────────────────────────────────────────────────────────
let sessionActive       = false;
let captureInterval     = null;
let cameraStream        = null;

let sessionSubjectId    = null;
let sessionDate         = null;
let sessionSlot         = null;
let sessionLectureNum   = null;
let sessionTopicName    = null;

let subjectsList        = [];
let eligibleStudents    = [];
const markedThisSession = new Set(); // student_id strings marked present
let reviewRosterState   = [];        // array of { student, status, is_detected, confidence }
let reviewModalInstance = null;
let _noEmbeddingWarnShown = false;

// ── DOM refs ──────────────────────────────────────────────────────────────
let elSubject, elDate, elSlot, elLectureNum, elTopic, elCustomTopic;
let btnStart, btnFinish, btnStop, btnManual;
let badgeLive, badgeSessionStatus, liveInstructions;
let badgeDept, badgeSem, classInfoDiv;
let cntTotal, cntPresent, cntRemaining, cntUnknown;
let recognisedTbody;
let cameraVideo, overlayCanvas;
let sessionAlert;

// ── Init ──────────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  // Elements
  elSubject          = document.getElementById("att-subject");
  elDate             = document.getElementById("att-date");
  elSlot             = document.getElementById("att-slot");
  elLectureNum       = document.getElementById("att-lecture-num");
  elTopic            = document.getElementById("att-topic");
  elCustomTopic      = document.getElementById("att-custom-topic");

  btnStart           = document.getElementById("btn-start-session");
  btnFinish          = document.getElementById("btn-finish-attendance");
  btnStop            = document.getElementById("btn-stop-session");
  btnManual          = document.getElementById("btn-manual-attendance");

  badgeLive          = document.getElementById("badge-live");
  badgeSessionStatus = document.getElementById("badge-session-status");
  liveInstructions   = document.getElementById("live-instructions");

  badgeDept          = document.getElementById("badge-dept");
  badgeSem           = document.getElementById("badge-sem");
  classInfoDiv       = document.getElementById("att-class-info");

  cntTotal           = document.getElementById("counter-total");
  cntPresent         = document.getElementById("counter-present");
  cntRemaining       = document.getElementById("counter-remaining");
  cntUnknown         = document.getElementById("counter-unknown");

  recognisedTbody    = document.querySelector("#table-recognised tbody");
  cameraVideo        = document.getElementById("att-camera");
  overlayCanvas      = document.getElementById("att-overlay");

  // Session-level alert container
  sessionAlert = document.createElement("div");
  sessionAlert.id = "session-alert";
  sessionAlert.className = "d-none mb-3";
  btnStart.closest(".card-body").prepend(sessionAlert);

  // Default date = today
  elDate.valueAsDate = new Date();

  // Listeners
  elSubject.addEventListener("change", onSubjectChange);
  elDate.addEventListener("change", handleSessionParamsChange);
  elSlot.addEventListener("input", handleSessionParamsChange);
  elLectureNum.addEventListener("input", onLectureNumChange);
  elTopic.addEventListener("change", onTopicChange);

  btnStart.addEventListener("click", startSession);
  btnFinish.addEventListener("click", () => finishAttendanceSession(false));
  btnStop.addEventListener("click", cancelSession);
  btnManual.addEventListener("click", () => finishAttendanceSession(true));

  // Modal confirm button
  const btnConfirmSave = document.getElementById("btn-confirm-save-attendance");
  if (btnConfirmSave) {
    btnConfirmSave.addEventListener("click", saveFinalAttendance);
  }

  // Status toggle handler in recognised table
  if (recognisedTbody) {
    recognisedTbody.addEventListener("click", async (e) => {
      const btn = e.target.closest(".btn-toggle-status");
      if (!btn) return;
      const recordId = btn.getAttribute("data-record-id");
      const currentStatus = btn.getAttribute("data-current-status");
      const newStatus = currentStatus === "absent" ? "present" : "absent";
      btn.disabled = true;
      try {
        const res = await fetch(`/api/attendance/records/${recordId}`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ status: newStatus }),
        });
        if (res.ok) {
          const sSub = elSubject ? elSubject.value : null;
          const sDate = elDate ? elDate.value : null;
          const sSlot = elSlot ? elSlot.value.trim() : null;
          await loadExistingSessionRecords(sSub, sDate, sSlot);
        } else {
          const err = await res.json();
          alert("Could not update attendance: " + (err.message || "Unknown error"));
          btn.disabled = false;
        }
      } catch (err) {
        alert("Network error: " + err.message);
        btn.disabled = false;
      }
    });
  }

  // Cleanup on unload
  window.addEventListener("pagehide", cancelSession);
  window.addEventListener("beforeunload", cancelSession);

  // Load initial dropdowns
  loadSubjects();
});

// ── Load subjects & populate setup ─────────────────────────────────────────
async function loadSubjects() {
  try {
    const res = await fetch("/api/attendance/session-setup");
    const json = await res.json();

    if (!res.ok) {
      showSessionAlert("Could not load subjects: " + (json.message || "server error."), "warning");
      return;
    }

    subjectsList = json.data?.subjects ?? [];

    if (subjectsList.length === 0) {
      elSubject.innerHTML = `<option value="">No subjects yet — add one on Subjects page</option>`;
      elSubject.disabled = true;
      showSessionAlert('No subjects found. <a href="/subjects" class="alert-link">Create a subject</a> first.', "info");
      return;
    }

    elSubject.innerHTML = `<option value="">Select subject</option>` +
      subjectsList.map(s =>
        `<option value="${s.id}">${esc(s.subject_code)} — ${esc(s.subject_name)}</option>`
      ).join("");

    elSubject.disabled = false;
    clearSessionAlert();
  } catch {
    showSessionAlert("Network error loading subjects. Is the server running?", "danger");
  }
}

// ── Subject selection handler ─────────────────────────────────────────────
async function onSubjectChange() {
  const subId = parseInt(elSubject.value, 10);
  markedThisSession.clear();
  if (cntUnknown) cntUnknown.textContent = "0";
  if (recognisedTbody) {
    recognisedTbody.innerHTML = '<tr><td colspan="7" class="text-center text-muted py-3">Session not started</td></tr>';
  }

  if (!subId) {
    classInfoDiv.classList.add("d-none");
    elTopic.innerHTML = `<option value="">Select syllabus topic...</option><option value="__custom__">Other / Custom topic...</option>`;
    elCustomTopic.classList.add("d-none");
    eligibleStudents = [];
    updateCounters(0, 0, 0);
    checkReady();
    return;
  }

  const subject = subjectsList.find(s => s.id === subId);
  if (subject) {
    // Show dept and semester
    classInfoDiv.classList.remove("d-none");
    badgeDept.textContent = "Dept: " + (subject.department || "Any");
    badgeSem.textContent  = "Sem: "  + (subject.semester || "All");

    // Populate topics dropdown
    const topics = subject.syllabus_topics || [];
    let topicOptions = `<option value="">Select syllabus topic...</option>`;
    topics.forEach(t => {
      topicOptions += `<option value="${esc(t.topic_name)}" data-lecture="${t.lecture_order}">Lecture ${t.lecture_order}: ${esc(t.topic_name)}</option>`;
    });
    topicOptions += `<option value="__custom__">Other / Custom topic...</option>`;
    elTopic.innerHTML = topicOptions;
    elCustomTopic.classList.add("d-none");
    elCustomTopic.value = "";

    // Set estimated lecture number based on conducted sessions
    const estimatedLecture = (subject.conducted || 0) + 1;
    if (!elLectureNum.value) {
      elLectureNum.value = estimatedLecture;
    }
    matchTopicWithLecture(parseInt(elLectureNum.value, 10));
  }

  // Fetch eligible students for this subject
  try {
    const res = await fetch(`/api/attendance/eligible-students?subject_id=${subId}`);
    if (res.ok) {
      const json = await res.json();
      eligibleStudents = json.data || [];
    } else {
      eligibleStudents = [];
    }
  } catch (err) {
    console.warn("Could not load eligible students:", err);
    eligibleStudents = [];
  }

  // Update counters
  updateCounters(eligibleStudents.length, 0, eligibleStudents.length);

  // Check existing session records if date and slot are filled
  handleSessionParamsChange();
}

// ── Lecture # and Topic sync ──────────────────────────────────────────────
function onLectureNumChange() {
  const lecNum = parseInt(elLectureNum.value, 10);
  if (lecNum) {
    matchTopicWithLecture(lecNum);
  }
  checkReady();
}

function matchTopicWithLecture(lecNum) {
  if (!lecNum) return;
  for (let i = 0; i < elTopic.options.length; i++) {
    const opt = elTopic.options[i];
    if (parseInt(opt.getAttribute("data-lecture"), 10) === lecNum) {
      elTopic.selectedIndex = i;
      elCustomTopic.classList.add("d-none");
      return;
    }
  }
}

function onTopicChange() {
  if (elTopic.value === "__custom__") {
    elCustomTopic.classList.remove("d-none");
    elCustomTopic.focus();
  } else {
    elCustomTopic.classList.add("d-none");
    const selectedOpt = elTopic.options[elTopic.selectedIndex];
    const lecOrder = selectedOpt ? selectedOpt.getAttribute("data-lecture") : null;
    if (lecOrder) {
      elLectureNum.value = lecOrder;
    }
  }
  checkReady();
}

function getSelectedTopicName() {
  if (elTopic.value === "__custom__") {
    return elCustomTopic.value.trim() || "Custom Topic";
  }
  return elTopic.value.trim();
}

// ── Readiness & Validation ────────────────────────────────────────────────
function handleSessionParamsChange() {
  checkReady();
  const subId   = elSubject.value;
  const dateVal = elDate.value;
  const slotVal = elSlot.value.trim();
  if (subId && dateVal && slotVal && !sessionActive) {
    loadExistingSessionRecords(parseInt(subId, 10), dateVal, slotVal);
  }
}

function checkReady() {
  const ready = Boolean(elSubject.value && elDate.value && elSlot.value.trim());
  btnStart.disabled  = !ready;
  btnManual.disabled = !ready;
  if (ready) {
    liveInstructions.textContent = "Ready to start session or mark manually";
  } else {
    liveInstructions.textContent = "Select subject, date, and slot to begin";
  }
}

function updateCounters(total, present, remaining) {
  cntTotal.textContent     = String(total);
  cntPresent.textContent   = String(present);
  cntRemaining.textContent = String(remaining);
}

// ── Start Camera Session (Step 2) ─────────────────────────────────────────
async function startSession() {
  clearSessionAlert();

  const subjectId    = elSubject.value;
  const sessionDate_ = elDate.value;
  const sessionSlot_ = elSlot.value.trim();
  const lecNum       = parseInt(elLectureNum.value, 10) || null;
  const topicName    = getSelectedTopicName() || null;

  // 1. Validate session with backend
  try {
    const res = await fetch("/api/attendance/session/validate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        subject_id:   parseInt(subjectId, 10),
        session_date: sessionDate_,
        session_slot: sessionSlot_,
      }),
    });
    const json = await res.json();
    if (!res.ok) {
      showSessionAlert(json.message || "Session validation failed.", "danger");
      return;
    }
  } catch {
    showSessionAlert("Network error during session validation.", "danger");
    return;
  }

  // 2. Request camera
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
  } catch (err) {
    let msg = "Camera error: " + err.message;
    if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
      msg = "Camera permission denied. Please allow camera access in browser.";
    } else if (err.name === "NotFoundError" || err.name === "DevicesNotFoundError") {
      msg = "No camera found. Connect a webcam and try again.";
    } else if (err.name === "NotReadableError" || err.name === "TrackStartError") {
      msg = "Camera in use by another app. Close it and try again.";
    }
    showSessionAlert(msg, "danger");
    return;
  }

  // 3. Attach video
  cameraVideo.srcObject = cameraStream;

  // 4. Set state
  sessionActive     = true;
  sessionSubjectId  = parseInt(subjectId, 10);
  sessionDate       = sessionDate_;
  sessionSlot       = sessionSlot_;
  sessionLectureNum = lecNum;
  sessionTopicName  = topicName;
  _noEmbeddingWarnShown = false;

  // 5. Update UI controls
  btnStart.classList.add("d-none");
  btnManual.classList.add("d-none");
  btnFinish.classList.remove("d-none");
  btnStop.classList.remove("d-none");

  badgeLive.style.display = "inline-block";
  badgeSessionStatus.textContent = "Live Camera Active";
  badgeSessionStatus.className = "badge bg-success";
  liveInstructions.textContent = "Continuous face recognition active";

  elSubject.disabled    = true;
  elDate.disabled       = true;
  elSlot.disabled       = true;
  elLectureNum.disabled = true;
  elTopic.disabled      = true;
  elCustomTopic.disabled= true;

  // Ensure eligibleStudents roster is loaded
  if (eligibleStudents.length === 0 && sessionSubjectId) {
    try {
      const res = await fetch(`/api/attendance/eligible-students?subject_id=${sessionSubjectId}`);
      if (res.ok) {
        const json = await res.json();
        eligibleStudents = json.data || [];
        updateCounters(eligibleStudents.length, markedThisSession.size, Math.max(0, eligibleStudents.length - markedThisSession.size));
      }
    } catch (err) {
      console.warn("Could not load eligible students:", err);
    }
  }

  // Load existing records if any
  await loadExistingSessionRecords(sessionSubjectId, sessionDate, sessionSlot);

  // 6. Start continuous detection loop (1.5s interval)
  captureInterval = setInterval(detectAndDraw, 1500);
}

// ── Continuous Detection & Recognition Loop (Step 2, 3, 4) ───────────────
async function detectAndDraw() {
  if (!sessionActive || !cameraVideo.videoWidth) return;

  // 1. Capture current frame to base64 JPEG
  const capCanvas = document.createElement("canvas");
  capCanvas.width  = cameraVideo.videoWidth;
  capCanvas.height = cameraVideo.videoHeight;
  capCanvas.getContext("2d").drawImage(cameraVideo, 0, 0);
  const frameB64 = capCanvas.toDataURL("image/jpeg", 0.75).split(",")[1];

  // 2. Call face recognition & attendance endpoint
  let results = [];
  try {
    const res = await fetch("/api/face/mark-attendance", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        frame:          frameB64,
        subject_id:     sessionSubjectId,
        session_date:   sessionDate,
        session_slot:   sessionSlot,
        lecture_number: sessionLectureNum,
        topic_name:     sessionTopicName,
      }),
    });

    if (res.ok) {
      const json = await res.json();
      results = json.data?.results ?? [];

      if (json.data?.no_embeddings && !_noEmbeddingWarnShown) {
        _noEmbeddingWarnShown = true;
        showSessionAlert(
          'No face embeddings registered yet. Go to <a href="/registration" class="alert-link">Register Student</a> to register embeddings.',
          "warning"
        );
      }
    } else {
      if (res.status === 503) {
        showSessionAlert("Face recognition models loading...", "warning");
      }
      return;
    }
  } catch {
    return; // Skip frame silently on network hiccup
  }

  // 3. Draw bounding boxes on overlay canvas
  const displayW = cameraVideo.clientWidth;
  const displayH = cameraVideo.clientHeight;
  const scaleX   = displayW / (cameraVideo.videoWidth || 1);
  const scaleY   = displayH / (cameraVideo.videoHeight || 1);

  overlayCanvas.width  = displayW;
  overlayCanvas.height = displayH;
  const ctx = overlayCanvas.getContext("2d");
  ctx.clearRect(0, 0, displayW, displayH);

  if (results.length === 0) {
    ctx.font      = "13px Inter, sans-serif";
    ctx.fillStyle = "rgba(255, 255, 255, 0.75)";
    ctx.fillText("Scanning for faces...", 12, 24);
    return;
  }

  results.forEach(r => {
    const bb = r.bounding_box || {};
    const x  = Math.round(bb.x * scaleX);
    const y  = Math.round(bb.y * scaleY);
    const w  = Math.round(bb.w * scaleX);
    const h  = Math.round(bb.h * scaleY);

    const isRecognised = Boolean(r.is_known && r.student_id);
    const color = isRecognised ? "#00e676" : "#ff9100";

    // Box
    ctx.strokeStyle = color;
    ctx.lineWidth   = 2.5;
    ctx.strokeRect(x, y, w, h);

    // Label
    const simPct = r.similarity != null ? (r.similarity * 100).toFixed(0) : "0";
    const label = isRecognised
      ? `${esc(r.student_id)} — ${esc(r.name || '')} (${simPct}%)`
      : "Unrecognised Face";

    ctx.fillStyle = isRecognised ? "rgba(0, 230, 118, 0.85)" : "rgba(255, 145, 0, 0.85)";
    ctx.fillRect(x, y > 22 ? y - 22 : y + h, w, 22);

    ctx.fillStyle = "#000";
    ctx.font      = "bold 12px Inter, sans-serif";
    ctx.fillText(label, x + 4, y > 22 ? y - 6 : y + h + 16);

    // Handle attendance tracking
    if (isRecognised) {
      markedThisSession.add(r.student_id);
      addRecognisedRow({
        record_id:   r.record_id,
        student_id:  r.student_id,
        name:        r.name,
        status:      "present",
        confidence:  r.similarity,
        is_spoofed:  false,
        marked_at:   r.marked_at,
        action:      r.action,
      });
    } else {
      // Unrecognised face counter increment
      cntUnknown.textContent = String(parseInt(cntUnknown.textContent, 10) + 1);
    }
  });

  // Update counters
  const totalInClass = eligibleStudents.length || Math.max(markedThisSession.size, 1);
  const presentCount = markedThisSession.size;
  const remainingCount = Math.max(0, totalInClass - presentCount);
  updateCounters(totalInClass, presentCount, remainingCount);
}

// ── Recognised Students Table Management ──────────────────────────────────
function addRecognisedRow(result) {
  if (!result.student_id || result.student_id === "unknown") return;

  const existingRow = recognisedTbody.querySelector(`tr[data-student-id="${result.student_id}"]`);
  if (existingRow && result.action !== "existing") return;

  const conf = result.confidence != null ? (result.confidence * 100).toFixed(1) + "%" : "—";
  const liveBadge = `<span class="badge bg-secondary">Bypassed</span>`;
  const statusBadge = `<span class="badge bg-success">Present</span>`;

  const placeholder = recognisedTbody.querySelector("tr.placeholder-row");
  if (placeholder) placeholder.remove();

  const actionBtn = result.record_id ? `
    <button type="button" class="btn btn-outline-secondary btn-sm py-0 px-2 btn-toggle-status" data-record-id="${result.record_id}" data-current-status="${result.status || 'present'}" title="Toggle Present / Absent">
      ${result.status === 'absent' ? '<i class="bi bi-check-circle text-success me-1"></i>Present' : '<i class="bi bi-x-circle text-danger me-1"></i>Absent'}
    </button>
  ` : `<span class="text-muted small">—</span>`;

  if (existingRow) {
    existingRow.innerHTML = `
      <td><code>${esc(result.student_id)}</code></td>
      <td>${esc(result.name || "Unknown")}</td>
      <td class="text-muted small">${esc(result.marked_at || "—")}</td>
      <td class="text-muted small">${conf}</td>
      <td>${liveBadge}</td>
      <td>${statusBadge}</td>
      <td>${actionBtn}</td>`;
  } else {
    const tr = document.createElement("tr");
    tr.setAttribute("data-student-id", esc(result.student_id));
    tr.innerHTML = `
      <td><code>${esc(result.student_id)}</code></td>
      <td>${esc(result.name || "Unknown")}</td>
      <td class="text-muted small">${esc(result.marked_at || "—")}</td>
      <td class="text-muted small">${conf}</td>
      <td>${liveBadge}</td>
      <td>${statusBadge}</td>
      <td>${actionBtn}</td>`;
    recognisedTbody.appendChild(tr);
  }
}

// ── Load Existing Records for Slot ─────────────────────────────────────────
async function loadExistingSessionRecords(subjectId, sDate, sSlot) {
  if (!subjectId || !sDate || !sSlot) return;
  try {
    const url = `/api/attendance/records?subject_id=${encodeURIComponent(subjectId)}&session_date=${encodeURIComponent(sDate)}&session_slot=${encodeURIComponent(sSlot)}`;
    const res = await fetch(url);
    if (!res.ok) return;

    const json = await res.json();
    const records = json.data || [];

    markedThisSession.clear();
    recognisedTbody.innerHTML = "";

    if (records.length === 0) {
      showRecognisedTableState(sessionActive ? "Scanning camera for faces..." : "No attendance recorded yet for this session.");
      updateCounters(eligibleStudents.length, 0, eligibleStudents.length);
      return;
    }

    records.forEach(r => {
      if (r.status === "present" || r.status === "late") {
        markedThisSession.add(r.student_id);
      }
      addRecognisedRow({
        record_id:   r.record_id,
        student_id:  r.student_id,
        name:        r.name,
        status:      r.status,
        confidence:  r.confidence,
        is_spoofed:  r.is_spoofed,
        marked_at:   r.marked_at,
        action:      "existing",
      });
    });

    const total = eligibleStudents.length || records.length;
    updateCounters(total, markedThisSession.size, Math.max(0, total - markedThisSession.size));
  } catch (err) {
    console.warn("Could not load existing session records:", err);
  }
}

// ── Finish Attendance Session (Step 5) & Manual Fallback ──────────────────
async function finishAttendanceSession(isManualFallback = false) {
  // If camera is running, stop it cleanly
  if (sessionActive) {
    if (captureInterval !== null) {
      clearInterval(captureInterval);
      captureInterval = null;
    }
    if (cameraStream) {
      cameraStream.getTracks().forEach(t => t.stop());
      cameraStream = null;
    }
    cameraVideo.srcObject = null;
    const ctx = overlayCanvas.getContext("2d");
    ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    badgeLive.style.display = "none";
  }

  // Populate Review Modal details
  const subId     = parseInt(elSubject.value, 10);
  const subObj    = subjectsList.find(s => s.id === subId);
  const dateVal   = elDate.value;
  const slotVal   = elSlot.value.trim();
  const lecVal    = elLectureNum.value || "1";
  const topicVal  = getSelectedTopicName() || "Topic needs to be mapped";

  document.getElementById("rev-subject").textContent  = subObj ? `${subObj.subject_code} — ${subObj.subject_name}` : "Subject #" + subId;
  document.getElementById("rev-datetime").textContent = `${dateVal} (${slotVal})`;
  document.getElementById("rev-lecture").textContent  = lecVal;
  document.getElementById("rev-topic").textContent    = topicVal;

  // Build review roster from eligibleStudents
  // Always refresh latest eligible roster from backend
  if (subId) {
    try {
      const res = await fetch(`/api/attendance/eligible-students?subject_id=${subId}`);
      if (res.ok) {
        const json = await res.json();
        eligibleStudents = json.data || [];
      }
    } catch (err) {
      console.warn("Could not load eligible students in finishAttendanceSession:", err);
    }
  }

  reviewRosterState = eligibleStudents.map(student => {
    const isDetected = markedThisSession.has(student.student_id);
    return {
      student_id:    student.id,
      usn:           student.student_id,
      name:          student.name,
      status:        isDetected ? "present" : "absent",
      is_detected:   isDetected,
      confidence:    isDetected ? 0.95 : null,
    };
  });

  // Append any recognised student from markedThisSession who wasn't in eligibleStudents
  const coveredUsns = new Set(reviewRosterState.map(item => item.usn));
  markedThisSession.forEach(usn => {
    if (!coveredUsns.has(usn)) {
      const row = recognisedTbody ? recognisedTbody.querySelector(`tr[data-student-id="${usn}"]`) : null;
      const name = row ? (row.children[1]?.textContent || usn) : usn;
      reviewRosterState.push({
        student_id: null,
        usn:        usn,
        name:       name,
        status:     "present",
        is_detected: true,
        confidence: 0.95,
      });
    }
  });

  renderReviewRoster();

  // Open modal
  const modalEl = document.getElementById("modal-review-attendance");
  if (window.bootstrap && bootstrap.Modal) {
    reviewModalInstance = bootstrap.Modal.getOrCreateInstance(modalEl);
    reviewModalInstance.show();
  }
}

// ── Render Review Roster Table in Modal ────────────────────────────────────
function renderReviewRoster() {
  const tbody = document.getElementById("review-roster-body");
  if (!tbody) return;

  tbody.innerHTML = "";

  let presentCount = 0;
  let absentCount  = 0;

  reviewRosterState.forEach((item, index) => {
    if (item.status === "present") presentCount++;
    else absentCount++;

    const tr = document.createElement("tr");

    const faceBadge = item.is_detected
      ? `<span class="badge bg-success"><i class="bi bi-camera-fill me-1"></i>Recognised</span>`
      : `<span class="badge bg-secondary"><i class="bi bi-eye-slash me-1"></i>Not Detected</span>`;

    const statusBadge = item.status === "present"
      ? `<span class="badge bg-success px-2 py-1">Present</span>`
      : `<span class="badge bg-danger px-2 py-1">Absent</span>`;

    const toggleBtn = item.status === "present"
      ? `<button type="button" class="btn btn-sm btn-outline-danger" onclick="toggleStudentReviewStatus(${index})"><i class="bi bi-x-circle me-1"></i>Mark Absent</button>`
      : `<button type="button" class="btn btn-sm btn-outline-success" onclick="toggleStudentReviewStatus(${index})"><i class="bi bi-check-circle me-1"></i>Mark Present</button>`;

    tr.innerHTML = `
      <td><code>${esc(item.usn)}</code></td>
      <td class="fw-medium">${esc(item.name)}</td>
      <td>${faceBadge}</td>
      <td>${statusBadge}</td>
      <td class="text-end">${toggleBtn}</td>
    `;
    tbody.appendChild(tr);
  });

  document.getElementById("rev-cnt-total").textContent   = String(reviewRosterState.length);
  document.getElementById("rev-cnt-present").textContent = String(presentCount);
  document.getElementById("rev-cnt-absent").textContent  = String(absentCount);
}

// Global hook for manual status toggle inside modal
window.toggleStudentReviewStatus = function(index) {
  if (reviewRosterState[index]) {
    reviewRosterState[index].status = reviewRosterState[index].status === "present" ? "absent" : "present";
    renderReviewRoster();
  }
};

// ── Confirm & Save Final Attendance Session ───────────────────────────────
async function saveFinalAttendance() {
  const btn = document.getElementById("btn-confirm-save-attendance");
  btn.disabled = true;
  btn.innerHTML = `<span class="spinner-border spinner-border-sm me-1"></span>Saving & Syncing...`;

  const subId    = parseInt(elSubject.value, 10);
  const dateVal  = elDate.value;
  const slotVal  = elSlot.value.trim();
  const lecVal   = parseInt(elLectureNum.value, 10) || null;
  const topicVal = getSelectedTopicName() || null;

  const recordsPayload = reviewRosterState.map(item => ({
    student_id: item.student_id,
    usn:        item.usn,
    status:     item.status,
    confidence: item.confidence,
  }));

  try {
    const res = await fetch("/api/attendance/session/finalize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        subject_id:     subId,
        session_date:   dateVal,
        session_slot:   slotVal,
        lecture_number: lecVal,
        topic_name:     topicVal,
        records:        recordsPayload,
      }),
    });

    const json = await res.json();
    if (res.ok) {
      if (reviewModalInstance) {
        reviewModalInstance.hide();
      }

      showSessionAlert(
        `<strong>Success!</strong> Attendance saved for ${json.data?.total_records || recordsPayload.length} students ` +
        `(${json.data?.present_count || 0} Present, ${json.data?.absent_count || 0} Absent). ` +
        `AI Study Planner was automatically updated with makeup tasks for absent students.`,
        "success"
      );

      // Clean up session state
      cancelSession();

      // Reload records for this session slot to display in the table
      await loadExistingSessionRecords(subId, dateVal, slotVal);
    } else {
      alert("Error saving attendance: " + (json.message || "Unknown error"));
    }
  } catch (err) {
    alert("Network error saving attendance: " + err.message);
  } finally {
    btn.disabled = false;
    btn.innerHTML = `<i class="bi bi-check2-circle me-1"></i>Confirm & Save Attendance`;
  }
}

// ── Cancel / Reset Session ────────────────────────────────────────────────
function cancelSession() {
  sessionActive = false;

  if (captureInterval !== null) {
    clearInterval(captureInterval);
    captureInterval = null;
  }

  if (cameraStream) {
    cameraStream.getTracks().forEach(t => t.stop());
    cameraStream = null;
  }
  cameraVideo.srcObject = null;

  const ctx = overlayCanvas.getContext("2d");
  ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);

  btnStart.classList.remove("d-none");
  btnManual.classList.remove("d-none");
  btnFinish.classList.add("d-none");
  btnStop.classList.add("d-none");

  badgeLive.style.display = "none";
  badgeSessionStatus.textContent = "Idle";
  badgeSessionStatus.className = "badge bg-light text-muted border";

  elSubject.disabled    = false;
  elDate.disabled       = false;
  elSlot.disabled       = false;
  elLectureNum.disabled = false;
  elTopic.disabled      = false;
  elCustomTopic.disabled= false;

  checkReady();
}

// ── UI Helpers ────────────────────────────────────────────────────────────
function showRecognisedTableState(msg) {
  recognisedTbody.innerHTML =
    `<tr class="placeholder-row">
       <td colspan="7" class="text-center text-muted py-3">${esc(msg)}</td>
     </tr>`;
}

function showSessionAlert(html, type = "info") {
  sessionAlert.className = `alert alert-${type} py-2 small`;
  sessionAlert.innerHTML = html;
  sessionAlert.classList.remove("d-none");
}

function clearSessionAlert() {
  sessionAlert.classList.add("d-none");
  sessionAlert.innerHTML = "";
}

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}
