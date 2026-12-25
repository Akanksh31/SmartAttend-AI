"use strict";

/**
 * registration.js  —  Module 1
 * ==============================
 * Handles:
 *   - Photo file selection + live preview
 *   - Registration form submission (multipart/form-data → POST /api/registration/register)
 *   - Loading + rendering the students table (GET /api/registration/students)
 *   - Search / filter on the table
 *   - Soft-delete with confirmation modal (DELETE /api/registration/students/<id>)
 */

// ── DOM refs ──────────────────────────────────────────────────────────────
const form           = document.getElementById("registration-form");
const formAlert      = document.getElementById("form-alert");
const photoUpload    = document.getElementById("photo-upload");
const previewBox     = document.getElementById("photo-preview-box");
const previewImg     = document.getElementById("photo-preview-img");
const photoPlaceholder = document.getElementById("photo-placeholder");
const btnChoosePhoto = document.getElementById("btn-choose-photo");
const btnClearPhoto  = document.getElementById("btn-clear-photo");
const btnRegister    = document.getElementById("btn-register");
const btnRegisterTxt = document.getElementById("btn-register-text");
const btnRegisterSpinner = document.getElementById("btn-register-spinner");
const searchInput    = document.getElementById("student-search");
const tbody          = document.getElementById("students-tbody");
const countLabel     = document.getElementById("student-count-label");
const btnRefresh     = document.getElementById("btn-refresh");
const modalDeleteEl  = document.getElementById("modal-delete");
const modalDeleteId  = document.getElementById("modal-delete-id");
const btnConfirmDel  = document.getElementById("btn-confirm-delete");

let allStudents    = [];          // cached list from server
let pendingDeleteId = null;       // student_id queued for deletion
let deleteModal    = null;        // Bootstrap modal instance

// ── Init ──────────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  deleteModal = new bootstrap.Modal(modalDeleteEl);

  // Photo controls
  btnChoosePhoto.addEventListener("click",  () => photoUpload.click());
  previewBox.addEventListener("click",      () => photoUpload.click());
  photoUpload.addEventListener("change",    handlePhotoChange);
  btnClearPhoto.addEventListener("click",   clearPhoto);

  // Form
  form.addEventListener("submit", handleSubmit);

  // Table
  btnRefresh.addEventListener("click", loadStudents);
  searchInput.addEventListener("input", filterTable);

  // Delete confirmation
  btnConfirmDel.addEventListener("click", confirmDelete);

  // Load the table immediately
  loadStudents();
});

// ── Photo preview ─────────────────────────────────────────────────────────
function handlePhotoChange() {
  const file = photoUpload.files[0];
  if (!file) return;

  const allowedTypes = ["image/jpeg", "image/png", "image/webp"];
  if (!allowedTypes.includes(file.type)) {
    showFormAlert("Only JPG, PNG, or WebP images are allowed.", "danger");
    clearPhoto();
    return;
  }
  if (file.size > 16 * 1024 * 1024) {
    showFormAlert("Photo must be smaller than 16 MB.", "danger");
    clearPhoto();
    return;
  }

  const reader = new FileReader();
  reader.onload = (e) => {
    previewImg.src = e.target.result;
    previewImg.classList.remove("d-none");
    photoPlaceholder.classList.add("d-none");
    btnClearPhoto.classList.remove("d-none");
  };
  reader.readAsDataURL(file);
}

function clearPhoto() {
  photoUpload.value = "";
  previewImg.src = "";
  previewImg.classList.add("d-none");
  photoPlaceholder.classList.remove("d-none");
  btnClearPhoto.classList.add("d-none");
}

// ── Form submission ───────────────────────────────────────────────────────
async function handleSubmit(e) {
  e.preventDefault();
  clearFormAlert();

  // Browser-level validation
  if (!form.checkValidity()) {
    form.classList.add("was-validated");
    return;
  }
  form.classList.remove("was-validated");

  // Build FormData (handles both text fields and file)
  const fd = new FormData(form);

  setSubmitting(true);
  try {
    const res  = await fetch("/api/registration/register", {
      method: "POST",
      body: fd,
      // Do NOT set Content-Type — browser sets it with boundary for multipart
    });
    const json = await res.json();

    if (res.ok) {
      showFormAlert(json.message, "success");

      // ── Auto-generate embedding if a photo was uploaded ──────────────
      const newStudentId = json.data?.student_id;
      const hasPhoto     = !!json.data?.photo_path;
      if (newStudentId && hasPhoto) {
        showFormAlert(
          json.message + " Generating face embedding…", "success"
        );
        await generateEmbedding(newStudentId, /* showAlert= */false);
      }

      form.reset();
      form.classList.remove("was-validated");
      clearPhoto();
      // Collapse optional fields back
      const collapseEl = document.getElementById("optional-fields");
      if (collapseEl.classList.contains("show")) {
        bootstrap.Collapse.getInstance(collapseEl)?.hide();
      }
      await loadStudents();
    } else {
      showFormAlert(json.message || "Registration failed.", "danger");
    }
  } catch (err) {
    showFormAlert("Network error — is the server running?", "danger");
  } finally {
    setSubmitting(false);
  }
}

function setSubmitting(active) {
  btnRegister.disabled = active;
  btnRegisterTxt.classList.toggle("d-none", active);
  btnRegisterSpinner.classList.toggle("d-none", !active);
}

// ── Form alert ────────────────────────────────────────────────────────────
function showFormAlert(msg, type = "success") {
  formAlert.className = `alert alert-${type} py-2 small`;
  formAlert.textContent = msg;
  formAlert.classList.remove("d-none");
}

function clearFormAlert() {
  formAlert.classList.add("d-none");
  formAlert.textContent = "";
}

// ── Load students ─────────────────────────────────────────────────────────
async function loadStudents() {
  showTableLoading();
  try {
    const res  = await fetch("/api/registration/students");
    const json = await res.json();
    if (res.ok) {
      allStudents = json.data || [];
      renderTable(allStudents);
    } else {
      showTableError(json.message || "Failed to load students.");
    }
  } catch {
    showTableError("Network error — could not load students.");
  }
}

// ── Render table ──────────────────────────────────────────────────────────
function renderTable(students) {
  if (!students.length) {
    tbody.innerHTML = `
      <tr>
        <td colspan="6" class="text-center text-muted py-5">
          <i class="bi bi-people fs-2 d-block mb-2"></i>
          No students registered yet.
        </td>
      </tr>`;
    countLabel.textContent = "";
    return;
  }

  tbody.innerHTML = students.map(s => {
    const photoSrc = s.photo_path
      ? `/${s.photo_path.replace(/\\/g, "/")}`
      : null;
    const avatarHtml = photoSrc
      ? `<img src="${photoSrc}" alt="${escHtml(s.name)}"
              class="student-avatar"
              onerror="this.src='';this.outerHTML=defaultAvatar()">`
      : `<span class="student-avatar d-inline-flex align-items-center
                     justify-content-center bg-secondary-subtle text-secondary">
           <i class="bi bi-person-fill"></i>
         </span>`;

    const dateStr  = s.created_at
      ? new Date(s.created_at).toLocaleDateString("en-IN", {
          day: "2-digit", month: "short", year: "numeric"
        })
      : "—";

    return `
      <tr data-id="${escHtml(s.student_id)}">
        <td>${avatarHtml}</td>
        <td><code>${escHtml(s.student_id)}</code></td>
        <td>${escHtml(s.name)}</td>
        <td class="text-muted small">${escHtml(s.department || "—")}</td>
        <td class="text-muted small">${dateStr}</td>
        <td>
          <button class="btn btn-sm btn-outline-primary border-0 btn-embed me-1"
                  data-id="${escHtml(s.student_id)}"
                  title="Generate face embedding"
                  ${!s.photo_path ? "disabled" : ""}>
            <i class="bi bi-cpu"></i>
          </button>
          <button class="btn btn-sm btn-outline-danger border-0 btn-delete"
                  data-id="${escHtml(s.student_id)}"
                  title="Remove student">
            <i class="bi bi-trash3"></i>
          </button>
        </td>
      </tr>`;
  }).join("");

  // Attach delete handlers
  tbody.querySelectorAll(".btn-delete").forEach(btn => {
    btn.addEventListener("click", () => openDeleteModal(btn.dataset.id));
  });

  // Attach embed handlers
  tbody.querySelectorAll(".btn-embed").forEach(btn => {
    btn.addEventListener("click", () => generateEmbedding(btn.dataset.id));
  });

  countLabel.textContent =
    `${students.length} student${students.length !== 1 ? "s" : ""} registered`;
}

// ── Search / filter ───────────────────────────────────────────────────────
function filterTable() {
  const q = searchInput.value.trim().toLowerCase();
  if (!q) { renderTable(allStudents); return; }
  const filtered = allStudents.filter(s =>
    s.student_id.toLowerCase().includes(q) ||
    s.name.toLowerCase().includes(q) ||
    (s.department || "").toLowerCase().includes(q)
  );
  renderTable(filtered);
}

// ── Delete flow ───────────────────────────────────────────────────────────
function openDeleteModal(student_id) {
  pendingDeleteId = student_id;
  modalDeleteId.textContent = student_id;
  deleteModal.show();
}

async function confirmDelete() {
  if (!pendingDeleteId) return;
  deleteModal.hide();

  try {
    const res  = await fetch(
      `/api/registration/students/${encodeURIComponent(pendingDeleteId)}`,
      { method: "DELETE" }
    );
    const json = await res.json();
    if (res.ok) {
      showFormAlert(json.message, "success");
      await loadStudents();
    } else {
      showFormAlert(json.message || "Delete failed.", "danger");
    }
  } catch {
    showFormAlert("Network error during delete.", "danger");
  } finally {
    pendingDeleteId = null;
  }
}

// ── Table state helpers ───────────────────────────────────────────────────
function showTableLoading() {
  tbody.innerHTML = `
    <tr id="row-loading">
      <td colspan="6" class="text-center text-muted py-4">
        <span class="spinner-border spinner-border-sm me-2"></span>Loading…
      </td>
    </tr>`;
}

function showTableError(msg) {
  tbody.innerHTML = `
    <tr>
      <td colspan="6" class="text-center text-danger py-4">
        <i class="bi bi-exclamation-circle me-2"></i>${escHtml(msg)}
      </td>
    </tr>`;
}

// ── Utility ───────────────────────────────────────────────────────────────
function escHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// ── Face embedding generation ──────────────────────────────────────────────
/**
 * Call POST /api/face/register-embedding for a student.
 * showAlert = true when called manually (shows result in form alert).
 * showAlert = false when called automatically after registration.
 */
async function generateEmbedding(student_id, showAlert = true) {
  try {
    const res  = await fetch("/api/face/register-embedding", {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({ student_id }),
    });
    const json = await res.json();
    if (res.ok) {
      if (showAlert) {
        showFormAlert(
          `Face embedding saved for ${escHtml(student_id)}. ` +
          "This student will now be recognised during attendance.",
          "success"
        );
      }
    } else {
      if (showAlert) {
        showFormAlert(
          `Embedding failed for ${escHtml(student_id)}: ` +
          (json.message || "Unknown error"),
          "warning"
        );
      }
    }
  } catch {
    if (showAlert) {
      showFormAlert("Network error generating face embedding.", "danger");
    }
  }
}
