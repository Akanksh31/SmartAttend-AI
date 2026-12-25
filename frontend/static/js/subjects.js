"use strict";

/**
 * subjects.js  —  Subject Management
 * ====================================
 * Handles:
 *   - Loading subjects table on page open  (GET /api/subjects/)
 *   - Save Subject form submission          (POST /api/subjects/)
 *   - Client-side search filter
 *   - Soft-delete with confirmation         (DELETE /api/subjects/<code>)
 */

// ── DOM refs ──────────────────────────────────────────────────────────────
const form          = document.getElementById("form-add-subject");
const btnSave       = document.getElementById("btn-save-subject");
const tbody         = document.querySelector("#table-subjects tbody");
const modalEl       = document.getElementById("modal-add-subject");

// We create the delete-confirm modal lazily (not in the original HTML)
let addModal        = null;
let deleteModal     = null;
let pendingDeleteCode = null;

// ── Init ──────────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  addModal = bootstrap.Modal.getOrCreateInstance(modalEl);

  // Inject the delete-confirmation modal into the DOM once
  injectDeleteModal();
  deleteModal = new bootstrap.Modal(document.getElementById("modal-delete-subject"));

  btnSave.addEventListener("click", handleSave);
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    handleSave();
  });
  document.getElementById("btn-confirm-delete-subject")
          .addEventListener("click", confirmDelete);

  // Reset form validation state when the add modal is closed
  modalEl.addEventListener("hidden.bs.modal", () => {
    form.reset();
    form.classList.remove("was-validated");
    clearModalAlert();
  });

  loadSubjects();
});

// ── Load table ────────────────────────────────────────────────────────────
async function loadSubjects() {
  showTableLoading();
  try {
    const res  = await fetch("/api/subjects/");
    const json = await res.json();
    if (res.ok) {
      renderTable(json.data || []);
    } else {
      showTableError(json.message || "Failed to load subjects.");
    }
  } catch {
    showTableError("Network error — is the server running?");
  }
}

// ── Save subject ──────────────────────────────────────────────────────────
async function handleSave() {
  clearModalAlert();

  // Browser-level required-field check
  if (!form.checkValidity()) {
    form.classList.add("was-validated");
    return;
  }
  form.classList.remove("was-validated");

  // Build JSON payload from named form fields
  const payload = {
    subject_code: form.querySelector("[name=subject_code]").value.trim(),
    subject_name: form.querySelector("[name=subject_name]").value.trim(),
    department:   form.querySelector("[name=department]").value,
    semester:     form.querySelector("[name=semester]").value,
    faculty_name: form.querySelector("[name=faculty_name]").value.trim(),
  };

  setSaving(true);
  try {
    const res  = await fetch("/api/subjects/", {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify(payload),
    });
    const json = await res.json();

    if (res.ok) {
      addModal.hide();               // closes & resets via hidden.bs.modal
      await loadSubjects();          // refresh the table
      showPageToast(json.message, "success");
    } else {
      showModalAlert(json.message || "Could not save subject.", "danger");
    }
  } catch {
    showModalAlert("Network error — could not reach the server.", "danger");
  } finally {
    setSaving(false);
  }
}

function setSaving(active) {
  btnSave.disabled = active;
  btnSave.innerHTML = active
    ? `<span class="spinner-border spinner-border-sm me-1"></span>Saving…`
    : "Save Subject";
}

// ── Render table ──────────────────────────────────────────────────────────
function renderTable(subjects) {
  if (!subjects.length) {
    tbody.innerHTML = `
      <tr>
        <td colspan="7" class="text-center text-muted py-5">
          <i class="bi bi-journal-bookmark fs-2 d-block mb-2"></i>
          No subjects yet. Click <strong>Add Subject</strong> to create one.
        </td>
      </tr>`;
    return;
  }

  tbody.innerHTML = subjects.map(s => `
    <tr data-code="${esc(s.subject_code)}">
      <td><code>${esc(s.subject_code)}</code></td>
      <td>${esc(s.subject_name)}</td>
      <td class="text-muted small">${esc(s.department)}</td>
      <td class="text-center">${s.semester}</td>
      <td class="text-center">${s.total_classes ?? 0}</td>
      <td class="text-muted small">${esc(s.faculty_name || "—")}</td>
      <td>
        <button class="btn btn-sm btn-outline-danger border-0 btn-delete-subject"
                data-code="${esc(s.subject_code)}"
                title="Remove subject">
          <i class="bi bi-trash3"></i>
        </button>
      </td>
    </tr>`).join("");

  // Attach delete handlers after rendering
  tbody.querySelectorAll(".btn-delete-subject").forEach(btn => {
    btn.addEventListener("click", () => openDeleteModal(btn.dataset.code));
  });
}

// ── Delete flow ───────────────────────────────────────────────────────────
function openDeleteModal(code) {
  pendingDeleteCode = code;
  document.getElementById("modal-delete-subject-code").textContent = code;
  deleteModal.show();
}

async function confirmDelete() {
  if (!pendingDeleteCode) return;
  deleteModal.hide();

  try {
    const res  = await fetch(
      `/api/subjects/${encodeURIComponent(pendingDeleteCode)}`,
      { method: "DELETE" }
    );
    const json = await res.json();
    if (res.ok) {
      await loadSubjects();
      showPageToast(json.message, "success");
    } else {
      showPageToast(json.message || "Delete failed.", "danger");
    }
  } catch {
    showPageToast("Network error during delete.", "danger");
  } finally {
    pendingDeleteCode = null;
  }
}

// ── Inject delete-confirm modal (not in original HTML) ────────────────────
function injectDeleteModal() {
  document.body.insertAdjacentHTML("beforeend", `
    <div class="modal fade" id="modal-delete-subject" tabindex="-1">
      <div class="modal-dialog modal-sm">
        <div class="modal-content border-0 shadow">
          <div class="modal-header border-0 pb-0">
            <h6 class="modal-title fw-semibold text-danger">
              <i class="bi bi-trash3 me-2"></i>Remove Subject?
            </h6>
            <button type="button" class="btn-close" data-bs-dismiss="modal"></button>
          </div>
          <div class="modal-body pt-2 small">
            Subject <strong id="modal-delete-subject-code"></strong>
            will be marked inactive.
          </div>
          <div class="modal-footer border-0 pt-0 gap-2">
            <button class="btn btn-sm btn-secondary"
                    data-bs-dismiss="modal">Cancel</button>
            <button class="btn btn-sm btn-danger"
                    id="btn-confirm-delete-subject">Remove</button>
          </div>
        </div>
      </div>
    </div>`);
}

// ── Modal alert (shown inside the Add Subject modal) ──────────────────────
function showModalAlert(msg, type = "danger") {
  let el = document.getElementById("modal-subject-alert");
  if (!el) {
    el = document.createElement("div");
    el.id = "modal-subject-alert";
    form.insertAdjacentElement("beforebegin", el);
  }
  el.className = `alert alert-${type} py-2 small mb-3`;
  el.textContent = msg;
}

function clearModalAlert() {
  const el = document.getElementById("modal-subject-alert");
  if (el) el.remove();
}

// ── Page-level toast (reuses main.js showToast if available) ──────────────
function showPageToast(message, type = "success") {
  if (typeof showToast === "function") {
    showToast(message, type);
    return;
  }
  // Minimal fallback if main.js is not loaded
  const container = document.getElementById("toast-container") || (() => {
    const el = document.createElement("div");
    el.id = "toast-container";
    el.className = "position-fixed bottom-0 end-0 p-3";
    el.style.zIndex = 11000;
    document.body.appendChild(el);
    return el;
  })();
  const id = `toast-${Date.now()}`;
  container.insertAdjacentHTML("beforeend", `
    <div id="${id}" class="toast align-items-center text-bg-${type} border-0" role="alert">
      <div class="d-flex">
        <div class="toast-body">${esc(message)}</div>
        <button type="button" class="btn-close btn-close-white me-2 m-auto"
                data-bs-dismiss="toast"></button>
      </div>
    </div>`);
  const toastEl = document.getElementById(id);
  new bootstrap.Toast(toastEl, { delay: 4000 }).show();
  toastEl.addEventListener("hidden.bs.toast", () => toastEl.remove());
}

// ── Table state helpers ───────────────────────────────────────────────────
function showTableLoading() {
  tbody.innerHTML = `
    <tr>
      <td colspan="7" class="text-center text-muted py-4">
        <span class="spinner-border spinner-border-sm me-2"></span>Loading…
      </td>
    </tr>`;
}

function showTableError(msg) {
  tbody.innerHTML = `
    <tr>
      <td colspan="7" class="text-center text-danger py-4">
        <i class="bi bi-exclamation-circle me-2"></i>${esc(msg)}
      </td>
    </tr>`;
}

// ── Utility ───────────────────────────────────────────────────────────────
function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}
