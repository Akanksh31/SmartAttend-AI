"use strict";

/**
 * students.js
 * Loads the student list from the registration API and renders it.
 * Supports client-side search and department/semester filtering.
 */

let allStudents = [];

document.addEventListener("DOMContentLoaded", () => {
  document.getElementById("student-search").addEventListener("input", applyFilters);
  document.getElementById("student-filter-dept").addEventListener("change", applyFilters);
  document.getElementById("student-filter-sem").addEventListener("change", applyFilters);

  loadStudents();
});

// ── Data loading ──────────────────────────────────────────────────────────

async function loadStudents() {
  showLoading();
  try {
    const res  = await fetch("/api/registration/students");
    const json = await res.json();
    if (res.ok) {
      allStudents = json.data || [];
      populateDeptFilter(allStudents);
      renderTable(allStudents);
    } else {
      showError(json.message || "Failed to load students.");
    }
  } catch {
    showError("Network error — is the server running?");
  }
}

// ── Rendering ─────────────────────────────────────────────────────────────

function renderTable(students) {
  const tbody = document.querySelector("#table-students tbody");

  if (!students.length) {
    tbody.innerHTML = `
      <tr>
        <td colspan="7" class="text-center text-muted py-4">
          <i class="bi bi-people fs-2 d-block mb-2"></i>
          No students found.
        </td>
      </tr>`;
    return;
  }

  tbody.innerHTML = students.map((s) => {
    // Build avatar — fall back to an icon if no photo or photo fails to load
    const photoSrc  = s.photo_path
      ? "/" + s.photo_path.replace(/\\/g, "/")
      : null;
    const avatarHtml = photoSrc
      ? `<img src="${photoSrc}"
              class="rounded-circle" width="36" height="36"
              style="object-fit:cover;" alt="${esc(s.name)}"
              onerror="this.replaceWith(iconAvatar())">`
      : iconAvatarHtml();

    const dateStr = s.created_at
      ? new Date(s.created_at).toLocaleDateString("en-IN", {
          day: "2-digit", month: "short", year: "numeric"
        })
      : "—";

    return `
      <tr>
        <td>${avatarHtml}</td>
        <td><code>${esc(s.student_id)}</code></td>
        <td>${esc(s.name)}</td>
        <td class="text-muted small">${esc(s.department || "—")}</td>
        <td class="text-muted small text-center">${s.semester ?? "—"}</td>
        <td class="text-muted small">${esc(s.email || "—")}</td>
        <td>
          <a href="/registration" class="btn btn-sm btn-outline-secondary border-0"
             title="Go to registration page">
            <i class="bi bi-pencil"></i>
          </a>
        </td>
      </tr>`;
  }).join("");
}

function iconAvatarHtml() {
  return `<span class="d-inline-flex align-items-center justify-content-center
                        rounded-circle bg-secondary-subtle text-secondary"
               style="width:36px;height:36px;">
            <i class="bi bi-person-fill"></i>
          </span>`;
}

// Called by onerror on broken image tags
function iconAvatar() {
  const el = document.createElement("span");
  el.className = "d-inline-flex align-items-center justify-content-center " +
                 "rounded-circle bg-secondary-subtle text-secondary";
  el.style.cssText = "width:36px;height:36px;";
  el.innerHTML = '<i class="bi bi-person-fill"></i>';
  return el;
}

// ── Filters ───────────────────────────────────────────────────────────────

function populateDeptFilter(students) {
  const select = document.getElementById("student-filter-dept");
  const depts  = [...new Set(students.map(s => s.department).filter(Boolean))].sort();
  // Keep the "All Departments" option, add the rest
  select.innerHTML = `<option value="">All Departments</option>` +
    depts.map(d => `<option value="${esc(d)}">${esc(d)}</option>`).join("");
}

function applyFilters() {
  const query = document.getElementById("student-search").value.trim().toLowerCase();
  const dept  = document.getElementById("student-filter-dept").value;
  const sem   = document.getElementById("student-filter-sem").value;

  const filtered = allStudents.filter(s => {
    const matchesSearch = !query ||
      s.student_id.toLowerCase().includes(query) ||
      s.name.toLowerCase().includes(query) ||
      (s.email || "").toLowerCase().includes(query);
    const matchesDept = !dept || s.department === dept;
    const matchesSem  = !sem  || String(s.semester) === sem;
    return matchesSearch && matchesDept && matchesSem;
  });

  renderTable(filtered);
}

// ── State helpers ─────────────────────────────────────────────────────────

function showLoading() {
  document.querySelector("#table-students tbody").innerHTML = `
    <tr>
      <td colspan="7" class="text-center text-muted py-4">
        <span class="spinner-border spinner-border-sm me-2"></span>Loading…
      </td>
    </tr>`;
}

function showError(msg) {
  document.querySelector("#table-students tbody").innerHTML = `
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
