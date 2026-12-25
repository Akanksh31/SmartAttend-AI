/**
 * main.js — Global utilities shared across all pages
 */

"use strict";

/* ── Sidebar toggle ───────────────────────────────────────────────── */
document.addEventListener("DOMContentLoaded", () => {
  const toggleBtn = document.getElementById("sidebar-toggle");
  if (toggleBtn) {
    toggleBtn.addEventListener("click", () => {
      document.body.classList.toggle("sidebar-collapsed");
    });
  }

  // Live clock in top navbar
  const clockEl = document.getElementById("current-datetime");
  if (clockEl) {
    const updateClock = () => {
      clockEl.textContent = new Date().toLocaleString("en-IN", {
        weekday: "short", year: "numeric", month: "short",
        day: "numeric", hour: "2-digit", minute: "2-digit",
      });
    };
    updateClock();
    setInterval(updateClock, 60_000);
  }
});

/* ── API helper ───────────────────────────────────────────────────── */
const API = {
  /**
   * Generic fetch wrapper.
   * @param {string} url
   * @param {object} options  – standard fetch options
   * @returns {Promise<object>}  parsed JSON body
   */
  async request(url, options = {}) {
    const defaults = {
      headers: { "Content-Type": "application/json" },
    };
    const res = await fetch(url, { ...defaults, ...options });
    const json = await res.json();
    if (!res.ok) throw new Error(json.message || "Request failed");
    return json;
  },

  get: (url) => API.request(url, { method: "GET" }),

  post: (url, body) =>
    API.request(url, { method: "POST", body: JSON.stringify(body) }),

  postForm: (url, formData) =>
    fetch(url, { method: "POST", body: formData }).then((r) => r.json()),
};

/* ── Toast helper ─────────────────────────────────────────────────── */
function showToast(message, type = "success") {
  // Dynamically create a Bootstrap toast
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
        <div class="toast-body">${message}</div>
        <button type="button" class="btn-close btn-close-white me-2 m-auto"
                data-bs-dismiss="toast"></button>
      </div>
    </div>
  `);
  const toastEl = document.getElementById(id);
  new bootstrap.Toast(toastEl, { delay: 4000 }).show();
  toastEl.addEventListener("hidden.bs.toast", () => toastEl.remove());
}

/* ── Loading overlay helpers ──────────────────────────────────────── */
function showLoading() {
  document.getElementById("loading-overlay")?.classList.remove("d-none");
}
function hideLoading() {
  document.getElementById("loading-overlay")?.classList.add("d-none");
}
