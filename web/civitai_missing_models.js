import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const EXTENSION_NAME = "CivitAI.MissingModels";
const API_BASE = "/civitai-downloader";

function loadStylesheet() {
  if (document.getElementById("cmm-styles")) return;
  const link = document.createElement("link");
  link.id = "cmm-styles";
  link.rel = "stylesheet";
  link.type = "text/css";
  link.href = new URL("./civitai_missing_models.css", import.meta.url).href;
  document.head.appendChild(link);
}

function formatBytes(bytes) {
  if (!bytes || bytes <= 0) return "Unknown size";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let idx = 0;
  let val = bytes;
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx++;
  }
  return `${val.toFixed(idx >= 2 ? 2 : 0)} ${units[idx]}`;
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function extractDroppedFiles(dataTransfer) {
  if (!dataTransfer) return [];
  const files = [];
  if (dataTransfer.items && dataTransfer.items.length) {
    for (const item of Array.from(dataTransfer.items)) {
      if (item.kind === "file") {
        const f = item.getAsFile();
        if (f) files.push(f);
      }
    }
  }
  if (!files.length && dataTransfer.files && dataTransfer.files.length) {
    files.push(...Array.from(dataTransfer.files));
  }
  return files;
}

class CivitAIMissingModelsUI {
  constructor() {
    this.status = {
      aria2: { available: false },
      config: { domains: ["https://civitai.com", "https://civitai.red"], search_source: "both" },
      upload_folders: ["loras", "checkpoints", "vae", "controlnet", "diffusion_models", "text_encoders", "upscale_models", "embeddings"],
    };
    this.missing = [];
    this.totalReferenced = 0;
    this.searchResults = new Map(); // modelId -> { loading, candidates, selectedIdx, customQuery, error }
    this.jobsByModelKey = new Map(); // `${folder}::${filename.toLowerCase()}` -> job
    this.jobsById = new Map(); // job_id -> job
    this.uploads = new Map(); // localId -> upload progress state
    this.uploadQueue = []; // queued upload items
    this.uploadWorkerRunning = false;
    this.manualJobIds = new Set(); // job_ids started from the Download URL drawer
    this._onEscKey = null;
    this.settingsOpen = false;
    this.uploadOpen = false;
    this.urlOpen = false;
    this.urlInput = "";
    this.urlFolder = "checkpoints";
    this.urlSubfolder = "";
    this.urlFilenameOverride = "";
    this.urlLoading = false;
    this.urlError = "";
    this.urlCandidates = [];
    this.urlSelectedIdx = 0;
    this.uploadFolder = "loras";
    this.uploadSubfolder = "";
    this.uploadOverwrite = false;
    this.keyTestMessage = "";
    this.keyTestValid = null;
    this.hfTestMessage = "";
    this.hfTestValid = null;
    this.modalOverlay = null;
    this.toolbarBtn = null;
    this.toastEl = null;
  }

  getSearchSource() {
    return this.status?.config?.search_source || "both";
  }

  async init() {
    loadStylesheet();
    await this.fetchStatus();
    await this.fetchDownloads();
    this.registerSidebarTab();
    this.injectToolbarButton();
    this.bindProgressEvents();
    this.hookWorkflowLoad();
    console.log("[CivitAI Missing Models] Extension initialized.");
  }

  registerSidebarTab() {
    if (!app.extensionManager || typeof app.extensionManager.registerSidebarTab !== "function") {
      return;
    }
    try {
      app.extensionManager.registerSidebarTab({
        id: "civitai-missing-models",
        icon: "pi pi-download",
        title: "Missing Models",
        tooltip: "CivitAI Missing Models Downloader (aria2)",
        type: "custom",
        render: (el) => {
          this.sidebarEl = el;
          this.renderSidebarContent();
        },
      });
    } catch (err) {
      console.warn("[CivitAI Missing Models] Failed to register sidebar tab:", err);
    }
  }

  renderSidebarContent() {
    if (!this.sidebarEl) return;
    const aria2 = this.status?.aria2 || {};
    const cfg = this.status?.config || {};
    const count = this.missing.length;

    this.sidebarEl.innerHTML = `
      <div style="padding:14px;display:flex;flex-direction:column;gap:12px;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;color:#e6edf3;">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;">
          <strong style="font-size:14px;">CivitAI Missing Models</strong>
          <span class="cmm-badge ${count > 0 ? "" : "cmm-badge-ok"}">${count}</span>
        </div>
        <div style="display:flex;flex-wrap:wrap;gap:6px;">
          <span class="cmm-pill ${aria2.available ? "cmm-pill-ok" : "cmm-pill-red"}">
            ${aria2.available ? "aria2c Ready" : "aria2c Missing"}
          </span>
          <span class="cmm-pill ${cfg.has_api_key ? "cmm-pill-ok" : "cmm-pill-warn"}">
            ${cfg.has_api_key ? "CivitAI Key" : "No CivitAI Key"}
          </span>
          <span class="cmm-pill ${cfg.has_hf_token ? "cmm-pill-hf" : ""}">
            ${cfg.has_hf_token ? "HF Token" : "No HF Token"}
          </span>
        </div>
        <div style="font-size:12px;color:#8b949e;line-height:1.4;">
          Detects missing workflow models, searches <code>civitai.com</code>, <code>civitai.red</code>, and <code>huggingface.co</code>, downloads via <code>aria2c</code>, or uploads local LoRAs straight into <code>models/loras/</code>.
        </div>
        <div style="display:flex;flex-direction:column;gap:8px;">
          <button type="button" class="cmm-btn cmm-btn-blue" data-sb="open">Open Missing Models Panel</button>
          <button type="button" class="cmm-btn cmm-btn-primary" data-sb="scan-search">Scan &amp; Search Models</button>
          <button type="button" class="cmm-btn" data-sb="download-url">Download from URL</button>
          <button type="button" class="cmm-btn" data-sb="upload-lora">Upload Local LoRA</button>
          <button type="button" class="cmm-btn" data-sb="settings">API Keys &amp; Settings</button>
        </div>
        ${
          count > 0
            ? `<div style="border-top:1px solid #30363d;padding-top:10px;display:flex;flex-direction:column;gap:6px;">
                <div style="font-size:11px;font-weight:600;color:#8b949e;text-transform:uppercase;">Missing (${count})</div>
                ${this.missing
                  .slice(0, 8)
                  .map(
                    (m) =>
                      `<div style="font-size:12px;font-family:ui-monospace,monospace;word-break:break-all;padding:4px 6px;border-radius:4px;background:#0d1117;border:1px solid #30363d;">
                        ${escapeHtml(m.basename || m.filename)}
                        <span style="color:#8b949e;font-family:sans-serif;"> (${escapeHtml(m.folder)})</span>
                      </div>`
                  )
                  .join("")}
                ${count > 8 ? `<div style="font-size:11px;color:#8b949e;">+${count - 8} more...</div>` : ""}
              </div>`
            : ""
        }
      </div>
    `;

    this.sidebarEl.querySelector('[data-sb="open"]')?.addEventListener("click", () => this.openModal());
    this.sidebarEl.querySelector('[data-sb="scan-search"]')?.addEventListener("click", () => this.openModal({ autoSearch: true }));
    this.sidebarEl.querySelector('[data-sb="download-url"]')?.addEventListener("click", () => {
      this.urlOpen = true;
      this.openModal();
    });
    this.sidebarEl.querySelector('[data-sb="upload-lora"]')?.addEventListener("click", () => {
      this.uploadOpen = true;
      this.uploadFolder = "loras";
      this.openModal();
    });
    this.sidebarEl.querySelector('[data-sb="settings"]')?.addEventListener("click", () => {
      this.settingsOpen = true;
      this.openModal();
    });
  }

  async apiJson(path, options = {}) {
    const resp = await api.fetchApi(`${API_BASE}${path}`, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.error || `HTTP ${resp.status}`);
    }
    return data;
  }

  async fetchStatus() {
    try {
      this.status = await this.apiJson("/status");
    } catch (err) {
      console.warn("[CivitAI Missing Models] Failed to fetch status:", err);
    }
  }

  async fetchDownloads() {
    try {
      const data = await this.apiJson("/downloads");
      for (const job of data.jobs || []) {
        this.recordJob(job);
      }
    } catch (err) {
      console.warn("[CivitAI Missing Models] Failed to fetch downloads:", err);
    }
  }

  recordJob(job) {
    if (!job || !job.job_id) return;
    this.jobsById.set(job.job_id, job);
    const key = `${job.folder}::${String(job.filename || "").toLowerCase()}`;
    const existing = this.jobsByModelKey.get(key);
    if (!existing || (job.updated_at || 0) >= (existing.updated_at || 0)) {
      this.jobsByModelKey.set(key, job);
    }
  }

  bindProgressEvents() {
    api.addEventListener("civitai_missing_models.progress", (event) => {
      const job = event.detail;
      if (!job) return;
      this.recordJob(job);
      if (this.modalOverlay) {
        this.updateJobProgressInDom(job);
      }
      if (job.status === "completed") {
        this.refreshComfyNodeLists();
      }
    });
  }

  renderProgressHtml(job) {
    if (!job) return "";
    const fillClass =
      job.status === "completed" ? "done" : job.status === "failed" || job.status === "cancelled" ? "error" : "";
    const active = ["queued", "resolving", "downloading"].includes(job.status);
    return `
      <div class="cmm-progress-wrap">
        <div class="cmm-progress-bar-bg">
          <div class="cmm-progress-bar-fill ${fillClass}" style="width: ${job.percent || 0}%"></div>
        </div>
        <div class="cmm-progress-meta">
          <span>
            <strong>${escapeHtml(job.status.toUpperCase())}</strong>
            ${job.domain ? `via ${escapeHtml(job.domain)}` : ""}
            ${job.downloaded ? `&bull; ${escapeHtml(job.downloaded)}${job.total ? ` / ${escapeHtml(job.total)}` : ""} (${job.percent}%)` : ""}
            ${job.speed ? `&bull; ${escapeHtml(job.speed)}` : ""}
            ${job.connections ? `&bull; ${job.connections} conn` : ""}
            ${job.eta ? `&bull; ETA ${escapeHtml(job.eta)}` : ""}
            ${job.error ? `&bull; <span style="color:#ff7b72">${escapeHtml(job.error)}</span>` : ""}
          </span>
          ${
            active
              ? `<button type="button" class="cmm-btn cmm-btn-danger" data-cancel-job="${escapeHtml(job.job_id)}">Cancel</button>`
              : ""
          }
        </div>
      </div>
    `;
  }

  updateJobProgressInDom(job) {
    if (!this.modalOverlay || !job) return;
    const modelKey = `${job.folder}::${String(job.filename || "").toLowerCase()}`;
    const escapedKey = CSS.escape(modelKey);
    const card = this.modalOverlay.querySelector(`.cmm-card[data-model-id="${escapedKey}"]`);
    if (card) {
      const slot = card.querySelector(`[data-progress-slot="${escapedKey}"]`);
      if (slot) {
        slot.innerHTML = this.renderProgressHtml(job);
        const cancelBtn = slot.querySelector("[data-cancel-job]");
        if (cancelBtn) {
          cancelBtn.addEventListener("click", () => {
            const jobId = cancelBtn.getAttribute("data-cancel-job");
            if (jobId) this.cancelDownload(jobId);
          });
        }
      }

      const dlBtn = card.querySelector(`[data-download="${escapedKey}"]`);
      if (dlBtn) {
        const aria2Available = Boolean(this.status?.aria2?.available);
        const isDownloading = ["queued", "resolving", "downloading"].includes(job.status);
        const isDone = job.status === "completed";
        dlBtn.disabled = !aria2Available || isDownloading || isDone;
        dlBtn.textContent = isDone ? "Downloaded" : isDownloading ? "Downloading..." : "Download (aria2)";
      }
    }

    if (this.manualJobIds.has(job.job_id)) {
      this.updateManualDownloadsInDom();
    }
  }

  hookWorkflowLoad() {
    const origLoadGraphData = app.loadGraphData?.bind(app);
    if (!origLoadGraphData) return;

    app.loadGraphData = async (...args) => {
      const res = await origLoadGraphData(...args);
      if (this.status?.config?.auto_scan_on_load !== false) {
        setTimeout(() => this.scanCurrentWorkflow({ showToast: true }), 400);
      }
      return res;
    };
  }

  injectToolbarButton() {
    if (this.toolbarBtn) return;

    const btn = document.createElement("button");
    btn.className = "cmm-toolbar-btn";
    btn.title = "Detect missing workflow models, search CivitAI (.com & .red), and download with aria2";
    btn.innerHTML = `<span>Missing Models</span><span class="cmm-badge cmm-badge-ok" style="display:none">0</span>`;
    btn.addEventListener("click", () => this.openModal());
    this.toolbarBtn = btn;

    // Try ComfyUI top menu bar variants (legacy & transition) if present
    const attach = () => {
      const topBar =
        app.menu?.settingsGroup?.element?.parentElement ||
        document.querySelector(".comfyui-menu-right") ||
        document.querySelector(".comfyui-menu .flex") ||
        document.querySelector(".comfy-menu");
      if (topBar && !btn.isConnected) {
        topBar.prepend(btn);
        return true;
      }
      return false;
    };

    if (!attach()) {
      const observer = new MutationObserver(() => {
        if (attach()) observer.disconnect();
      });
      observer.observe(document.body, { childList: true, subtree: true });
    }
  }

  updateBadge() {
    if (!this.toolbarBtn) return;
    const badge = this.toolbarBtn.querySelector(".cmm-badge");
    if (!badge) return;
    const count = this.missing.length;
    if (count > 0) {
      badge.style.display = "inline-flex";
      badge.textContent = String(count);
      badge.classList.remove("cmm-badge-ok");
    } else {
      badge.style.display = "none";
    }
  }

  showToast(count) {
    this.dismissToast();
    const toast = document.createElement("div");
    toast.className = "cmm-toast";
    toast.innerHTML = `
      <div><strong>${count} missing model${count === 1 ? "" : "s"}</strong> detected in this workflow.</div>
      <button type="button" data-action="open">Find & Download</button>
      <button type="button" class="cmm-toast-close" data-action="close">&times;</button>
    `;
    toast.querySelector('[data-action="open"]').addEventListener("click", () => {
      this.dismissToast();
      this.openModal({ autoSearch: true });
    });
    toast.querySelector('[data-action="close"]').addEventListener("click", () => this.dismissToast());
    document.body.appendChild(toast);
    this.toastEl = toast;

    setTimeout(() => {
      if (this.toastEl === toast) this.dismissToast();
    }, 10000);
  }

  dismissToast() {
    if (this.toastEl) {
      this.toastEl.remove();
      this.toastEl = null;
    }
  }

  async scanCurrentWorkflow({ showToast = false } = {}) {
    if (!app.graph) return;
    const workflow = app.graph.serialize();
    try {
      const res = await this.apiJson("/scan", {
        method: "POST",
        body: JSON.stringify({ workflow }),
      });
      this.missing = res.missing || [];
      this.totalReferenced = res.total_referenced || 0;
      this.updateBadge();
      this.renderSidebarContent();
      if (showToast && this.missing.length > 0 && !this.modalOverlay) {
        this.showToast(this.missing.length);
      }
      if (this.modalOverlay) {
        this.renderModalContent();
      }
    } catch (err) {
      console.error("[CivitAI Missing Models] Scan failed:", err);
    }
  }

  async searchOne(model, customQuery = "") {
    const state = this.searchResults.get(model.id) || { selectedIdx: 0 };
    state.loading = true;
    state.error = "";
    if (customQuery !== undefined) state.customQuery = customQuery;
    this.searchResults.set(model.id, state);
    this.renderModalContent();

    try {
      const res = await this.apiJson("/search", {
        method: "POST",
        body: JSON.stringify({
          filename: model.filename,
          folder: model.folder,
          known_url: model.known_url || "",
          custom_query: state.customQuery || "",
          source: this.getSearchSource(),
        }),
      });
      state.loading = false;
      state.candidates = res.candidates || [];
      state.selectedIdx = 0;
      state.domainsSearched = res.domains_searched || [];
      state.error = res.error || "";
    } catch (err) {
      state.loading = false;
      state.error = err.message;
    }
    this.searchResults.set(model.id, state);
    this.renderModalContent();
  }

  async searchAll() {
    if (!this.missing.length) return;
    for (const m of this.missing) {
      const st = this.searchResults.get(m.id) || { selectedIdx: 0 };
      st.loading = true;
      st.error = "";
      this.searchResults.set(m.id, st);
    }
    this.renderModalContent();

    try {
      const res = await this.apiJson("/search", {
        method: "POST",
        body: JSON.stringify({ items: this.missing, source: this.getSearchSource() }),
      });
      for (const item of res.results || []) {
        this.searchResults.set(item.id, {
          loading: false,
          candidates: item.candidates || [],
          selectedIdx: 0,
          domainsSearched: item.domains_searched || [],
          error: item.error || "",
          customQuery: "",
        });
      }
    } catch (err) {
      for (const m of this.missing) {
        const st = this.searchResults.get(m.id) || {};
        st.loading = false;
        st.error = err.message;
        this.searchResults.set(m.id, st);
      }
    }
    this.renderModalContent();
  }

  async startDownloadForModel(model) {
    const st = this.searchResults.get(model.id);
    const cand = st?.candidates?.[st.selectedIdx || 0];
    if (!cand) return;

    try {
      const res = await this.apiJson("/download", {
        method: "POST",
        body: JSON.stringify({
          filename: model.filename,
          folder: model.folder,
          download_url: cand.download_url,
          version_id: cand.version_id,
          model_name: cand.model_name,
          primary_domain: cand.primary_domain,
          source: cand.source || "",
        }),
      });
      if (res.job) {
        this.recordJob(res.job);
      }
    } catch (err) {
      alert(`Download failed to start: ${err.message}`);
    }
    this.renderModalContent();
  }

  async downloadAllMatched() {
    for (const model of this.missing) {
      const st = this.searchResults.get(model.id);
      const cand = st?.candidates?.[st.selectedIdx || 0];
      const job = this.jobsByModelKey.get(model.id);
      if (cand && (!job || job.status === "failed" || job.status === "cancelled")) {
        await this.startDownloadForModel(model);
      }
    }
  }

  async cancelDownload(jobId) {
    try {
      const res = await this.apiJson(`/downloads/${encodeURIComponent(jobId)}/cancel`, {
        method: "POST",
      });
      if (res.job) this.recordJob(res.job);
    } catch (err) {
      console.error("[CivitAI Missing Models] Cancel failed:", err);
    }
    this.renderModalContent();
  }

  async refreshComfyNodeLists() {
    try {
      if (typeof app.refreshComboInNodes === "function") {
        await app.refreshComboInNodes();
      }
    } catch (err) {
      console.warn("[CivitAI Missing Models] Could not refresh node combos:", err);
    }
  }

  async saveSettingsFromForm(formEl) {
    const apiKeyInput = formEl.querySelector('[name="civitai_api_key"]');
    const hfTokenInput = formEl.querySelector('[name="hf_token"]');
    const domCom = formEl.querySelector('[name="domain_com"]').checked;
    const domRed = formEl.querySelector('[name="domain_red"]').checked;
    const domains = [];
    if (domCom) domains.push("https://civitai.com");
    if (domRed) domains.push("https://civitai.red");

    const payload = {
      domains,
      aria2c_path: formEl.querySelector('[name="aria2c_path"]').value.trim(),
      aria2c_connections: Number(formEl.querySelector('[name="aria2c_connections"]').value),
      aria2c_splits: Number(formEl.querySelector('[name="aria2c_splits"]').value),
      aria2c_max_concurrent: Number(formEl.querySelector('[name="aria2c_max_concurrent"]').value),
      auto_scan_on_load: formEl.querySelector('[name="auto_scan_on_load"]').checked,
    };

    // Only overwrite stored keys if the user typed something new
    const newKey = apiKeyInput ? apiKeyInput.value.trim() : "";
    if (newKey) {
      payload.civitai_api_key = newKey;
    }
    const newHfToken = hfTokenInput ? hfTokenInput.value.trim() : "";
    if (newHfToken) {
      payload.hf_token = newHfToken;
    }

    try {
      const res = await this.apiJson("/config", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      this.status.config = res.config;
      this.status.aria2 = res.aria2;
      this.settingsOpen = false;
      this.renderSidebarContent();
      this.renderModalContent();
    } catch (err) {
      alert(`Failed to save settings: ${err.message}`);
    }
  }

  async setSearchSource(source) {
    if (!this.status.config) this.status.config = {};
    this.status.config.search_source = source;
    this.renderModalContent();
    try {
      const res = await this.apiJson("/config", {
        method: "POST",
        body: JSON.stringify({ search_source: source }),
      });
      this.status.config = res.config;
    } catch (err) {
      console.warn("[CivitAI Missing Models] Failed to persist search_source:", err);
    }
  }

  async clearApiKey() {
    try {
      const res = await this.apiJson("/config", {
        method: "POST",
        body: JSON.stringify({ civitai_api_key: "" }),
      });
      this.status.config = res.config;
      this.keyTestMessage = "";
      this.keyTestValid = null;
      this.renderSidebarContent();
      this.renderModalContent();
    } catch (err) {
      alert(`Failed to clear API key: ${err.message}`);
    }
  }

  async testApiKey(candidateKey = "") {
    this.keyTestMessage = "Testing API key...";
    this.keyTestValid = null;
    this.renderModalContent();

    try {
      const res = await this.apiJson("/test-key", {
        method: "POST",
        body: JSON.stringify(candidateKey ? { civitai_api_key: candidateKey } : {}),
      });
      if (res.valid) {
        this.keyTestValid = true;
        this.keyTestMessage = `Valid! Authenticated as ${res.username} (${res.domain}).`;
      } else {
        this.keyTestValid = false;
        this.keyTestMessage = res.error || "Invalid API key.";
      }
    } catch (err) {
      this.keyTestValid = false;
      this.keyTestMessage = err.message;
    }
    this.renderModalContent();
  }

  async clearHfToken() {
    try {
      const res = await this.apiJson("/config", {
        method: "POST",
        body: JSON.stringify({ hf_token: "" }),
      });
      this.status.config = res.config;
      this.hfTestMessage = "";
      this.hfTestValid = null;
      this.renderSidebarContent();
      this.renderModalContent();
    } catch (err) {
      alert(`Failed to clear HuggingFace token: ${err.message}`);
    }
  }

  async testHfToken(candidateToken = "") {
    this.hfTestMessage = "Testing HuggingFace token...";
    this.hfTestValid = null;
    this.renderModalContent();

    try {
      const res = await this.apiJson("/test-hf-token", {
        method: "POST",
        body: JSON.stringify(candidateToken ? { hf_token: candidateToken } : {}),
      });
      if (res.valid) {
        this.hfTestValid = true;
        this.hfTestMessage = `Valid! Authenticated as ${res.username} (${res.domain}).`;
      } else {
        this.hfTestValid = false;
        this.hfTestMessage = res.error || "Invalid HuggingFace token.";
      }
    } catch (err) {
      this.hfTestValid = false;
      this.hfTestMessage = err.message;
    }
    this.renderModalContent();
  }

  renderUploadListHtml() {
    if (!this.uploads.size) return "";
    const items = Array.from(this.uploads.values()).sort((a, b) => b.createdAt - a.createdAt);
    const isActive = (u) => u.status === "queued" || u.status === "uploading";
    const finishedCount = items.filter((u) => !isActive(u)).length;
    const queuedCount = items.filter((u) => u.status === "queued").length;
    const headerHtml = `
      <div class="cmm-list-header">
        <span>Uploads (${items.length}${queuedCount > 0 ? ` &bull; ${queuedCount} queued` : ""})</span>
        ${
          finishedCount > 0
            ? `<button type="button" class="cmm-btn cmm-btn-xs" data-clear-uploads>Clear history (${finishedCount})</button>`
            : ""
        }
      </div>
    `;
    const rowsHtml = items
      .map((u) => {
        const fillClass =
          u.status === "completed" ? "done" : u.status === "failed" || u.status === "cancelled" ? "error" : "";
        const active = isActive(u);
        return `
          <div class="cmm-upload-item">
            <div class="cmm-progress-meta">
              <span>
                <strong>${escapeHtml(u.filename)}</strong>
                <span class="cmm-pill" style="margin-left:4px;">models/${escapeHtml(u.folder)}/</span>
              </span>
              <span style="display:inline-flex;align-items:center;gap:6px;">
                ${
                  u.status === "queued"
                    ? `<span class="cmm-pill cmm-pill-blue">QUEUED</span>
                       <button type="button" class="cmm-btn cmm-btn-danger cmm-btn-xs" data-cancel-upload="${escapeHtml(u.id)}">Cancel</button>`
                    : active
                    ? `<button type="button" class="cmm-btn cmm-btn-danger cmm-btn-xs" data-cancel-upload="${escapeHtml(u.id)}">Cancel</button>`
                    : `<span class="cmm-pill ${u.status === "completed" ? "cmm-pill-ok" : "cmm-pill-red"}">${escapeHtml(u.status.toUpperCase())}</span>
                       <button type="button" class="cmm-dismiss-btn" data-dismiss-upload="${escapeHtml(u.id)}" title="Remove from list">&times;</button>`
                }
              </span>
            </div>
            <div class="cmm-progress-bar-bg">
              <div class="cmm-progress-bar-fill ${fillClass}" style="width: ${u.percent || 0}%"></div>
            </div>
            <div class="cmm-progress-meta">
              <span>
                ${
                  u.status === "queued"
                    ? `Waiting in queue &bull; ${formatBytes(u.totalBytes)}`
                    : `${formatBytes(u.sentBytes)} / ${formatBytes(u.totalBytes)} (${u.percent || 0}%)`
                }
                ${u.speed ? `&bull; ${escapeHtml(u.speed)}` : ""}
                ${u.error ? `&bull; <span style="color:#ff7b72">${escapeHtml(u.error)}</span>` : ""}
              </span>
            </div>
          </div>
        `;
      })
      .join("");
    return headerHtml + rowsHtml;
  }

  bindUploadListHandlers(container) {
    if (!container) return;
    container.querySelector("[data-clear-uploads]")?.addEventListener("click", () => this.clearFinishedUploads());
    container.querySelectorAll("[data-cancel-upload]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.getAttribute("data-cancel-upload");
        if (id) this.cancelUpload(id);
      });
    });
    container.querySelectorAll("[data-dismiss-upload]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.getAttribute("data-dismiss-upload");
        if (id) this.dismissUpload(id);
      });
    });
  }

  updateUploadListInDom() {
    if (!this.modalOverlay) return;
    const container = this.modalOverlay.querySelector("[data-upload-list]");
    if (!container) return;
    const prevScroll = container.scrollTop;
    container.innerHTML = this.renderUploadListHtml();
    this.bindUploadListHandlers(container);
    container.scrollTop = prevScroll;
  }

  dismissUpload(localId) {
    const state = this.uploads.get(localId);
    if (!state || state.status === "uploading" || state.status === "queued") return;
    this.uploads.delete(localId);
    this.updateUploadListInDom();
  }

  clearFinishedUploads() {
    for (const [id, state] of this.uploads.entries()) {
      if (state.status !== "uploading" && state.status !== "queued") {
        this.uploads.delete(id);
      }
    }
    this.updateUploadListInDom();
  }

  async cancelUpload(localId) {
    const state = this.uploads.get(localId);
    if (!state || (state.status !== "uploading" && state.status !== "queued")) return;
    state.cancelled = true;
    state.status = "cancelled";
    state.error = "Cancelled by user";
    state.speed = "";
    this.uploadQueue = this.uploadQueue.filter((item) => item.state.id !== localId);
    this.updateUploadListInDom();
    if (state.serverUploadId) {
      try {
        await this.apiJson("/upload/cancel", {
          method: "POST",
          body: JSON.stringify({ upload_id: state.serverUploadId }),
        });
      } catch (_err) {
        // Ignore cleanup errors
      }
    }
  }

  async uploadFiles(fileList, overrides = {}) {
    const files = Array.from(fileList || []).filter(Boolean);
    if (!files.length) return;

    const folder = overrides.folder || this.uploadFolder || "loras";
    const subfolder = overrides.subfolder !== undefined ? overrides.subfolder : this.uploadSubfolder || "";
    const overwrite = overrides.overwrite !== undefined ? overrides.overwrite : this.uploadOverwrite;

    const baseTs = Date.now();
    files.forEach((file, idx) => {
      const localId = `up-${baseTs}-${idx}-${Math.random().toString(36).slice(2, 8)}`;
      const state = {
        id: localId,
        serverUploadId: null,
        filename: subfolder ? `${subfolder.replace(/^\/+|\/+$/g, "")}/${file.name}` : file.name,
        folder,
        totalBytes: file.size,
        sentBytes: 0,
        percent: 0,
        speed: "",
        status: "queued",
        error: "",
        cancelled: false,
        createdAt: baseTs + idx,
      };
      this.uploads.set(localId, state);
      this.uploadQueue.push({ state, file, folder, subfolder, overwrite });
    });

    if (!this.uploadOpen) {
      this.uploadOpen = true;
      this.renderModalContent();
    } else {
      this.updateUploadListInDom();
    }

    if (!this.uploadWorkerRunning) {
      await this._processUploadQueue();
    }
  }

  async _processUploadQueue() {
    if (this.uploadWorkerRunning) return;
    this.uploadWorkerRunning = true;
    let completedAny = false;

    try {
      while (this.uploadQueue.length > 0) {
        const item = this.uploadQueue.shift();
        if (!item || item.state.cancelled) continue;
        const ok = await this._uploadQueuedItem(item);
        if (ok) completedAny = true;
      }
    } finally {
      this.uploadWorkerRunning = false;
    }

    if (completedAny) {
      await this.refreshComfyNodeLists();
      await this.scanCurrentWorkflow({ showToast: false });
    }
  }

  async _uploadQueuedItem({ state, file, folder, subfolder, overwrite }) {
    if (state.cancelled) return false;
    state.status = "uploading";
    this.updateUploadListInDom();

    try {
      const init = await this.apiJson("/upload/init", {
        method: "POST",
        body: JSON.stringify({
          filename: file.name,
          folder,
          subfolder,
          total_size: file.size,
          overwrite,
        }),
      });
      state.serverUploadId = init.upload_id;
      const chunkSize = init.chunk_size || 4 * 1024 * 1024;
      const startedAt = performance.now();

      for (let offset = 0; offset < file.size; offset += chunkSize) {
        if (state.cancelled) return false;
        const slice = file.slice(offset, Math.min(offset + chunkSize, file.size));
        const resp = await api.fetchApi(
          `${API_BASE}/upload/chunk?upload_id=${encodeURIComponent(init.upload_id)}&offset=${offset}`,
          {
            method: "POST",
            headers: { "Content-Type": "application/octet-stream" },
            body: slice,
          }
        );
        const chunkData = await resp.json().catch(() => ({}));
        if (!resp.ok) {
          throw new Error(chunkData.error || `Chunk upload failed (HTTP ${resp.status})`);
        }
        if (state.cancelled) return false;

        state.sentBytes = Math.min(file.size, offset + slice.size);
        state.percent = file.size > 0 ? Math.min(100, Math.round((state.sentBytes / file.size) * 100)) : 100;
        const elapsedSec = Math.max(0.05, (performance.now() - startedAt) / 1000);
        state.speed = `${formatBytes(state.sentBytes / elapsedSec)}/s`;
        this.updateUploadListInDom();
      }

      if (state.cancelled) return false;
      await this.apiJson("/upload/complete", {
        method: "POST",
        body: JSON.stringify({ upload_id: init.upload_id }),
      });

      state.status = "completed";
      state.percent = 100;
      state.sentBytes = file.size;
      state.speed = "";
      this.updateUploadListInDom();
      return true;
    } catch (err) {
      if (state.cancelled) return false;
      state.status = "failed";
      state.speed = "";
      state.error = err.message || String(err);
      this.updateUploadListInDom();
      if (state.serverUploadId) {
        this.apiJson("/upload/cancel", {
          method: "POST",
          body: JSON.stringify({ upload_id: state.serverUploadId }),
        }).catch(() => {});
      }
      return false;
    }
  }

  async inspectManualUrl(urlText) {
    const cleaned = (urlText !== undefined ? urlText : this.urlInput || "").trim();
    this.urlInput = cleaned;
    if (!cleaned) {
      this.urlError = "Paste a CivitAI (.com / .red) or HuggingFace URL first.";
      this.urlCandidates = [];
      this.renderModalContent();
      return;
    }

    this.urlLoading = true;
    this.urlError = "";
    this.urlCandidates = [];
    this.urlSelectedIdx = 0;
    this.urlFilenameOverride = "";
    this.renderModalContent();

    try {
      const res = await this.apiJson("/inspect-url", {
        method: "POST",
        body: JSON.stringify({ url: cleaned }),
      });
      this.urlLoading = false;
      this.urlCandidates = res.candidates || [];
      this.urlSelectedIdx = 0;
      if (res.suggested_folder) {
        this.urlFolder = res.suggested_folder;
      }
      if (this.urlCandidates.length > 0) {
        this.urlFilenameOverride = this.urlCandidates[0].file_name || "";
      } else {
        this.urlError = "No downloadable model files found at that URL.";
      }
    } catch (err) {
      this.urlLoading = false;
      this.urlError = err.message || String(err);
    }
    this.renderModalContent();
  }

  async startManualUrlDownload() {
    const cand = this.urlCandidates[this.urlSelectedIdx || 0];
    if (!cand) return;

    const chosenName = (this.urlFilenameOverride || cand.file_name || "").trim();
    if (!chosenName) {
      alert("Please enter a target filename.");
      return;
    }

    try {
      const res = await this.apiJson("/download", {
        method: "POST",
        body: JSON.stringify({
          filename: chosenName,
          subfolder: this.urlSubfolder || "",
          folder: this.urlFolder || "checkpoints",
          download_url: cand.download_url,
          version_id: cand.version_id,
          model_name: cand.model_name,
          primary_domain: cand.primary_domain,
          source: cand.source || "",
        }),
      });
      if (res.job) {
        this.recordJob(res.job);
        this.manualJobIds.add(res.job.job_id);
        this.updateManualDownloadsInDom();
      }
    } catch (err) {
      alert(`Download failed to start: ${err.message}`);
    }
  }

  renderManualDownloadsHtml() {
    const jobs = Array.from(this.manualJobIds)
      .map((id) => this.jobsById.get(id))
      .filter(Boolean)
      .sort((a, b) => (b.created_at || 0) - (a.created_at || 0));
    if (!jobs.length) return "";
    const isActive = (j) => ["queued", "resolving", "downloading"].includes(j.status);
    const finishedCount = jobs.filter((j) => !isActive(j)).length;
    const headerHtml = `
      <div class="cmm-list-header">
        <span>URL Downloads (${jobs.length})</span>
        ${
          finishedCount > 0
            ? `<button type="button" class="cmm-btn cmm-btn-xs" data-clear-manual-downloads>Clear history (${finishedCount})</button>`
            : ""
        }
      </div>
    `;
    const rowsHtml = jobs
      .map(
        (job) => `
          <div class="cmm-upload-item">
            <div class="cmm-progress-meta">
              <span>
                <strong>${escapeHtml(job.filename)}</strong>
                <span class="cmm-pill" style="margin-left:4px;">models/${escapeHtml(job.folder)}/</span>
              </span>
              ${
                !isActive(job)
                  ? `<button type="button" class="cmm-dismiss-btn" data-dismiss-manual-job="${escapeHtml(job.job_id)}" title="Remove from list">&times;</button>`
                  : ""
              }
            </div>
            ${this.renderProgressHtml(job)}
          </div>
        `
      )
      .join("");
    return headerHtml + rowsHtml;
  }

  bindManualDownloadHandlers(container) {
    if (!container) return;
    container
      .querySelector("[data-clear-manual-downloads]")
      ?.addEventListener("click", () => this.clearFinishedManualDownloads());
    container.querySelectorAll("[data-cancel-job]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const jobId = btn.getAttribute("data-cancel-job");
        if (jobId) this.cancelDownload(jobId);
      });
    });
    container.querySelectorAll("[data-dismiss-manual-job]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const jobId = btn.getAttribute("data-dismiss-manual-job");
        if (jobId) this.dismissManualDownload(jobId);
      });
    });
  }

  updateManualDownloadsInDom() {
    if (!this.modalOverlay) return;
    const container = this.modalOverlay.querySelector("[data-manual-downloads]");
    if (!container) return;
    const prevScroll = container.scrollTop;
    container.innerHTML = this.renderManualDownloadsHtml();
    this.bindManualDownloadHandlers(container);
    container.scrollTop = prevScroll;
  }

  dismissManualDownload(jobId) {
    const job = this.jobsById.get(jobId);
    if (job && ["queued", "resolving", "downloading"].includes(job.status)) return;
    this.manualJobIds.delete(jobId);
    this.jobsById.delete(jobId);
    this.updateManualDownloadsInDom();
    this.apiJson(`/downloads/${encodeURIComponent(jobId)}`, { method: "DELETE" }).catch(() => {});
  }

  clearFinishedManualDownloads() {
    const toRemove = [];
    for (const jobId of this.manualJobIds) {
      const job = this.jobsById.get(jobId);
      if (!job || !["queued", "resolving", "downloading"].includes(job.status)) {
        toRemove.push(jobId);
      }
    }
    for (const jobId of toRemove) {
      this.manualJobIds.delete(jobId);
      this.jobsById.delete(jobId);
      this.apiJson(`/downloads/${encodeURIComponent(jobId)}`, { method: "DELETE" }).catch(() => {});
    }
    this.updateManualDownloadsInDom();
  }

  renderUrlPanelHtml(uploadFolders, aria2Available) {
    const cand = this.urlCandidates[this.urlSelectedIdx || 0];
    let previewHtml = "";

    if (this.urlLoading) {
      previewHtml = `<div class="cmm-candidate-sub">Inspecting URL...</div>`;
    } else if (this.urlError) {
      previewHtml = `<div class="cmm-pill cmm-pill-red">${escapeHtml(this.urlError)}</div>`;
    } else if (cand) {
      const domainBadges = (cand.domains || [cand.primary_domain])
        .map((d) => {
          const cls = d.includes("huggingface")
            ? "cmm-pill-hf"
            : d.includes(".red")
            ? "cmm-pill-red"
            : "cmm-pill-blue";
          return `<span class="cmm-pill ${cls}">${escapeHtml(d)}</span>`;
        })
        .join("");

      const selectorHtml =
        this.urlCandidates.length > 1
          ? `<select class="cmm-select" data-url-select-cand>
              ${this.urlCandidates
                .map(
                  (c, idx) =>
                    `<option value="${idx}" ${idx === this.urlSelectedIdx ? "selected" : ""}>
                      ${escapeHtml(c.file_name)}${c.version_name ? ` — ${escapeHtml(c.version_name)}` : ""} (${formatBytes(c.size_bytes)})
                    </option>`
                )
                .join("")}
            </select>`
          : "";

      previewHtml = `
        ${selectorHtml}
        <div class="cmm-candidate">
          ${cand.preview_url ? `<img class="cmm-thumb" src="${escapeHtml(cand.preview_url)}" alt="" loading="lazy" />` : ""}
          <div class="cmm-candidate-info">
            <a class="cmm-candidate-title" href="${escapeHtml(cand.page_url)}" target="_blank" rel="noopener noreferrer">
              ${escapeHtml(cand.model_name)}${cand.version_name ? ` &mdash; ${escapeHtml(cand.version_name)}` : ""}
            </a>
            <div class="cmm-candidate-sub">
              <span>${escapeHtml(cand.file_name)}</span>
              <span>&bull; ${formatBytes(cand.size_bytes)}</span>
              ${cand.base_model ? `<span class="cmm-pill">${escapeHtml(cand.base_model)}</span>` : ""}
              ${domainBadges}
              ${cand.nsfw ? `<span class="cmm-pill cmm-pill-red">NSFW</span>` : ""}
              ${cand.gated ? `<span class="cmm-pill cmm-pill-warn">Gated</span>` : ""}
            </div>
          </div>
          <div>
            <button
              type="button"
              class="cmm-btn cmm-btn-primary"
              data-act="start-url-download"
              ${aria2Available ? "" : "disabled"}
            >
              Download to models/${escapeHtml(this.urlFolder)}/
            </button>
          </div>
        </div>
      `;
    }

    return `
      <div class="cmm-url-panel" data-url-panel>
        <div class="cmm-url-row">
          <input
            class="cmm-input"
            type="text"
            data-manual-url-input
            value="${escapeHtml(this.urlInput)}"
            placeholder="Paste CivitAI (.com / .red) or HuggingFace URL (or owner/repo)..."
          />
          <button type="button" class="cmm-btn cmm-btn-blue" data-act="inspect-url" ${this.urlLoading ? "disabled" : ""}>
            ${this.urlLoading ? "Inspecting..." : "Inspect URL"}
          </button>
        </div>
        <div class="cmm-upload-controls">
          <div class="cmm-field" style="min-width:170px;">
            <label>Target ComfyUI Folder</label>
            <select class="cmm-select" data-url-folder>
              ${uploadFolders
                .map(
                  (f) =>
                    `<option value="${escapeHtml(f)}" ${f === this.urlFolder ? "selected" : ""}>models/${escapeHtml(f)}/</option>`
                )
                .join("")}
            </select>
          </div>
          <div class="cmm-field" style="flex:1;min-width:140px;">
            <label>Subfolder (optional)</label>
            <input class="cmm-input" type="text" data-url-subfolder value="${escapeHtml(this.urlSubfolder)}" placeholder="e.g. flux or sdxl" />
          </div>
          <div class="cmm-field" style="flex:1;min-width:180px;">
            <label>Filename (auto-filled after Inspect)</label>
            <input class="cmm-input" type="text" data-url-filename value="${escapeHtml(this.urlFilenameOverride)}" placeholder="model.safetensors" />
          </div>
        </div>
        ${previewHtml}
        <div class="cmm-manual-downloads" data-manual-downloads>${this.renderManualDownloadsHtml()}</div>
      </div>
    `;
  }

  async syncNativeSetting(partialConfig) {
    try {
      const res = await this.apiJson("/config", {
        method: "POST",
        body: JSON.stringify(partialConfig),
      });
      this.status.config = res.config;
      this.status.aria2 = res.aria2;
      if (this.modalOverlay) {
        this.renderModalContent();
      }
    } catch (err) {
      console.warn("[CivitAI Missing Models] Failed to sync setting:", err);
    }
  }

  async openModal({ autoSearch = false } = {}) {
    this.dismissToast();
    await this.fetchStatus();
    await this.scanCurrentWorkflow({ showToast: false });

    if (!this.modalOverlay) {
      const overlay = document.createElement("div");
      overlay.className = "cmm-overlay";
      overlay.addEventListener("click", (e) => {
        if (e.target === overlay) this.closeModal();
      });
      overlay.addEventListener("dragover", (e) => {
        e.preventDefault();
        e.stopPropagation();
      });
      overlay.addEventListener("drop", (e) => {
        e.preventDefault();
        e.stopPropagation();
      });
      const modal = document.createElement("div");
      modal.className = "cmm-modal";
      overlay.appendChild(modal);
      document.body.appendChild(overlay);
      this.modalOverlay = overlay;

      this._onEscKey = (e) => {
        if (e.key === "Escape" && this.modalOverlay) {
          e.preventDefault();
          e.stopPropagation();
          this.closeModal();
        }
      };
      document.addEventListener("keydown", this._onEscKey, true);
    }

    this.renderModalContent();
    if (autoSearch && this.missing.length > 0) {
      this.searchAll();
    }
  }

  closeModal() {
    if (this._onEscKey) {
      document.removeEventListener("keydown", this._onEscKey, true);
      this._onEscKey = null;
    }
    if (this.modalOverlay) {
      this.modalOverlay.remove();
      this.modalOverlay = null;
    }
  }

  renderModalContent() {
    if (!this.modalOverlay) return;
    const modal = this.modalOverlay.querySelector(".cmm-modal");
    const prevScrollEl = modal.querySelector(".cmm-scroll-container") || modal.querySelector(".cmm-body");
    const savedScrollTop = prevScrollEl ? prevScrollEl.scrollTop : 0;
    const cfg = this.status.config || {};
    const aria2 = this.status.aria2 || {};
    const domains = cfg.domains || ["https://civitai.com", "https://civitai.red"];
    const hasCom = domains.includes("https://civitai.com");
    const hasRed = domains.includes("https://civitai.red");
    const searchSource = this.getSearchSource();
    const uploadFolders = this.status.upload_folders || [
      "loras",
      "checkpoints",
      "vae",
      "controlnet",
      "diffusion_models",
      "text_encoders",
      "upscale_models",
      "embeddings",
    ];

    const matchedCount = this.missing.filter((m) => (this.searchResults.get(m.id)?.candidates?.length || 0) > 0).length;

    modal.innerHTML = `
      <div class="cmm-header">
        <div class="cmm-title-group">
          <h2 class="cmm-title">Missing Models Downloader</h2>
          <span class="cmm-pill ${aria2.available ? "cmm-pill-ok" : "cmm-pill-red"}">
            ${aria2.available ? "aria2c Ready" : "aria2c Missing"}
          </span>
          <span class="cmm-pill ${cfg.has_api_key ? "cmm-pill-ok" : "cmm-pill-warn"}">
            ${cfg.has_api_key ? `CivitAI (${escapeHtml(cfg.api_key_preview)})` : "No CivitAI Key"}
          </span>
          <span class="cmm-pill ${cfg.has_hf_token ? "cmm-pill-hf" : ""}">
            ${cfg.has_hf_token ? `HF (${escapeHtml(cfg.hf_token_preview)})` : "No HF Token"}
          </span>
        </div>
        <div class="cmm-actions">
          <button type="button" class="cmm-btn" data-act="rescan">Rescan</button>
          <button type="button" class="cmm-btn cmm-btn-blue" data-act="search-all" ${this.missing.length ? "" : "disabled"}>
            Search All (${this.missing.length})
          </button>
          <button type="button" class="cmm-btn cmm-btn-primary" data-act="download-all" ${matchedCount && aria2.available ? "" : "disabled"}>
            Download All (${matchedCount})
          </button>
          <button type="button" class="cmm-btn ${this.urlOpen ? "cmm-btn-active" : ""}" data-act="toggle-url">Download URL</button>
          <button type="button" class="cmm-btn ${this.uploadOpen ? "cmm-btn-active" : ""}" data-act="toggle-upload">Upload LoRA</button>
          <button type="button" class="cmm-btn ${this.settingsOpen ? "cmm-btn-active" : ""}" data-act="toggle-settings">Settings</button>
          <button type="button" class="cmm-btn" data-act="close">&times;</button>
        </div>
      </div>

      <div class="cmm-source-bar">
        <div class="cmm-source-group">
          <span class="cmm-source-label">Search Provider:</span>
          <div class="cmm-segmented" role="group" aria-label="Search provider">
            <button type="button" class="cmm-seg-btn ${searchSource === "both" ? "active" : ""}" data-set-source="both">
              Both
            </button>
            <button type="button" class="cmm-seg-btn ${searchSource === "civitai" ? "active" : ""}" data-set-source="civitai">
              CivitAI${hasCom && hasRed ? " (.com + .red)" : hasRed ? " (.red)" : " (.com)"}
            </button>
            <button type="button" class="cmm-seg-btn ${searchSource === "huggingface" ? "active-hf" : ""}" data-set-source="huggingface">
              HuggingFace
            </button>
          </div>
        </div>
        <span class="cmm-source-hint">Direct CivitAI or HuggingFace URLs (or <code>owner/repo</code>) auto-route automatically.</span>
      </div>

      ${
        !aria2.available
          ? `<div class="cmm-banner">
              <strong>aria2c not found.</strong> Install it for fast multi-connection downloads:
              macOS: <code>brew install aria2</code> &bull;
              Ubuntu/Debian: <code>sudo apt install aria2</code> &bull;
              Windows: <code>winget install aria2.aria2</code> (or set its path in Settings).
            </div>`
          : ""
      }

      <div class="cmm-scroll-container">
      ${this.urlOpen ? this.renderUrlPanelHtml(uploadFolders, aria2.available) : ""}

      ${
        this.uploadOpen
          ? `<div class="cmm-upload-panel" data-upload-panel>
              <div class="cmm-upload-controls">
                <div class="cmm-field" style="min-width:160px;">
                  <label>Target ComfyUI Folder</label>
                  <select class="cmm-select" name="upload_folder" data-upload-folder>
                    ${uploadFolders
                      .map(
                        (f) =>
                          `<option value="${escapeHtml(f)}" ${f === this.uploadFolder ? "selected" : ""}>models/${escapeHtml(f)}/</option>`
                      )
                      .join("")}
                  </select>
                </div>
                <div class="cmm-field" style="flex:1;min-width:160px;">
                  <label>Subfolder (optional)</label>
                  <input class="cmm-input" type="text" data-upload-subfolder value="${escapeHtml(this.uploadSubfolder)}" placeholder="e.g. my_loras (leave blank for root)" />
                </div>
                <div class="cmm-field">
                  <div class="cmm-checkbox-row" style="padding-bottom:4px;">
                    <label><input type="checkbox" data-upload-overwrite ${this.uploadOverwrite ? "checked" : ""} /> Overwrite if exists</label>
                  </div>
                </div>
                <div class="cmm-field">
                  <button type="button" class="cmm-btn cmm-btn-blue" data-act="pick-upload-files">Choose File(s)...</button>
                </div>
              </div>
              <input type="file" data-upload-file-input multiple accept=".safetensors,.ckpt,.pt,.pth,.bin,.gguf,.onnx,.sft" style="display:none" />
              <div class="cmm-dropzone" data-upload-dropzone>
                <strong>Drop local LoRA / model file(s) here</strong> or click to browse &mdash; uploads in 4 MB chunks straight into
                <code>models/${escapeHtml(this.uploadFolder)}/${this.uploadSubfolder ? `${escapeHtml(this.uploadSubfolder)}/` : ""}</code>
              </div>
              <div class="cmm-upload-list" data-upload-list>${this.renderUploadListHtml()}</div>
            </div>`
          : ""
      }

      ${
        this.settingsOpen
          ? `<form class="cmm-settings" data-settings-form>
              <div class="cmm-field">
                <label>CivitAI API Key ${cfg.has_api_key ? `(saved: ${escapeHtml(cfg.api_key_preview)})` : "(required for gated/NSFW downloads)"}</label>
                <div style="display:flex;gap:6px;">
                  <input class="cmm-input" style="flex:1" type="password" name="civitai_api_key" placeholder="Paste new CivitAI API key..." />
                  <button type="button" class="cmm-btn" data-act="test-key">Test</button>
                  ${cfg.has_api_key ? `<button type="button" class="cmm-btn" data-act="clear-key">Clear</button>` : ""}
                </div>
                ${
                  this.keyTestMessage
                    ? `<div style="font-size:11px;color:${this.keyTestValid === true ? "#56d364" : this.keyTestValid === false ? "#ff7b72" : "#8b949e"}">${escapeHtml(this.keyTestMessage)}</div>`
                    : ""
                }
              </div>
              <div class="cmm-field">
                <label>HuggingFace Access Token ${cfg.has_hf_token ? `(saved: ${escapeHtml(cfg.hf_token_preview)})` : "(optional; for gated/private HF repos)"}</label>
                <div style="display:flex;gap:6px;">
                  <input class="cmm-input" style="flex:1" type="password" name="hf_token" placeholder="Paste hf_... access token..." />
                  <button type="button" class="cmm-btn" data-act="test-hf-token">Test</button>
                  ${cfg.has_hf_token ? `<button type="button" class="cmm-btn" data-act="clear-hf-token">Clear</button>` : ""}
                </div>
                ${
                  this.hfTestMessage
                    ? `<div style="font-size:11px;color:${this.hfTestValid === true ? "#56d364" : this.hfTestValid === false ? "#ff7b72" : "#8b949e"}">${escapeHtml(this.hfTestMessage)}</div>`
                    : ""
                }
              </div>
              <div class="cmm-field">
                <label>CivitAI Domains to Query</label>
                <div class="cmm-checkbox-row">
                  <label><input type="checkbox" name="domain_com" ${hasCom ? "checked" : ""} /> civitai.com</label>
                  <label><input type="checkbox" name="domain_red" ${hasRed ? "checked" : ""} /> civitai.red</label>
                </div>
              </div>
              <div class="cmm-field">
                <label>aria2c Executable Path</label>
                <input class="cmm-input" type="text" name="aria2c_path" value="${escapeHtml(cfg.aria2c_path || "aria2c")}" />
              </div>
              <div class="cmm-field">
                <label>Connections (-x) / Splits (-s) / Concurrent</label>
                <div style="display:flex;gap:6px;">
                  <input class="cmm-input" style="width:64px" type="number" min="1" max="16" name="aria2c_connections" value="${cfg.aria2c_connections ?? 16}" title="Max connections per server" />
                  <input class="cmm-input" style="width:64px" type="number" min="1" max="64" name="aria2c_splits" value="${cfg.aria2c_splits ?? 16}" title="Splits per file" />
                  <input class="cmm-input" style="width:64px" type="number" min="1" max="8" name="aria2c_max_concurrent" value="${cfg.aria2c_max_concurrent ?? 2}" title="Concurrent downloads" />
                </div>
              </div>
              <div class="cmm-field">
                <label>Workflow Scan</label>
                <div class="cmm-checkbox-row">
                  <label><input type="checkbox" name="auto_scan_on_load" ${cfg.auto_scan_on_load !== false ? "checked" : ""} /> Auto-scan when loading workflows</label>
                </div>
              </div>
              <div class="cmm-field" style="justify-content:flex-end;">
                <button type="submit" class="cmm-btn cmm-btn-primary">Save Settings</button>
              </div>
            </form>`
          : ""
      }

      <div class="cmm-body">
        ${
          this.missing.length === 0
            ? `<div class="cmm-empty">
                All <strong>${this.totalReferenced}</strong> model${this.totalReferenced === 1 ? "" : "s"} referenced by this workflow are installed locally.
              </div>`
            : this.missing.map((m) => this.renderModelCardHtml(m, aria2.available)).join("")
        }
      </div>
      </div>

      <div class="cmm-footer">
        <span>Referenced: ${this.totalReferenced} &bull; Missing: ${this.missing.length}</span>
        <div style="display:flex;gap:8px;">
          <button type="button" class="cmm-btn" data-act="refresh-nodes">Refresh ComfyUI Model Lists</button>
        </div>
      </div>
    `;

    this.bindModalHandlers(modal);
    const nextScrollEl = modal.querySelector(".cmm-scroll-container") || modal.querySelector(".cmm-body");
    if (nextScrollEl && savedScrollTop > 0) {
      nextScrollEl.scrollTop = savedScrollTop;
    }
  }

  renderModelCardHtml(model, aria2Available) {
    const st = this.searchResults.get(model.id) || {};
    const candidates = st.candidates || [];
    const selectedIdx = st.selectedIdx || 0;
    const cand = candidates[selectedIdx];
    const job = this.jobsByModelKey.get(model.id);
    const searchSource = this.getSearchSource();

    const searchingText =
      searchSource === "huggingface"
        ? "Searching huggingface.co..."
        : searchSource === "civitai"
        ? "Searching civitai.com & civitai.red..."
        : "Searching CivitAI (.com / .red) & HuggingFace...";

    let candidateSection = "";
    if (st.loading) {
      candidateSection = `<div class="cmm-candidate-sub">${searchingText}</div>`;
    } else if (st.error) {
      candidateSection = `<div class="cmm-pill cmm-pill-red">Search error: ${escapeHtml(st.error)}</div>`;
    } else if (cand) {
      const domainBadges = (cand.domains || [cand.primary_domain])
        .map((d) => {
          const cls = d.includes("huggingface")
            ? "cmm-pill-hf"
            : d.includes(".red")
            ? "cmm-pill-red"
            : "cmm-pill-blue";
          return `<span class="cmm-pill ${cls}">${escapeHtml(d)}</span>`;
        })
        .join("");

      const selectorHtml =
        candidates.length > 1
          ? `<select class="cmm-select" data-select-cand="${escapeHtml(model.id)}">
              ${candidates
                .map((c, idx) => {
                  const tag = c.source === "huggingface" || (c.primary_domain || "").includes("huggingface") ? "[HF]" : "[CivitAI]";
                  return `<option value="${idx}" ${idx === selectedIdx ? "selected" : ""}>
                      ${tag} ${escapeHtml(c.model_name)} — ${escapeHtml(c.file_name)} (${Math.round(c.score)}%, ${formatBytes(c.size_bytes)})
                    </option>`;
                })
                .join("")}
            </select>`
          : "";

      const isDownloading = job && ["queued", "resolving", "downloading"].includes(job.status);
      const isDone = job && job.status === "completed";

      candidateSection = `
        ${selectorHtml}
        <div class="cmm-candidate">
          ${cand.preview_url ? `<img class="cmm-thumb" src="${escapeHtml(cand.preview_url)}" alt="" loading="lazy" />` : ""}
          <div class="cmm-candidate-info">
            <a class="cmm-candidate-title" href="${escapeHtml(cand.page_url)}" target="_blank" rel="noopener noreferrer">
              ${escapeHtml(cand.model_name)}${cand.version_name ? ` &mdash; ${escapeHtml(cand.version_name)}` : ""}
            </a>
            <div class="cmm-candidate-sub">
              <span>${escapeHtml(cand.file_name)}</span>
              <span>&bull; ${formatBytes(cand.size_bytes)}</span>
              ${cand.base_model ? `<span class="cmm-pill">${escapeHtml(cand.base_model)}</span>` : ""}
              <span class="cmm-pill ${cand.score >= 85 ? "cmm-pill-ok" : "cmm-pill-warn"}">${Math.round(cand.score)}% ${escapeHtml(cand.match_reason)}</span>
              ${domainBadges}
              ${cand.nsfw ? `<span class="cmm-pill cmm-pill-red">NSFW</span>` : ""}
              ${cand.gated ? `<span class="cmm-pill cmm-pill-warn">Gated</span>` : ""}
            </div>
          </div>
          <div>
            <button
              type="button"
              class="cmm-btn cmm-btn-primary"
              data-download="${escapeHtml(model.id)}"
              ${!aria2Available || isDownloading || isDone ? "disabled" : ""}
            >
              ${isDone ? "Downloaded" : isDownloading ? "Downloading..." : "Download (aria2)"}
            </button>
          </div>
        </div>
      `;
    } else if (st.candidates) {
      candidateSection = `<div class="cmm-candidate-sub">No matches found. Try switching Search Provider above, editing the query, or pasting a CivitAI / HuggingFace URL.</div>`;
    }

    const progressSection = `<div data-progress-slot="${escapeHtml(model.id)}">${this.renderProgressHtml(job)}</div>`;

    return `
      <div class="cmm-card" data-model-id="${escapeHtml(model.id)}">
        <div class="cmm-card-top">
          <div>
            <div class="cmm-model-filename">${escapeHtml(model.filename)}</div>
            <div class="cmm-meta-row">
              <span class="cmm-pill">${escapeHtml(model.folder)}</span>
              <span>Nodes: ${escapeHtml((model.node_types || []).join(", "))}</span>
              ${
                model.local_matches?.length
                  ? `<span class="cmm-pill cmm-pill-warn">Found locally at: ${escapeHtml(model.local_matches[0])}</span>`
                  : ""
              }
            </div>
          </div>
          <div class="cmm-search-bar">
            <input
              class="cmm-input"
              type="text"
              data-query-input="${escapeHtml(model.id)}"
              value="${escapeHtml(st.customQuery || "")}"
              placeholder="Query, CivitAI or HF URL..."
            />
            <button type="button" class="cmm-btn cmm-btn-blue" data-search-one="${escapeHtml(model.id)}">
              Search
            </button>
            <button type="button" class="cmm-btn" data-upload-for="${escapeHtml(model.id)}" title="Upload a local file directly into models/${escapeHtml(model.folder)}/">
              Upload
            </button>
          </div>
        </div>
        ${candidateSection}
        ${progressSection}
      </div>
    `;
  }

  bindModalHandlers(modal) {
    modal.querySelector('[data-act="close"]')?.addEventListener("click", () => this.closeModal());
    modal.querySelector('[data-act="rescan"]')?.addEventListener("click", () => this.scanCurrentWorkflow());
    modal.querySelector('[data-act="search-all"]')?.addEventListener("click", () => this.searchAll());
    modal.querySelector('[data-act="download-all"]')?.addEventListener("click", () => this.downloadAllMatched());
    modal.querySelector('[data-act="toggle-url"]')?.addEventListener("click", () => {
      this.urlOpen = !this.urlOpen;
      this.renderModalContent();
    });
    modal.querySelector('[data-act="toggle-upload"]')?.addEventListener("click", () => {
      this.uploadOpen = !this.uploadOpen;
      this.renderModalContent();
    });
    modal.querySelector('[data-act="toggle-settings"]')?.addEventListener("click", () => {
      this.settingsOpen = !this.settingsOpen;
      this.renderModalContent();
    });
    modal.querySelector('[data-act="clear-key"]')?.addEventListener("click", () => this.clearApiKey());
    modal.querySelector('[data-act="test-key"]')?.addEventListener("click", () => {
      const input = modal.querySelector('[name="civitai_api_key"]');
      this.testApiKey(input ? input.value.trim() : "");
    });
    modal.querySelector('[data-act="clear-hf-token"]')?.addEventListener("click", () => this.clearHfToken());
    modal.querySelector('[data-act="test-hf-token"]')?.addEventListener("click", () => {
      const input = modal.querySelector('[name="hf_token"]');
      this.testHfToken(input ? input.value.trim() : "");
    });
    modal.querySelector('[data-act="refresh-nodes"]')?.addEventListener("click", async () => {
      await this.refreshComfyNodeLists();
      await this.scanCurrentWorkflow();
    });

    modal.querySelectorAll("[data-set-source]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const src = btn.getAttribute("data-set-source");
        if (src) this.setSearchSource(src);
      });
    });

    // Manual URL download panel controls
    const manualUrlInput = modal.querySelector("[data-manual-url-input]");
    const urlFolderSel = modal.querySelector("[data-url-folder]");
    const urlSubInput = modal.querySelector("[data-url-subfolder]");
    const urlFilenameInput = modal.querySelector("[data-url-filename]");
    const urlCandSel = modal.querySelector("[data-url-select-cand]");

    if (manualUrlInput) {
      manualUrlInput.addEventListener("input", () => {
        this.urlInput = manualUrlInput.value;
      });
      manualUrlInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          this.inspectManualUrl(manualUrlInput.value);
        }
      });
    }
    modal.querySelector('[data-act="inspect-url"]')?.addEventListener("click", () => {
      this.inspectManualUrl(manualUrlInput ? manualUrlInput.value : this.urlInput);
    });
    if (urlFolderSel) {
      urlFolderSel.addEventListener("change", () => {
        this.urlFolder = urlFolderSel.value || "checkpoints";
        const dlBtn = modal.querySelector('[data-act="start-url-download"]');
        if (dlBtn) dlBtn.textContent = `Download to models/${this.urlFolder}/`;
      });
    }
    if (urlSubInput) {
      urlSubInput.addEventListener("input", () => {
        this.urlSubfolder = urlSubInput.value.trim();
      });
    }
    if (urlFilenameInput) {
      urlFilenameInput.addEventListener("input", () => {
        this.urlFilenameOverride = urlFilenameInput.value;
      });
    }
    if (urlCandSel) {
      urlCandSel.addEventListener("change", () => {
        this.urlSelectedIdx = Number(urlCandSel.value) || 0;
        const chosen = this.urlCandidates[this.urlSelectedIdx];
        if (chosen) {
          this.urlFilenameOverride = chosen.file_name || "";
        }
        this.renderModalContent();
      });
    }
    modal.querySelector('[data-act="start-url-download"]')?.addEventListener("click", () => {
      this.startManualUrlDownload();
    });
    this.bindManualDownloadHandlers(modal.querySelector("[data-manual-downloads]"));

    // Upload panel controls
    const folderSel = modal.querySelector("[data-upload-folder]");
    const subInput = modal.querySelector("[data-upload-subfolder]");
    const overwriteCb = modal.querySelector("[data-upload-overwrite]");
    const fileInput = modal.querySelector("[data-upload-file-input]");
    const dropzone = modal.querySelector("[data-upload-dropzone]");

    if (folderSel) {
      folderSel.addEventListener("change", () => {
        this.uploadFolder = folderSel.value || "loras";
        this.renderModalContent();
      });
    }
    if (subInput) {
      subInput.addEventListener("input", () => {
        this.uploadSubfolder = subInput.value.trim();
      });
    }
    if (overwriteCb) {
      overwriteCb.addEventListener("change", () => {
        this.uploadOverwrite = overwriteCb.checked;
      });
    }
    modal.querySelector('[data-act="pick-upload-files"]')?.addEventListener("click", () => fileInput?.click());
    if (fileInput) {
      fileInput.addEventListener("change", () => {
        if (fileInput.files?.length) {
          this.uploadFiles(fileInput.files);
          fileInput.value = "";
        }
      });
    }
    if (dropzone) {
      dropzone.addEventListener("click", () => fileInput?.click());
      dropzone.addEventListener("dragenter", (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropzone.classList.add("dragover");
      });
      dropzone.addEventListener("dragover", (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropzone.classList.add("dragover");
      });
      dropzone.addEventListener("dragleave", (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropzone.classList.remove("dragover");
      });
      dropzone.addEventListener("drop", (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropzone.classList.remove("dragover");
        const dropped = extractDroppedFiles(e.dataTransfer);
        if (dropped.length) {
          this.uploadFiles(dropped);
        }
      });
    }
    this.bindUploadListHandlers(modal.querySelector("[data-upload-list]"));

    const settingsForm = modal.querySelector("[data-settings-form]");
    if (settingsForm) {
      settingsForm.addEventListener("submit", (e) => {
        e.preventDefault();
        this.saveSettingsFromForm(settingsForm);
      });
    }

    const modelById = new Map(this.missing.map((m) => [m.id, m]));

    modal.querySelectorAll("[data-search-one]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.getAttribute("data-search-one");
        const model = modelById.get(id);
        const input = modal.querySelector(`[data-query-input="${CSS.escape(id)}"]`);
        if (model) this.searchOne(model, input ? input.value.trim() : "");
      });
    });

    modal.querySelectorAll("[data-upload-for]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.getAttribute("data-upload-for");
        const model = modelById.get(id);
        if (!model) return;
        const picker = document.createElement("input");
        picker.type = "file";
        picker.accept = ".safetensors,.ckpt,.pt,.pth,.bin,.gguf,.onnx,.sft";
        picker.addEventListener("change", () => {
          if (picker.files?.length) {
            const slashIdx = model.filename.lastIndexOf("/");
            const subfolder = slashIdx > 0 ? model.filename.slice(0, slashIdx) : "";
            this.uploadFolder = model.folder || "loras";
            this.uploadSubfolder = subfolder;
            this.uploadFiles(picker.files, { folder: this.uploadFolder, subfolder });
          }
        });
        picker.click();
      });
    });

    modal.querySelectorAll("[data-query-input]").forEach((input) => {
      input.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          const id = input.getAttribute("data-query-input");
          const model = modelById.get(id);
          if (model) this.searchOne(model, input.value.trim());
        }
      });
    });

    modal.querySelectorAll("[data-select-cand]").forEach((sel) => {
      sel.addEventListener("change", () => {
        const id = sel.getAttribute("data-select-cand");
        const st = this.searchResults.get(id);
        if (st) {
          st.selectedIdx = Number(sel.value) || 0;
          this.renderModalContent();
        }
      });
    });

    modal.querySelectorAll("[data-download]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.getAttribute("data-download");
        const model = modelById.get(id);
        if (model) this.startDownloadForModel(model);
      });
    });

    modal.querySelectorAll(".cmm-body [data-cancel-job]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const jobId = btn.getAttribute("data-cancel-job");
        if (jobId) this.cancelDownload(jobId);
      });
    });
  }
}

const ui = new CivitAIMissingModelsUI();

app.registerExtension({
  name: EXTENSION_NAME,
  commands: [
    {
      id: "CivitAI.MissingModels.Open",
      label: "Open Missing Models Downloader",
      icon: "pi pi-download",
      function: () => ui.openModal(),
    },
    {
      id: "CivitAI.MissingModels.ScanAndSearch",
      label: "Scan Workflow & Search Models",
      icon: "pi pi-search",
      function: () => ui.openModal({ autoSearch: true }),
    },
    {
      id: "CivitAI.MissingModels.DownloadUrl",
      label: "Download Model from URL (CivitAI / HuggingFace)",
      icon: "pi pi-link",
      function: () => {
        ui.urlOpen = true;
        ui.openModal();
      },
    },
    {
      id: "CivitAI.MissingModels.UploadLora",
      label: "Upload Local LoRA to models/loras/",
      icon: "pi pi-upload",
      function: () => {
        ui.uploadOpen = true;
        ui.uploadFolder = "loras";
        ui.openModal();
      },
    },
  ],
  menuCommands: [
    {
      path: ["Extensions", "CivitAI Missing Models"],
      commands: [
        "CivitAI.MissingModels.Open",
        "CivitAI.MissingModels.ScanAndSearch",
        "CivitAI.MissingModels.DownloadUrl",
        "CivitAI.MissingModels.UploadLora",
      ],
    },
  ],
  keybindings: [
    {
      combo: { key: "m", ctrl: true, shift: true },
      commandId: "CivitAI.MissingModels.Open",
    },
  ],
  settings: [
    {
      id: "CivitAI.MissingModels.ApiKey",
      name: "CivitAI API Key",
      category: ["CivitAI Missing Models", "Authentication", "CivitAI API Key"],
      type: "text",
      defaultValue: "",
      tooltip: "Personal CivitAI API key for downloading gated/NSFW models from civitai.com and civitai.red.",
      onChange: (newVal) => {
        if (typeof newVal === "string" && newVal.trim()) {
          ui.syncNativeSetting({ civitai_api_key: newVal.trim() });
        }
      },
    },
    {
      id: "CivitAI.MissingModels.HfToken",
      name: "HuggingFace Access Token",
      category: ["CivitAI Missing Models", "Authentication", "HuggingFace Token"],
      type: "text",
      defaultValue: "",
      tooltip: "HuggingFace access token (hf_...) for downloading gated or private HuggingFace repositories.",
      onChange: (newVal) => {
        if (typeof newVal === "string" && newVal.trim()) {
          ui.syncNativeSetting({ hf_token: newVal.trim() });
        }
      },
    },
    {
      id: "CivitAI.MissingModels.SearchSource",
      name: "Default Search Provider",
      category: ["CivitAI Missing Models", "Behavior", "Search Provider"],
      type: "combo",
      defaultValue: "both",
      options: [
        { text: "Both (CivitAI + HuggingFace)", value: "both" },
        { text: "CivitAI Only (.com + .red)", value: "civitai" },
        { text: "HuggingFace Only", value: "huggingface" },
      ],
      tooltip: "Default provider queried when searching for missing models.",
      onChange: (newVal) => {
        if (typeof newVal === "string" && newVal) {
          ui.syncNativeSetting({ search_source: newVal });
        }
      },
    },
    {
      id: "CivitAI.MissingModels.AutoScan",
      name: "Auto-scan workflows on load",
      category: ["CivitAI Missing Models", "Behavior", "Auto Scan"],
      type: "boolean",
      defaultValue: true,
      tooltip: "Automatically check for missing models when loading or dropping a workflow.",
      onChange: (newVal) => {
        if (typeof newVal === "boolean") {
          ui.syncNativeSetting({ auto_scan_on_load: newVal });
        }
      },
    },
    {
      id: "CivitAI.MissingModels.Aria2Connections",
      name: "aria2c max connections (-x)",
      category: ["CivitAI Missing Models", "Downloads", "Connections"],
      type: "number",
      defaultValue: 16,
      attrs: { min: 1, max: 16, step: 1 },
      tooltip: "Maximum parallel connections per server used by aria2c.",
      onChange: (newVal) => {
        if (newVal !== undefined && newVal !== null) {
          ui.syncNativeSetting({ aria2c_connections: Number(newVal) });
        }
      },
    },
  ],
  async setup() {
    await ui.init();
  },
});
