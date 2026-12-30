(() => {
  "use strict";

  const PHASE_LABELS = {
    idle: "待命",
    ocr_running: "批量解析 / OCR 中",
    switching_to_solver: "切换预热推理后端",
    solving: "逐题推理中",
    switching_to_ocr: "切回 OCR 中",
    error: "异常",
  };

  const STATUS_LABELS = {
    draft: "待核对",
    queued: "已入队",
    solving: "推理中",
    done: "已完成",
    error: "失败",
  };

  const state = {
    data: null,
    selectedItemId: null,
    selectedImageId: null,
    selectedTarget: null, // { kind: "context"|"question", id: string }
    inspectorTab: "answer",
    imageZoom: "fit",
    filter: "all",
    stripRiskOnly: false,
    uploadCollapsed: false,
    autoFollow: true,
    answerRawMode: false,
    dirtyContexts: new Map(), // context_id -> { title, content }
    contextSaveStates: new Map(), // context_id -> { phase, message }
    dirtyItems: new Map(), // item_id -> { label, text }
    itemSaveStates: new Map(), // item_id -> { phase, message }
    manualLabelItems: new Set(), // item_ids whose label was edited directly
    dragImageId: null,
    // Interactive region cropper state
    cropMode: false,
    cropBbox: null, // [x, y, w, h] normalized 0..1 for current selectedImageId
    cropImageId: null,
    cropBusy: false,
    cropDragging: false,
    cropAnchor: null, // { x, y }
    // Service / session log modal
    logModalService: null,
    logModalMode: "service", // "service" | "events"
  };

  const ui = {};
  const itemRevisions = new Map();
  const itemSaveTimers = new Map();
  const itemSaveRuns = new Map();
  const itemSavedTimers = new Map();
  const ITEM_AUTOSAVE_DELAY_MS = 800;
  const ITEM_SAVED_DISPLAY_MS = 1500;

  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showToast(msg, opts) {
    const el = $("toast");
    el.innerHTML = "";
    const span = document.createElement("span");
    span.textContent = msg;
    el.appendChild(span);
    if (opts && opts.actionLabel && typeof opts.onAction === "function") {
      const btn = document.createElement("button");
      btn.className = "toast-action";
      btn.textContent = opts.actionLabel;
      btn.addEventListener("click", async () => {
        el.classList.add("hidden");
        await opts.onAction();
      });
      el.appendChild(btn);
    }
    el.classList.remove("hidden");
    clearTimeout(showToast._timer);
    const ms = (opts && opts.durationMs) || (opts && opts.actionLabel ? 6500 : 2800);
    showToast._timer = setTimeout(() => el.classList.add("hidden"), ms);
  }

  async function api(method, path, body) {
    const opts = { method, headers: {} };
    if (body instanceof FormData) {
      opts.body = body;
    } else if (body !== undefined) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
    const resp = await fetch(path, opts);
    const text = await resp.text();
    let json = null;
    try {
      json = text ? JSON.parse(text) : null;
    } catch (_) {
      json = null;
    }
    if (!resp.ok) {
      const rawDetail = json && json.detail;
      const msg =
        typeof rawDetail === "string"
          ? rawDetail
          : (rawDetail && typeof rawDetail === "object" && rawDetail.message) ||
            text ||
            `HTTP ${resp.status}`;
      const err = new Error(msg);
      err.status = resp.status;
      if (rawDetail && typeof rawDetail === "object") {
        err.code = rawDetail.code || "";
        err.data = rawDetail;
      }
      throw err;
    }
    return json;
  }

  function clearItemSaveTimer(itemId) {
    clearTimeout(itemSaveTimers.get(itemId));
    itemSaveTimers.delete(itemId);
  }

  function clearItemSavedTimer(itemId) {
    clearTimeout(itemSavedTimers.get(itemId));
    itemSavedTimers.delete(itemId);
  }

  function setItemSaveState(itemId, phase, message = "") {
    state.itemSaveStates.set(itemId, { phase, message });
    if (ui.renderItemSaveState) ui.renderItemSaveState(itemId);
  }

  function reportItemAutoSaveError(itemId, err) {
    showToast(`${itemId} 自动保存失败: ${err.message}`, {
      actionLabel: "重试",
      onAction: async () => {
        try {
          await saveDirtyItemIfNeeded(itemId);
        } catch (retryErr) {
          reportItemAutoSaveError(itemId, retryErr);
        }
      },
    });
  }

  function updateDirtyItem(itemId, changes) {
    const base = state.data.items[itemId];
    const prev = state.dirtyItems.get(itemId) || { label: base.label, text: base.text };
    state.dirtyItems.set(itemId, {
      label: changes.label !== undefined ? changes.label : prev.label,
      text: changes.text !== undefined ? changes.text : prev.text,
    });
    itemRevisions.set(itemId, (itemRevisions.get(itemId) || 0) + 1);
    clearItemSavedTimer(itemId);
    clearItemSaveTimer(itemId);
    setItemSaveState(itemId, itemSaveRuns.has(itemId) ? "saving" : "pending");
    if (itemSaveRuns.has(itemId)) return;
    itemSaveTimers.set(
      itemId,
      setTimeout(() => {
        itemSaveTimers.delete(itemId);
        saveDirtyItemIfNeeded(itemId).catch((err) => reportItemAutoSaveError(itemId, err));
      }, ITEM_AUTOSAVE_DELAY_MS)
    );
  }

  async function drainDirtyItem(itemId) {
    while (state.dirtyItems.has(itemId)) {
      clearItemSaveTimer(itemId);
      const revision = itemRevisions.get(itemId) || 0;
      const dirty = state.dirtyItems.get(itemId);
      const snapshot = { label: dirty.label, text: dirty.text };
      setItemSaveState(itemId, "saving");

      let resp;
      try {
        resp = await api("PATCH", `/api/items/${encodeURIComponent(itemId)}`, snapshot);
      } catch (err) {
        setItemSaveState(itemId, "error", err.message);
        throw err;
      }

      const base = state.data && state.data.items[itemId];
      if (base && resp && resp.item) {
        base.label = resp.item.label;
        base.text = resp.item.text;
        base.parse_warnings = resp.item.parse_warnings || [];
      }
      if ((itemRevisions.get(itemId) || 0) !== revision) continue;

      state.dirtyItems.delete(itemId);
      setItemSaveState(itemId, "saved");
      clearItemSavedTimer(itemId);
      itemSavedTimers.set(
        itemId,
        setTimeout(() => {
          itemSavedTimers.delete(itemId);
          const current = state.itemSaveStates.get(itemId);
          if (current && current.phase === "saved" && !state.dirtyItems.has(itemId)) {
            state.itemSaveStates.delete(itemId);
            if (ui.renderItemSaveState) ui.renderItemSaveState(itemId);
          }
        }, ITEM_SAVED_DISPLAY_MS)
      );
      return resp;
    }
  }

  function saveDirtyItemIfNeeded(itemId) {
    clearItemSaveTimer(itemId);
    const existing = itemSaveRuns.get(itemId);
    if (existing) return existing;
    if (!state.dirtyItems.has(itemId)) return Promise.resolve();

    const run = drainDirtyItem(itemId).finally(() => {
      if (itemSaveRuns.get(itemId) === run) itemSaveRuns.delete(itemId);
    });
    itemSaveRuns.set(itemId, run);
    return run;
  }

  const _Q_LABEL_RE =
    /^\s*(?:第\s*(\d+(?:\.\d+)?)\s*题|([A-Za-z]?\d+(?:\.\d+)?)\s*[.、．:：)）]|[（(\[【]\s*(\d+(?:\.\d+)?)\s*[）)\]】])/;
  const _SECTION_BREAK_RE =
    /^\s*(?:[一二三四五六七八九十]+[、.．]\s*\S|第[一二三四五六七八九十\d]+[大部节章]\s*|(?:Part|Section)\s+[A-Z0-9IVX]+(?:[.:：\s]|$)|#{2,3}\s+\S)/i;

  function extractLeadingQuestionLabel(text) {
    const nonEmpty = String(text || "")
      .split(/\r?\n/)
      .map((ln) => ln.trim())
      .filter(Boolean);
    if (!nonEmpty.length) return "";
    const m1 = nonEmpty[0].match(_Q_LABEL_RE);
    if (m1) return (m1[1] || m1[2] || m1[3] || "").trim();
    if (nonEmpty.length >= 2 && _SECTION_BREAK_RE.test(nonEmpty[0])) {
      const m2 = nonEmpty[1].match(_Q_LABEL_RE);
      if (m2) return (m2[1] || m2[2] || m2[3] || "").trim();
    }
    return "";
  }

  function setContextSaveState(ctxId, phase, message = "") {
    if (!phase || phase === "clean") {
      state.contextSaveStates.delete(ctxId);
    } else {
      state.contextSaveStates.set(ctxId, { phase, message });
    }
    if (ui.renderContextSaveState) ui.renderContextSaveState(ctxId);
  }

  async function saveDirtyContextIfNeeded(ctxId) {
    const dirty = state.dirtyContexts.get(ctxId);
    if (!dirty) return;
    setContextSaveState(ctxId, "saving");
    try {
      await api("PATCH", `/api/contexts/${encodeURIComponent(ctxId)}`, {
        title: dirty.title,
        content: dirty.content,
      });
      state.dirtyContexts.delete(ctxId);
      setContextSaveState(ctxId, "clean");
    } catch (err) {
      setContextSaveState(ctxId, "error", err.message);
      throw err;
    }
  }

  async function saveDirtyContext(ctxId) {
    const dirty = state.dirtyContexts.get(ctxId);
    const ctx = state.data.contexts[ctxId];
    const payload = dirty
      ? { title: dirty.title, content: dirty.content }
      : { title: ctx.title, content: ctx.content };
    setContextSaveState(ctxId, "saving");
    try {
      const resp = await api("PATCH", `/api/contexts/${encodeURIComponent(ctxId)}`, payload);
      state.dirtyContexts.delete(ctxId);
      setContextSaveState(ctxId, "saved");
      applyState(resp.state);
      showToast(`已保存共享材料 ${ctxId}`);
      setTimeout(() => {
        const cur = state.contextSaveStates.get(ctxId);
        if (cur && cur.phase === "saved" && !state.dirtyContexts.has(ctxId)) {
          setContextSaveState(ctxId, "clean");
        }
      }, ITEM_SAVED_DISPLAY_MS);
    } catch (err) {
      setContextSaveState(ctxId, "error", err.message);
      throw err;
    }
  }

  async function openServiceLogModal(svcName) {
    state.logModalMode = "service";
    state.logModalService = svcName;
    $("log-modal-title").textContent = `服务日志 · ${svcName}`;
    $("log-modal-body").textContent = "加载中...";
    $("log-modal").classList.remove("hidden");
    try {
      const resp = await api("GET", `/api/services/${encodeURIComponent(svcName)}/logs?lines=120`);
      $("log-modal-body").textContent = resp.log || "（暂无日志输出，服务尚未启动过）";
      $("log-modal-body").scrollTop = $("log-modal-body").scrollHeight;
    } catch (err) {
      $("log-modal-body").textContent = `读取日志失败: ${err.message}`;
    }
  }

  async function openSessionLogModal() {
    state.logModalMode = "events";
    state.logModalService = null;
    $("log-modal-title").textContent = "会话事件日志 · events.jsonl";
    $("log-modal-body").textContent = "加载中...";
    $("log-modal").classList.remove("hidden");
    try {
      const resp = await api("GET", "/api/logs/events?lines=200");
      $("log-modal-body").textContent = resp.log || "（暂无事件日志）";
      $("log-modal-body").scrollTop = $("log-modal-body").scrollHeight;
    } catch (err) {
      $("log-modal-body").textContent = `读取会话日志失败: ${err.message}`;
    }
  }

  function renderAll() {
    if (!state.data) return;
    if (ui.renderTopbar) ui.renderTopbar();
    if (ui.renderAnswerStrip) ui.renderAnswerStrip();
    if (ui.renderUploadSection) ui.renderUploadSection();
    if (ui.renderStream) ui.renderStream();
    if (ui.renderInspector) ui.renderInspector();
  }

  function applyState(nextData) {
    const prevPhase = state.data ? state.data.phase : null;
    state.data = nextData;

    if (prevPhase === "idle" && nextData.phase === "ocr_running" && !state.uploadCollapsed) {
      state.uploadCollapsed = true;
    }

    if (state.autoFollow && nextData.solving_item_id) {
      state.selectedItemId = nextData.solving_item_id;
    } else if (state.selectedItemId && !nextData.items[state.selectedItemId]) {
      state.selectedItemId = null;
    }

    if (state.selectedTarget) {
      const { kind, id } = state.selectedTarget;
      const exists = kind === "context" ? Boolean(nextData.contexts[id]) : Boolean(nextData.items[id]);
      if (!exists) state.selectedTarget = null;
    }
    if (!state.selectedTarget && nextData.stream_order.length > 0) {
      const first = nextData.stream_order[0];
      state.selectedTarget = { kind: first.kind, id: first.id };
    }

    if (!state.selectedImageId && nextData.images.length > 0) {
      state.selectedImageId = nextData.images[0].id;
    } else if (
      state.selectedImageId &&
      !nextData.images.some((im) => im.id === state.selectedImageId)
    ) {
      state.selectedImageId = nextData.images.length > 0 ? nextData.images[0].id : null;
    }

    if (state.cropImageId && state.cropImageId !== state.selectedImageId) {
      state.cropBbox = null;
      state.cropImageId = state.selectedImageId;
    }

    renderAll();
  }

  window.TomeApp = {
    PHASE_LABELS,
    STATUS_LABELS,
    state,
    ui,
    $,
    escapeHtml,
    showToast,
    api,
    extractLeadingQuestionLabel,
    setContextSaveState,
    updateDirtyItem,
    saveDirtyItemIfNeeded,
    saveDirtyContextIfNeeded,
    saveDirtyContext,
    openServiceLogModal,
    openSessionLogModal,
    applyState,
    renderAll,
  };
})();
