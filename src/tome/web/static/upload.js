(() => {
  "use strict";

  const {
    PHASE_LABELS,
    state,
    ui,
    $,
    escapeHtml,
    showToast,
    api,
    openServiceLogModal,
    openSessionLogModal,
    applyState,
  } = window.TomeApp;

  function renderTopbar() {
    const d = state.data;
    $("kb-badge").textContent = `${d.kb_name} · ${d.llm_model || d.llm_profile || "LLM"}`;
    const pill = $("phase-pill");
    pill.textContent = PHASE_LABELS[d.phase] || d.phase;
    pill.className = `phase-pill phase-${d.phase}`;
    $("phase-msg").textContent = d.phase_message || "";

    const errBanner = $("error-banner");
    if (d.phase_error) {
      errBanner.textContent = d.phase_error;
      errBanner.classList.remove("hidden");
    } else {
      errBanner.classList.add("hidden");
    }

    const ocrSel = $("ocr-backend-select");
    if (ocrSel.value !== d.ocr_backend) ocrSel.value = d.ocr_backend;
    ocrSel.disabled = d.phase === "ocr_running" || d.phase === "switching_to_ocr";

    // Clickable service pills (open live log modal)
    const svcWrap = $("service-pills");
    const svcs = d.services || {};
    svcWrap.innerHTML = Object.keys(svcs)
      .map((name) => {
        const s = svcs[name];
        const activeMark = d.active_solver_service === name ? " ★" : "";
        return `<button class="svc-pill" data-open-log="${escapeHtml(name)}" title="点击查看 ${escapeHtml(name)} 实时日志 (${escapeHtml(s.state)})">
          <span class="svc-dot ${escapeHtml(s.state)}"></span>${escapeHtml(name)}${activeMark}
        </button>`;
      })
      .join("");

    const btnSolver = $("btn-switch-solver");
    const btnOcr = $("btn-switch-ocr");
    btnSolver.disabled =
      d.phase === "solving" || d.phase === "switching_to_solver" || d.phase === "ocr_running";
    btnSolver.textContent = d.solver_ready ? "推理已就绪" : "启动推理";

    const hasPendingExtra = d.counts.images_uploaded > 0 || d.counts.images_error > 0;
    if (d.phase === "solving" && hasPendingExtra) {
      btnOcr.classList.remove("hidden");
    } else {
      btnOcr.classList.add("hidden");
    }
  }

  let isUploading = false;

  function renderUploadSection() {
    const d = state.data;
    const c = d.counts;
    const summary =
      c.images_total === 0
        ? "尚未上传文件（支持图片 / PDF 多选、拖拽或 Ctrl+V 粘贴截图）"
        : `共 ${c.images_total} 页 | 待处理 ${c.images_uploaded} | 处理中/排队 ${c.images_pending_ocr} | 完成 ${c.images_done}${c.images_error ? ` | 失败 ${c.images_error}` : ""}`;
    $("upload-summary").textContent = summary;

    const btnStart = $("btn-start-ocr");
    const runnable = c.images_uploaded + c.images_error;
    btnStart.disabled =
      runnable === 0 || d.phase === "switching_to_solver" || d.phase === "switching_to_ocr";
    btnStart.textContent = runnable > 0 ? `开始批量解析 / OCR (${runnable})` : "开始批量解析 / OCR";

    $("upload-body").classList.toggle("hidden", state.uploadCollapsed);
    $("btn-toggle-upload").textContent = state.uploadCollapsed ? "展开上传区" : "收起上传区";

    const strip = $("thumb-strip");
    strip.innerHTML = d.images
      .map((im, idx) => {
        let stText = "失败";
        if (im.status === "uploaded") {
          if (im.source_kind === "pdf_page" && im.pdf_has_text === true) {
            stText = "PDF解析";
          } else if (im.source_kind === "pdf_page" && im.pdf_has_text === false) {
            stText = "PDF→OCR";
          } else {
            stText = "待扫";
          }
        } else if (im.status === "queued_ocr") {
          stText = "排队";
        } else if (im.status === "ocr_running") {
          stText = "处理中";
        } else if (im.status === "done") {
          stText = im.backend === "pdf_text" ? "已解析" : "完成";
        }
        return `<div class="thumb-card ${escapeHtml(im.status)}" draggable="true" data-img-id="${escapeHtml(im.id)}" title="${escapeHtml(im.filename)}${im.error ? "\n错误: " + im.error : ""}">
          <img src="/api/files/${encodeURIComponent(im.id)}?v=${im.revision || 0}" alt="${escapeHtml(im.filename)}" />
          <button class="thumb-del" data-del-img="${escapeHtml(im.id)}" title="删除">×</button>
          <div class="thumb-meta">
            <span class="thumb-name">#${idx + 1} ${escapeHtml(im.filename)}</span>
            <span>${stText}</span>
          </div>
        </div>`;
      })
      .join("");
  }

  let pendingPwResolver = null;

  function promptPdfPassword(filename, wrongPassword) {
    return new Promise((resolve) => {
      const modal = $("pdf-password-modal");
      const input = $("pdf-password-input");
      const desc = $("pdf-pw-desc");
      const errEl = $("pdf-pw-error");
      if (!modal || !input) {
        resolve(null);
        return;
      }
      pendingPwResolver = resolve;
      const label = filename ? `「${filename}」` : "该 PDF 文件";
      if (desc) {
        desc.textContent = `请输入 ${label} 的打开密码，解密后的页面仅保存在本次本地会话中（不保存密码）。`;
      }
      if (errEl) {
        if (wrongPassword) {
          errEl.textContent = "密码错误，请重新输入。";
          errEl.classList.remove("hidden");
        } else {
          errEl.textContent = "";
          errEl.classList.add("hidden");
        }
      }
      input.value = "";
      modal.classList.remove("hidden");
      setTimeout(() => input.focus(), 0);
    });
  }

  function finishPdfPasswordPrompt(value) {
    const modal = $("pdf-password-modal");
    const input = $("pdf-password-input");
    if (modal) modal.classList.add("hidden");
    if (input) input.value = "";
    const fn = pendingPwResolver;
    pendingPwResolver = null;
    if (fn) fn(value);
  }

  async function uploadFiles(fileList) {
    if (isUploading) return;
    const files = Array.from(fileList || []).filter((f) => f && f.size > 0);
    if (!files.length) return;
    const pickBtn = $("btn-pick-files");
    const hasPdf = files.some(
      (f) => f.type === "application/pdf" || (f.name && f.name.toLowerCase().endsWith(".pdf"))
    );
    const passwordsMap = {};
    isUploading = true;
    if (pickBtn) pickBtn.disabled = true;
    if (hasPdf) {
      showToast("正在上传并展开 PDF 页面...");
    }
    try {
      while (true) {
        const fd = new FormData();
        files.forEach((f) =>
          fd.append("files", f, f.name || (f.type === "application/pdf" ? "paste.pdf" : "paste.png"))
        );
        if (Object.keys(passwordsMap).length > 0) {
          fd.append("passwords", JSON.stringify(passwordsMap));
        }
        try {
          const resp = await api("POST", "/api/files", fd);
          state.uploadCollapsed = false;
          applyState(resp.state);
          const pageCount = (resp.added && resp.added.length) || files.length;
          showToast(
            pageCount !== files.length
              ? `已添加 ${pageCount} 页（来自 ${files.length} 个文件），可调整顺序后开始解析 / OCR`
              : `已添加 ${pageCount} 个文件，可调整顺序后开始解析 / OCR`
          );
          break;
        } catch (err) {
          if (err && err.code === "pdf_password_required") {
            const fname = (err.data && err.data.filename) || "";
            const wrong = Boolean(err.data && err.data.wrong_password);
            const pw = await promptPdfPassword(fname, wrong);
            if (pw === null) {
              showToast("已取消上传加密 PDF");
              break;
            }
            const targetKey =
              fname ||
              (files.find(
                (f) =>
                  f.type === "application/pdf" || (f.name && f.name.toLowerCase().endsWith(".pdf"))
              ) || {}).name ||
              "paste.pdf";
            passwordsMap[targetKey] = pw;
            showToast("正在校验密码并展开 PDF 页面...");
            continue;
          }
          showToast(`上传失败: ${err.message}`);
          break;
        }
      }
    } finally {
      isUploading = false;
      if (pickBtn) pickBtn.disabled = false;
    }
  }

  function wireUploadEvents() {
    $("btn-pick-files").addEventListener("click", () => $("file-input").click());
    $("file-input").addEventListener("change", (e) => {
      uploadFiles(e.target.files);
      e.target.value = "";
    });

    const pwForm = $("pdf-password-form");
    if (pwForm) {
      pwForm.addEventListener("submit", (e) => {
        e.preventDefault();
        const input = $("pdf-password-input");
        const val = input ? input.value : "";
        if (!val) return;
        finishPdfPasswordPrompt(val);
      });
    }
    if ($("btn-pdf-pw-close")) {
      $("btn-pdf-pw-close").addEventListener("click", () => finishPdfPasswordPrompt(null));
    }
    if ($("btn-pdf-pw-cancel")) {
      $("btn-pdf-pw-cancel").addEventListener("click", () => finishPdfPasswordPrompt(null));
    }
    if ($("pdf-password-modal")) {
      $("pdf-password-modal").addEventListener("click", (e) => {
        if (e.target === $("pdf-password-modal")) finishPdfPasswordPrompt(null);
      });
    }
    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && pendingPwResolver) {
        finishPdfPasswordPrompt(null);
      }
    });

    const dz = $("drop-zone");
    ["dragenter", "dragover"].forEach((ev) =>
      dz.addEventListener(ev, (e) => {
        e.preventDefault();
        dz.classList.add("dragover");
      })
    );
    ["dragleave", "drop"].forEach((ev) =>
      dz.addEventListener(ev, (e) => {
        e.preventDefault();
        dz.classList.remove("dragover");
      })
    );
    dz.addEventListener("drop", (e) => {
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) {
        uploadFiles(e.dataTransfer.files);
      }
    });

    window.addEventListener("paste", (e) => {
      const items = (e.clipboardData && e.clipboardData.items) || [];
      const imgs = [];
      for (const item of items) {
        if (item.kind === "file" && (item.type.startsWith("image/") || item.type === "application/pdf")) {
          const f = item.getAsFile();
          if (f) imgs.push(f);
        }
      }
      if (imgs.length) {
        e.preventDefault();
        uploadFiles(imgs);
      }
    });

    $("btn-toggle-upload").addEventListener("click", () => {
      state.uploadCollapsed = !state.uploadCollapsed;
      renderUploadSection();
    });

    $("btn-start-ocr").addEventListener("click", async () => {
      try {
        const resp = await api("POST", "/api/ocr/start", {});
        applyState(resp.state);
        showToast("批量解析 / OCR 已启动");
      } catch (err) {
        showToast(err.message);
      }
    });

    $("ocr-backend-select").addEventListener("change", async (e) => {
      try {
        const resp = await api("POST", "/api/ocr/backend", { backend: e.target.value });
        applyState(resp.state);
        showToast(`OCR 引擎已切换为 ${e.target.value.toUpperCase()}`);
      } catch (err) {
        showToast(err.message);
        renderTopbar();
      }
    });

    $("service-pills").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-open-log]");
      if (btn) openServiceLogModal(btn.dataset.openLog);
    });

    const btnEventLog = $("btn-open-event-log");
    if (btnEventLog) {
      btnEventLog.addEventListener("click", () => openSessionLogModal());
    }

    $("btn-log-close").addEventListener("click", () => $("log-modal").classList.add("hidden"));
    $("btn-log-refresh").addEventListener("click", () => {
      if (state.logModalMode === "events") {
        openSessionLogModal();
      } else if (state.logModalService) {
        openServiceLogModal(state.logModalService);
      }
    });
    $("log-modal").addEventListener("click", (e) => {
      if (e.target === $("log-modal")) $("log-modal").classList.add("hidden");
    });

    $("btn-crop-preview-close").addEventListener("click", () =>
      $("crop-preview-modal").classList.add("hidden")
    );
    $("crop-preview-modal").addEventListener("click", (e) => {
      if (e.target === $("crop-preview-modal")) $("crop-preview-modal").classList.add("hidden");
    });

    $("btn-switch-solver").addEventListener("click", async () => {
      try {
        const resp = await api("POST", "/api/phase/switch-solver");
        applyState(resp.state);
        showToast("正在启动/预热推理后端...");
      } catch (err) {
        showToast(err.message);
      }
    });

    $("btn-switch-ocr").addEventListener("click", async () => {
      try {
        const resp = await api("POST", "/api/phase/switch-ocr");
        applyState(resp.state);
        showToast("已请求切回 OCR 补扫");
      } catch (err) {
        showToast(err.message);
      }
    });

    // Thumbnail drag-to-reorder, click-to-preview, and delete.
    const thumbStrip = $("thumb-strip");
    thumbStrip.addEventListener("click", async (e) => {
      const del = e.target.closest("[data-del-img]");
      if (del) {
        e.stopPropagation();
        try {
          const resp = await api("DELETE", `/api/files/${encodeURIComponent(del.dataset.delImg)}`);
          applyState(resp.state);
        } catch (err) {
          showToast(err.message);
        }
        return;
      }
      const card = e.target.closest("[data-img-id]");
      if (card) {
        state.selectedImageId = card.dataset.imgId;
        state.cropBbox = null;
        state.inspectorTab = "image";
        if (ui.renderInspector) ui.renderInspector();
      }
    });

    thumbStrip.addEventListener("dragstart", (e) => {
      const card = e.target.closest("[data-img-id]");
      if (!card) return;
      state.dragImageId = card.dataset.imgId;
      card.classList.add("dragging");
    });
    thumbStrip.addEventListener("dragend", (e) => {
      const card = e.target.closest("[data-img-id]");
      if (card) card.classList.remove("dragging");
      state.dragImageId = null;
    });
    thumbStrip.addEventListener("dragover", (e) => {
      if (state.dragImageId) e.preventDefault();
    });
    thumbStrip.addEventListener("drop", async (e) => {
      const target = e.target.closest("[data-img-id]");
      if (!target || !state.dragImageId || target.dataset.imgId === state.dragImageId) return;
      e.preventDefault();
      const ids = state.data.images.map((im) => im.id);
      const fromIdx = ids.indexOf(state.dragImageId);
      const toIdx = ids.indexOf(target.dataset.imgId);
      if (fromIdx < 0 || toIdx < 0) return;
      ids.splice(fromIdx, 1);
      ids.splice(toIdx, 0, state.dragImageId);
      try {
        const resp = await api("PUT", "/api/files/order", { ordered_ids: ids });
        applyState(resp.state);
      } catch (err) {
        showToast(err.message);
      }
    });
  }

  ui.renderTopbar = renderTopbar;
  ui.renderUploadSection = renderUploadSection;
  ui.uploadFiles = uploadFiles;
  ui.wireUploadEvents = wireUploadEvents;
})();
