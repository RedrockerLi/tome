(() => {
  "use strict";

  const {
    state,
    ui,
    $,
    escapeHtml,
    showToast,
    api,
    saveDirtyItemIfNeeded,
    saveDirtyContext,
    applyState,
  } = window.TomeApp;

  function renderCropDock() {
    const d = state.data;
    const dock = $("crop-dock");
    const btnMode = $("btn-crop-mode");
    btnMode.classList.toggle("btn-crop-active", state.cropMode);
    btnMode.textContent = state.cropMode ? "✂ 退出框选" : "✂ 框选区域";

    const showDock = state.cropMode || Boolean(state.cropBbox);
    dock.classList.toggle("hidden", !showDock);
    if (!showDock || !d) return;

    const sel = $("crop-target-select");
    const opts = [];
    for (const e of d.stream_order) {
      if (e.kind === "context" && d.contexts[e.id]) {
        const c = d.contexts[e.id];
        opts.push({
          val: `context:${c.id}`,
          label: `共享材料 ${c.id} · ${c.title.slice(0, 26)}`,
        });
      } else if (e.kind === "question" && d.items[e.id]) {
        const it = d.items[e.id];
        opts.push({
          val: `question:${it.id}`,
          label: `题目 ${it.id}${it.label ? ` (第${it.label}题)` : ""}`,
        });
      }
    }
    const curVal = state.selectedTarget
      ? `${state.selectedTarget.kind}:${state.selectedTarget.id}`
      : "";
    sel.innerHTML = opts.length
      ? opts
          .map(
            (o) =>
              `<option value="${escapeHtml(o.val)}" ${o.val === curVal ? "selected" : ""}>${escapeHtml(o.label)}</option>`
          )
          .join("")
      : '<option value="">（尚无卡片，可点「+ 框选新建图示材料」）</option>';

    const hasBox = Boolean(state.cropBbox && state.cropBbox[2] >= 0.01 && state.cropBbox[3] >= 0.01);
    const hasTarget = Boolean(state.selectedTarget && opts.length > 0);
    const busy = state.cropBusy;

    $("btn-crop-attach").disabled = !hasBox || !hasTarget || busy;
    $("btn-crop-vlm-replace").disabled = !hasBox || !hasTarget || busy;
    $("btn-crop-vlm-append").disabled = !hasBox || !hasTarget || busy;
    $("btn-crop-new-ctx").disabled = !hasBox || busy;
    $("btn-crop-clear").disabled = !hasBox || busy;
    $("crop-busy-bar").classList.toggle("hidden", !busy);

    const coordEl = $("crop-coords-label");
    if (hasBox) {
      const [x, y, w, h] = state.cropBbox;
      coordEl.textContent = `已选区域: x=${Math.round(x * 100)}% y=${Math.round(y * 100)}% · 宽 ${Math.round(w * 100)}% × 高 ${Math.round(h * 100)}%`;
    } else {
      coordEl.textContent = "在下方图片上按住鼠标左键拖拽画框";
    }
  }

  function updateCropBoxOverlay() {
    const boxEl = document.getElementById("crop-box");
    if (!boxEl) return;
    if (!state.cropBbox || state.cropBbox[2] < 0.005 || state.cropBbox[3] < 0.005) {
      boxEl.classList.add("hidden");
      return;
    }
    const [x, y, w, h] = state.cropBbox;
    boxEl.classList.remove("hidden");
    boxEl.style.left = `${x * 100}%`;
    boxEl.style.top = `${y * 100}%`;
    boxEl.style.width = `${w * 100}%`;
    boxEl.style.height = `${h * 100}%`;
    const tag = boxEl.querySelector(".crop-box-tag");
    if (tag) {
      tag.textContent = `${Math.round(w * 100)}% × ${Math.round(h * 100)}%`;
    }
  }

  function wireCropOverlay() {
    const overlay = document.getElementById("crop-overlay");
    if (!overlay) return;

    function normPoint(ev) {
      const rect = overlay.getBoundingClientRect();
      if (!rect.width || !rect.height) return { x: 0, y: 0 };
      const x = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
      const y = Math.max(0, Math.min(1, (ev.clientY - rect.top) / rect.height));
      return { x, y };
    }

    overlay.addEventListener("pointerdown", (e) => {
      if (!state.cropMode || e.button !== 0) return;
      e.preventDefault();
      overlay.setPointerCapture(e.pointerId);
      const pt = normPoint(e);
      state.cropDragging = true;
      state.cropAnchor = pt;
      state.cropImageId = state.selectedImageId;
      state.cropBbox = [pt.x, pt.y, 0, 0];
      updateCropBoxOverlay();
      renderCropDock();
    });

    overlay.addEventListener("pointermove", (e) => {
      if (!state.cropDragging || !state.cropAnchor) return;
      e.preventDefault();
      const pt = normPoint(e);
      const x0 = Math.min(state.cropAnchor.x, pt.x);
      const y0 = Math.min(state.cropAnchor.y, pt.y);
      const w = Math.abs(pt.x - state.cropAnchor.x);
      const h = Math.abs(pt.y - state.cropAnchor.y);
      state.cropBbox = [x0, y0, w, h];
      updateCropBoxOverlay();
      const coordEl = $("crop-coords-label");
      if (coordEl) {
        coordEl.textContent = `框选中: x=${Math.round(x0 * 100)}% y=${Math.round(y0 * 100)}% · 宽 ${Math.round(w * 100)}% × 高 ${Math.round(h * 100)}%`;
      }
    });

    const finishDrag = (e) => {
      if (!state.cropDragging) return;
      state.cropDragging = false;
      state.cropAnchor = null;
      try {
        overlay.releasePointerCapture(e.pointerId);
      } catch (_) {}
      if (state.cropBbox && (state.cropBbox[2] < 0.015 || state.cropBbox[3] < 0.015)) {
        state.cropBbox = null;
      }
      updateCropBoxOverlay();
      renderCropDock();
    };
    overlay.addEventListener("pointerup", finishDrag);
    overlay.addEventListener("pointercancel", finishDrag);
  }

  function renderImageViewer() {
    const d = state.data;
    const body = $("image-viewer-body");
    renderCropDock();

    if (!d || !state.selectedImageId) {
      $("img-viewer-title").textContent = "未选择图片";
      body.innerHTML =
        '<div class="empty-state">点击任意卡片上的「原图」/「✂ 框选附图」或缩略图即可在此对照与框选。</div>';
      return;
    }
    const idx = d.images.findIndex((im) => im.id === state.selectedImageId);
    if (idx < 0) {
      body.innerHTML = '<div class="empty-state">图片不存在。</div>';
      return;
    }
    const im = d.images[idx];
    const rev = im.revision || 0;
    const isBusy = im.status === "queued_ocr" || im.status === "ocr_running";
    const isSwitching = d.phase === "switching_to_solver" || d.phase === "switching_to_ocr";
    $("img-viewer-title").textContent = `#${idx + 1}/${d.images.length} · ${im.filename}`;
    $("btn-img-prev").disabled = idx <= 0;
    $("btn-img-next").disabled = idx >= d.images.length - 1;

    const badge = $("img-viewer-badge");
    if (badge) {
      let badgeText = "";
      let badgeClass = "badge badge-neutral";
      if (im.status === "queued_ocr") {
        badgeText = "排队中";
        badgeClass = "badge badge-info";
      } else if (im.status === "ocr_running") {
        badgeText = "识别中…";
        badgeClass = "badge badge-info";
      } else if (im.status === "error") {
        badgeText = "识别失败";
        badgeClass = "badge badge-danger";
      } else if (im.backend === "pdf_text") {
        badgeText = "PDF文本";
        badgeClass = "badge badge-success";
      } else if (im.backend === "vlm") {
        badgeText = "VLM";
        badgeClass = "badge badge-success";
      } else if (im.backend === "cpu") {
        badgeText = "CPU";
        badgeClass = "badge badge-success";
      } else if (im.status === "uploaded") {
        badgeText = "待扫";
      }
      badge.className = badgeText ? badgeClass : "hidden";
      badge.textContent = badgeText;
    }

    const wantSrc = `/api/files/${encodeURIComponent(im.id)}?v=${rev}`;
    const openRaw = $("btn-img-open-raw");
    if (openRaw) openRaw.href = wantSrc;

    ["btn-img-rot-ccw", "btn-img-rot-cw", "btn-img-rot-180"].forEach((id) => {
      const el = $(id);
      if (el) el.disabled = isBusy;
    });
    ["btn-img-reocr", "btn-img-reocr-vlm"].forEach((id) => {
      const el = $(id);
      if (el) el.disabled = isBusy || isSwitching;
    });

    const existingImg = document.getElementById("viewer-img");
    const stageEl = document.getElementById("crop-stage");
    if (
      existingImg &&
      existingImg.dataset.imgId === im.id &&
      existingImg.dataset.imgRev === String(rev) &&
      stageEl
    ) {
      // Update zoom & crop mode in-place without flashing or breaking pointer drag.
      stageEl.classList.toggle("crop-mode", state.cropMode);
      if (state.imageZoom === "fit") {
        existingImg.className = "zoom-fit";
        existingImg.style.width = "";
        existingImg.style.maxWidth = "";
      } else {
        existingImg.className = "";
        existingImg.style.width = `${state.imageZoom}%`;
        existingImg.style.maxWidth = "none";
      }
      updateCropBoxOverlay();
      return;
    }

    const zoomAttr =
      state.imageZoom === "fit"
        ? 'class="zoom-fit"'
        : `style="width: ${state.imageZoom}%; max-width: none;"`;
    body.innerHTML = `
      <div id="crop-stage" class="crop-stage ${state.cropMode ? "crop-mode" : ""}">
        <img id="viewer-img" data-img-id="${escapeHtml(im.id)}" data-img-rev="${rev}" src="${wantSrc}" alt="${escapeHtml(im.filename)}" draggable="false" ${zoomAttr} />
        <div id="crop-overlay" class="crop-overlay">
          <div id="crop-box" class="crop-box hidden"><span class="crop-box-tag"></span></div>
        </div>
      </div>
    `;
    wireCropOverlay();
    updateCropBoxOverlay();
  }

  async function runCropVlmOcr(mode) {
    if (!state.cropBbox || !state.selectedImageId || !state.selectedTarget) return;
    const { kind, id } = state.selectedTarget;
    const attachAlso = Boolean($("chk-crop-attach-also").checked);
    state.cropBusy = true;
    renderCropDock();
    try {
      if (kind === "question") await saveDirtyItemIfNeeded(id);
      if (kind === "context" && state.dirtyContexts.has(id)) await saveDirtyContext(id);
      const resp = await api("POST", "/api/crops/ocr", {
        source_image_id: state.selectedImageId,
        bbox: state.cropBbox,
        target_kind: kind,
        target_id: id,
        mode,
        attach_crop: attachAlso,
      });
      state.cropBbox = null;
      applyState(resp.state);
      showToast(`VLM 精识完成，已${mode === "append" ? "追加" : "写入"} ${id}${attachAlso ? " 并保留附图" : ""}`);
    } catch (err) {
      showToast(`VLM 精识失败: ${err.message}`, { durationMs: 5000 });
    } finally {
      state.cropBusy = false;
      renderCropDock();
      updateCropBoxOverlay();
    }
  }

  function wireCropperEvents() {
    $("btn-img-prev").addEventListener("click", () => {
      const idx = state.data.images.findIndex((im) => im.id === state.selectedImageId);
      if (idx > 0) {
        state.selectedImageId = state.data.images[idx - 1].id;
        state.cropBbox = null;
        renderImageViewer();
      }
    });
    $("btn-img-next").addEventListener("click", () => {
      const idx = state.data.images.findIndex((im) => im.id === state.selectedImageId);
      if (idx >= 0 && idx < state.data.images.length - 1) {
        state.selectedImageId = state.data.images[idx + 1].id;
        state.cropBbox = null;
        renderImageViewer();
      }
    });
    document.querySelectorAll(".zoom-btn").forEach((b) => {
      b.addEventListener("click", () => {
        state.imageZoom = b.dataset.zoom;
        document.querySelectorAll(".zoom-btn").forEach((x) => x.classList.toggle("active", x === b));
        renderImageViewer();
      });
    });

    const zoomSteps = ["fit", "100", "150", "200"];
    const setZoomStep = (delta) => {
      let idx = zoomSteps.indexOf(String(state.imageZoom));
      if (idx < 0) idx = 0;
      const next = Math.max(0, Math.min(zoomSteps.length - 1, idx + delta));
      state.imageZoom = zoomSteps[next];
      document.querySelectorAll(".zoom-btn").forEach((x) => {
        x.classList.toggle("active", x.dataset.zoom === state.imageZoom);
      });
      renderImageViewer();
    };
    const btnZoomOut = $("btn-zoom-out");
    const btnZoomIn = $("btn-zoom-in");
    if (btnZoomOut) btnZoomOut.addEventListener("click", () => setZoomStep(-1));
    if (btnZoomIn) btnZoomIn.addEventListener("click", () => setZoomStep(1));

    const rotateCurrent = async (angle) => {
      if (!state.selectedImageId) return;
      try {
        const resp = await api(
          "POST",
          `/api/files/${encodeURIComponent(state.selectedImageId)}/rotate`,
          { angle }
        );
        state.cropBbox = null;
        applyState(resp.state);
        showToast(`已旋转图片 (${angle > 0 ? "+" : ""}${angle}°)`);
      } catch (err) {
        showToast(`旋转失败: ${err.message}`);
      }
    };
    const rotCcw = $("btn-img-rot-ccw");
    const rotCw = $("btn-img-rot-cw");
    const rot180 = $("btn-img-rot-180");
    if (rotCcw) rotCcw.addEventListener("click", () => rotateCurrent(-90));
    if (rotCw) rotCw.addEventListener("click", () => rotateCurrent(90));
    if (rot180) rot180.addEventListener("click", () => rotateCurrent(180));

    const reocrCurrent = async (backend) => {
      if (!state.selectedImageId) return;
      try {
        const resp = await api(
          "POST",
          `/api/files/${encodeURIComponent(state.selectedImageId)}/reocr`,
          backend ? { backend } : {}
        );
        state.cropBbox = null;
        applyState(resp.state);
        showToast(
          backend
            ? `已将本页加入 ${backend.toUpperCase()} 重扫队列，完成后将重建连续文字流`
            : "已将本页加入重扫队列，完成后将重建连续文字流"
        );
      } catch (err) {
        showToast(`重扫失败: ${err.message}`);
      }
    };
    const btnReocr = $("btn-img-reocr");
    const btnReocrVlm = $("btn-img-reocr-vlm");
    if (btnReocr) btnReocr.addEventListener("click", () => reocrCurrent(null));
    if (btnReocrVlm) btnReocrVlm.addEventListener("click", () => reocrCurrent("vlm"));

    $("btn-crop-mode").addEventListener("click", () => {
      state.cropMode = !state.cropMode;
      if (!state.cropMode) state.cropBbox = null;
      renderImageViewer();
    });

    $("crop-target-select").addEventListener("change", (e) => {
      const val = e.target.value;
      if (val && val.includes(":")) {
        const [kind, id] = val.split(":");
        state.selectedTarget = { kind, id };
      }
      renderCropDock();
    });

    $("btn-crop-clear").addEventListener("click", () => {
      state.cropBbox = null;
      updateCropBoxOverlay();
      renderCropDock();
    });

    $("btn-crop-attach").addEventListener("click", async () => {
      if (!state.cropBbox || !state.selectedImageId || !state.selectedTarget) return;
      const { kind, id } = state.selectedTarget;
      try {
        const resp = await api("POST", "/api/crops", {
          source_image_id: state.selectedImageId,
          bbox: state.cropBbox,
          target_kind: kind,
          target_id: id,
        });
        state.cropBbox = null;
        applyState(resp.state);
        showToast(`已将裁图附加到 ${id}（解题时将自动附带此图）`);
      } catch (err) {
        showToast(`附加裁图失败: ${err.message}`);
      }
    });

    $("btn-crop-new-ctx").addEventListener("click", async () => {
      if (!state.cropBbox || !state.selectedImageId) return;
      try {
        const resp = await api("POST", "/api/crops/new-context", {
          source_image_id: state.selectedImageId,
          bbox: state.cropBbox,
          after: state.selectedTarget || undefined,
        });
        state.cropBbox = null;
        state.selectedTarget = { kind: "context", id: resp.context.id };
        applyState(resp.state);
        showToast(`已新建图示共享材料 ${resp.context.id}`);
      } catch (err) {
        showToast(`新建失败: ${err.message}`);
      }
    });

    $("btn-crop-vlm-replace").addEventListener("click", () => runCropVlmOcr("replace"));
    $("btn-crop-vlm-append").addEventListener("click", () => runCropVlmOcr("append"));
  }

  ui.renderCropDock = renderCropDock;
  ui.updateCropBoxOverlay = updateCropBoxOverlay;
  ui.renderImageViewer = renderImageViewer;
  ui.wireCropperEvents = wireCropperEvents;
})();
