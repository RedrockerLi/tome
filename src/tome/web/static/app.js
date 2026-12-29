(() => {
  "use strict";

  const PHASE_LABELS = {
    idle: "待命",
    ocr_running: "批量 OCR 中",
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
    uploadCollapsed: false,
    autoFollow: true,
    dirtyContexts: new Map(), // context_id -> { title, content }
    dirtyItems: new Map(), // item_id -> { label, text }
    dragImageId: null,
    // Interactive region cropper state
    cropMode: false,
    cropBbox: null, // [x, y, w, h] normalized 0..1 for current selectedImageId
    cropImageId: null,
    cropBusy: false,
    cropDragging: false,
    cropAnchor: null, // { x, y }
    // Service log modal
    logModalService: null,
  };

  const $ = (id) => document.getElementById(id);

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
      const detail = (json && json.detail) || text || `HTTP ${resp.status}`;
      throw new Error(detail);
    }
    return json;
  }

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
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

  function renderAll() {
    if (!state.data) return;
    renderTopbar();
    renderAnswerStrip();
    renderUploadSection();
    renderStream();
    renderInspector();
  }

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

    const visSel = $("vision-mode-select");
    if (visSel && d.solver_vision_mode && visSel.value !== d.solver_vision_mode) {
      visSel.value = d.solver_vision_mode;
    }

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

  function renderAnswerStrip() {
    const d = state.data;
    const orderedIds = d.stream_order
      .filter((e) => e.kind === "question" && d.items[e.id])
      .map((e) => e.id);
    const wrap = $("answer-strip-wrap");
    if (orderedIds.length === 0) {
      wrap.classList.add("hidden");
      return;
    }
    wrap.classList.remove("hidden");
    const strip = $("answer-strip");
    strip.innerHTML = orderedIds
      .map((qid) => {
        const it = d.items[qid];
        const cls = [
          "ans-chip",
          it.status,
          it.stale ? "stale" : "",
          state.selectedItemId === qid ? "active" : "",
        ]
          .filter(Boolean)
          .join(" ");
        const title = it.label ? `${qid}(${it.label})` : qid;
        let val = STATUS_LABELS[it.status] || it.status;
        if (it.status === "done" && it.result) {
          val = `<span class="pick">${escapeHtml(it.result.pick || "✓")}</span>${it.stale ? " ↻" : ""}`;
        } else if (it.status === "solving") {
          val = "推理中…";
        }
        return `<button class="${cls}" data-jump="${escapeHtml(qid)}"><span>${escapeHtml(title)}</span>${val}</button>`;
      })
      .join("");
  }

  function renderUploadSection() {
    const d = state.data;
    const c = d.counts;
    const summary =
      c.images_total === 0
        ? "尚未上传试卷照片（支持多选、拖拽或 Ctrl+V 粘贴）"
        : `共 ${c.images_total} 张 | 待识别 ${c.images_uploaded} | OCR中/排队 ${c.images_pending_ocr} | 完成 ${c.images_done}${c.images_error ? ` | 失败 ${c.images_error}` : ""}`;
    $("upload-summary").textContent = summary;

    const btnStart = $("btn-start-ocr");
    const runnable = c.images_uploaded + c.images_error;
    btnStart.disabled =
      runnable === 0 || d.phase === "switching_to_solver" || d.phase === "switching_to_ocr";
    btnStart.textContent = runnable > 0 ? `开始批量 OCR (${runnable})` : "开始批量 OCR";

    $("upload-body").classList.toggle("hidden", state.uploadCollapsed);
    $("btn-toggle-upload").textContent = state.uploadCollapsed ? "展开上传区" : "收起上传区";

    const strip = $("thumb-strip");
    strip.innerHTML = d.images
      .map((im, idx) => {
        const stText =
          im.status === "uploaded"
            ? "待扫"
            : im.status === "queued_ocr"
            ? "排队"
            : im.status === "ocr_running"
            ? "识别中"
            : im.status === "done"
            ? "完成"
            : "失败";
        return `<div class="thumb-card ${escapeHtml(im.status)}" draggable="true" data-img-id="${escapeHtml(im.id)}" title="${escapeHtml(im.filename)}${im.error ? "\n错误: " + im.error : ""}">
          <img src="/api/images/${encodeURIComponent(im.id)}" alt="${escapeHtml(im.filename)}" />
          <button class="thumb-del" data-del-img="${escapeHtml(im.id)}" title="删除">×</button>
          <div class="thumb-meta">
            <span class="thumb-name">#${idx + 1} ${escapeHtml(im.filename)}</span>
            <span>${stText}</span>
          </div>
        </div>`;
      })
      .join("");
  }

  function countBoundItems(ctxId) {
    const d = state.data;
    let total = 0;
    let stale = 0;
    for (const it of Object.values(d.items)) {
      if (it.context_id === ctxId) {
        total += 1;
        if (it.stale) stale += 1;
      }
    }
    return { total, stale };
  }

  function itemMatchesFilter(it) {
    if (state.filter === "all") return true;
    if (state.filter === "draft") return it.status === "draft";
    if (state.filter === "queued") return it.status === "queued" || it.status === "solving";
    if (state.filter === "done") return it.status === "done";
    if (state.filter === "stale") return Boolean(it.stale);
    return true;
  }

  function renderCropsStrip(kind, targetId, crops, disabled) {
    if (!crops || !crops.length) return "";
    const thumbs = crops
      .map(
        (c) => `
      <div class="crop-thumb" data-preview-crop="${escapeHtml(c.id)}" title="${escapeHtml(c.label || c.id)} (${c.width}×${c.height})，点击放大">
        <img src="/api/crops/${encodeURIComponent(c.id)}" alt="${escapeHtml(c.label || c.id)}" />
        ${
          disabled
            ? ""
            : `<button class="crop-thumb-del" data-del-crop="${escapeHtml(kind)}:${escapeHtml(targetId)}:${escapeHtml(c.id)}" title="移除附图">×</button>`
        }
        <div class="crop-thumb-meta">${escapeHtml(c.label || c.id)} · ${c.width}×${c.height}</div>
      </div>`
      )
      .join("");
    return `<div class="card-crops">${thumbs}</div>`;
  }

  function renderStream() {
    const d = state.data;
    const container = $("stream-list");

    const activeEl = document.activeElement;
    const activeKey = activeEl ? activeEl.dataset && activeEl.dataset.editKey : null;
    const selStart =
      activeEl && typeof activeEl.selectionStart === "number" ? activeEl.selectionStart : null;
    const selEnd =
      activeEl && typeof activeEl.selectionEnd === "number" ? activeEl.selectionEnd : null;

    if (d.stream_order.length === 0) {
      container.innerHTML =
        '<div class="empty-state">上传试卷照片并点击「开始批量 OCR」后，识别出的共享材料与题目会按连续流逐页出现；含图或复杂公式处可在右侧直接框选原图附加或 VLM 精识。</div>';
      return;
    }

    const contextIds = d.stream_order
      .filter((e) => e.kind === "context" && d.contexts[e.id])
      .map((e) => e.id);

    const htmlParts = [];
    d.stream_order.forEach((entry, idx) => {
      if (entry.kind === "context") {
        const ctx = d.contexts[entry.id];
        if (!ctx) return;
        const { total, stale } = countBoundItems(ctx.id);
        if (state.filter === "stale" && stale === 0) return;

        const dirty = state.dirtyContexts.get(ctx.id);
        const titleVal = dirty ? dirty.title : ctx.title;
        const contentVal = dirty ? dirty.content : ctx.content;
        const isDirty = Boolean(dirty);
        const srcBtns = (ctx.source_image_ids || [])
          .map(
            (iid) =>
              `<button class="btn btn-ghost btn-xs" data-view-img="${escapeHtml(iid)}">原图 ${escapeHtml(iid)}</button>`
          )
          .join("");
        const scopeText = ctx.scope_range
          ? `范围 ${ctx.scope_range[0]}–${ctx.scope_range[1]}`
          : ctx.scope_count
          ? `共 ${ctx.scope_count} 题`
          : "";
        const isTargetSelected =
          state.selectedTarget &&
          state.selectedTarget.kind === "context" &&
          state.selectedTarget.id === ctx.id;
        const defaultImgId =
          (ctx.source_image_ids && ctx.source_image_ids[0]) || state.selectedImageId || "";
        const hasCrops = (ctx.crops || []).length > 0;

        htmlParts.push(`
          <article class="card card-context ${isTargetSelected ? "selected" : ""}" data-entry-kind="context" data-entry-id="${escapeHtml(ctx.id)}" data-select-target="context:${escapeHtml(ctx.id)}">
            <div class="card-header">
              <div class="card-header-left">
                <span class="badge badge-info">共享材料 ${escapeHtml(ctx.id)} · v${ctx.version}</span>
                ${ctx.is_global ? '<span class="badge badge-global">全卷通用</span>' : ""}
                ${hasCrops ? `<span class="badge badge-vision">👁 附图 ${ctx.crops.length}</span>` : ""}
                ${scopeText ? `<span class="badge badge-neutral">${escapeHtml(scopeText)}</span>` : ""}
                <input class="title-input" data-ctx-title="${escapeHtml(ctx.id)}" data-edit-key="ctx-title:${escapeHtml(ctx.id)}" value="${escapeHtml(titleVal)}" />
                <label class="global-toggle" title="勾选后作为全卷通用约定注入每道题，不占用局部材料绑定">
                  <input type="checkbox" data-ctx-global="${escapeHtml(ctx.id)}" ${ctx.is_global ? "checked" : ""} />
                  <span>全局生效</span>
                </label>
                ${!ctx.is_global ? `<span class="muted">已绑定 ${total} 题</span>` : ""}
                ${srcBtns}
              </div>
              <div class="card-header-right">
                <button class="btn btn-secondary btn-xs" data-crop-for="context:${escapeHtml(ctx.id)}:${escapeHtml(defaultImgId)}" title="跳到原图并框选图示/代码附加或 VLM 精识">✂ 框选附图</button>
                ${isDirty ? '<span class="badge badge-warn">未保存</span>' : ""}
                <button class="btn btn-primary btn-xs" data-save-ctx="${escapeHtml(ctx.id)}">保存材料</button>
              </div>
            </div>
            ${
              ctx.has_figure && !hasCrops
                ? '<div class="warn-pill">🖼 检测到本材料含图示/图表，建议点右上角「✂ 框选附图」框出原图给多模态模型直接查看</div>'
                : ""
            }
            ${
              stale > 0
                ? `<div class="stale-banner">
                    <span>材料已更新：有 <strong>${stale}</strong> 道已算完题目结果可能过时</span>
                    <button class="btn btn-warn btn-xs" data-rerun-ctx="${escapeHtml(ctx.id)}">重算本组过期题 (${stale})</button>
                  </div>`
                : ""
            }
            ${renderCropsStrip("context", ctx.id, ctx.crops, false)}
            <textarea class="card-editor" data-ctx-content="${escapeHtml(ctx.id)}" data-edit-key="ctx-body:${escapeHtml(ctx.id)}">${escapeHtml(contentVal)}</textarea>
            <div class="card-footer">
              <div class="card-actions">
                ${idx > 0 ? `<button class="btn btn-ghost btn-xs" data-merge-up="context:${escapeHtml(ctx.id)}">↑ 向上合并</button>` : ""}
                <button class="btn btn-ghost btn-xs" data-convert="context:${escapeHtml(ctx.id)}">转为题目</button>
                <button class="btn btn-danger-ghost btn-xs" data-del-ctx="${escapeHtml(ctx.id)}">删除材料</button>
              </div>
              <span class="muted">修改文字或附图后，未开算题目自动同步；已算题标黄待你确认重算</span>
            </div>
          </article>
        `);
      } else {
        const it = d.items[entry.id];
        if (!it || !itemMatchesFilter(it)) return;

        const dirty = state.dirtyItems.get(it.id);
        const labelVal = dirty ? dirty.label : it.label;
        const textVal = dirty ? dirty.text : it.text;
        const isDirty = Boolean(dirty);
        const solving = it.status === "solving";

        const statusClass = it.stale ? "status-stale" : `status-${it.status}`;
        const statusBadgeClass = it.stale
          ? "badge-warn"
          : it.status === "done"
          ? "badge-success"
          : it.status === "solving"
          ? "badge-info"
          : it.status === "error"
          ? "badge-danger"
          : "badge-neutral";
        const statusText = it.stale ? "材料已变更" : STATUS_LABELS[it.status] || it.status;

        const ctxOptions = [
          `<option value="" ${!it.context_id ? "selected" : ""}>独立题（无共享材料）</option>`,
          ...contextIds
            .filter((cid) => !d.contexts[cid].is_global || it.context_id === cid)
            .map((cid) => {
              const cObj = d.contexts[cid];
              const sel = it.context_id === cid ? "selected" : "";
              const cropTag = cObj.crops && cObj.crops.length ? " [含图]" : "";
              return `<option value="${escapeHtml(cid)}" ${sel}>绑定 ${escapeHtml(cid)} · ${escapeHtml(cObj.title)}${cropTag}</option>`;
            }),
        ].join("");

        const srcBtns = (it.source_image_ids || [])
          .map(
            (iid) =>
              `<button class="btn btn-ghost btn-xs" data-view-img="${escapeHtml(iid)}">原图 ${escapeHtml(iid)}</button>`
          )
          .join("");
        const bindHint =
          it.context_id && it.binding_source === "auto"
            ? '<span class="muted" title="未检测到明确题号范围，按前序材料自动延续，请确认边界">自动延续</span>'
            : it.context_id && it.binding_source === "scope"
            ? '<span class="muted" title="按试卷题号范围/题数自动匹配">范围匹配</span>'
            : "";

        const warns = (it.parse_warnings || [])
          .map((w) => `<div class="warn-pill">⚠ ${escapeHtml(w)}</div>`)
          .join("");

        const ansInline =
          it.status === "done" && it.result
            ? `<span class="answer-inline">
                <span>最终答案</span>
                <span class="big-pick">${escapeHtml(it.result.pick || "见详情")}</span>
                <span class="muted">${it.result.elapsed_sec}s</span>
              </span>`
            : it.status === "error" && it.result
            ? `<span class="badge badge-danger">${escapeHtml(it.result.error.slice(0, 60))}</span>`
            : "";

        const defaultImgId =
          (it.source_image_ids && it.source_image_ids[0]) || state.selectedImageId || "";

        htmlParts.push(`
          <article class="card card-question ${statusClass} ${state.selectedItemId === it.id ? "selected" : ""}" data-entry-kind="question" data-entry-id="${escapeHtml(it.id)}" data-select-item="${escapeHtml(it.id)}">
            <div class="card-header">
              <div class="card-header-left">
                <span class="card-id">${escapeHtml(it.id)}</span>
                <input class="label-input" placeholder="原题号" data-item-label="${escapeHtml(it.id)}" data-edit-key="item-label:${escapeHtml(it.id)}" value="${escapeHtml(labelVal)}" ${solving ? "disabled" : ""} />
                <span class="badge ${statusBadgeClass}">${statusText}</span>
                ${
                  it.needs_vision
                    ? `<span class="badge badge-vision" title="本题求解时将自动附带 ${it.effective_crop_count} 张原图局部截图">👁 含图求解 (${it.effective_crop_count})</span>`
                    : ""
                }
                <select class="ctx-select" data-item-ctx="${escapeHtml(it.id)}" ${solving ? "disabled" : ""}>${ctxOptions}</select>
                ${bindHint}
                ${srcBtns}
              </div>
              <div class="card-header-right">
                ${ansInline}
                ${!solving ? `<button class="btn btn-secondary btn-xs" data-crop-for="question:${escapeHtml(it.id)}:${escapeHtml(defaultImgId)}" title="框选本题矩阵/小图附加或 VLM 精识">✂ 框选附图</button>` : ""}
                ${isDirty ? '<span class="badge badge-warn">未保存</span>' : ""}
              </div>
            </div>
            ${warns ? `<div class="warn-list">${warns}</div>` : ""}
            ${renderCropsStrip("question", it.id, it.crops, solving)}
            <textarea class="card-editor" data-item-text="${escapeHtml(it.id)}" data-edit-key="item-body:${escapeHtml(it.id)}" ${solving ? "disabled" : ""}>${escapeHtml(textVal)}</textarea>
            <div class="card-footer">
              <div class="card-actions">
                ${
                  it.status === "draft" || it.status === "error"
                    ? `<button class="btn btn-success btn-xs" data-confirm-item="${escapeHtml(it.id)}">确认送答 (Ctrl+Enter)</button>`
                    : ""
                }
                ${
                  isDirty && !solving
                    ? `<button class="btn btn-primary btn-xs" data-save-item="${escapeHtml(it.id)}">保存修改</button>`
                    : ""
                }
                ${
                  it.status === "queued" || it.status === "draft"
                    ? `<button class="btn btn-secondary btn-xs" data-prioritize-item="${escapeHtml(it.id)}">置顶优先</button>`
                    : ""
                }
                ${
                  it.status === "done" || it.status === "error"
                    ? `<button class="btn btn-secondary btn-xs" data-rerun-item="${escapeHtml(it.id)}">重算本题</button>`
                    : ""
                }
                <button class="btn btn-ghost btn-xs" data-inspect-item="${escapeHtml(it.id)}">查看详情</button>
              </div>
              <div class="card-actions">
                ${idx > 0 && !solving ? `<button class="btn btn-ghost btn-xs" data-merge-up="question:${escapeHtml(it.id)}">↑ 向上合并</button>` : ""}
                ${!solving ? `<button class="btn btn-ghost btn-xs" data-split-item="${escapeHtml(it.id)}" title="按当前光标位置将本题拆为两题">光标拆分</button>` : ""}
                ${!solving ? `<button class="btn btn-ghost btn-xs" data-convert="question:${escapeHtml(it.id)}">转为材料</button>` : ""}
                ${!solving ? `<button class="btn btn-danger-ghost btn-xs" data-del-item="${escapeHtml(it.id)}">删除</button>` : ""}
              </div>
            </div>
          </article>
        `);
      }
    });

    container.innerHTML = htmlParts.length
      ? htmlParts.join("")
      : '<div class="empty-state">当前筛选条件下暂无题目。</div>';

    if (activeKey) {
      const target = container.querySelector(`[data-edit-key="${CSS.escape(activeKey)}"]`);
      if (target) {
        target.focus();
        if (selStart !== null && typeof target.setSelectionRange === "function") {
          try {
            target.setSelectionRange(selStart, selEnd ?? selStart);
          } catch (_) {}
        }
      }
    }
  }

  function renderInspector() {
    $("tab-answer").classList.toggle("active", state.inspectorTab === "answer");
    $("tab-image").classList.toggle("active", state.inspectorTab === "image");
    $("panel-answer").classList.toggle("hidden", state.inspectorTab !== "answer");
    $("panel-image").classList.toggle("hidden", state.inspectorTab !== "image");

    renderAnswerDetail();
    renderImageViewer();
  }

  function renderAnswerDetail() {
    const el = $("answer-detail");
    const d = state.data;
    if (!d) return;
    const qid = state.selectedItemId || d.solving_item_id;
    const it = qid ? d.items[qid] : null;
    if (!it) {
      el.className = "answer-detail empty-state";
      el.innerHTML = "选择左侧任意题目查看答案，或等待后台推理自动流式展示。";
      return;
    }

    el.className = "answer-detail";
    const isSolving = d.solving_item_id === it.id;
    const res = it.result;
    const pick = isSolving ? "…" : (res && res.pick) || (it.status === "done" ? "完成" : "-");
    const answerText = isSolving
      ? d.live_stream_text || "正在检索知识库并推理中..."
      : (res && (res.answer || res.error)) || `当前状态：${STATUS_LABELS[it.status] || it.status}`;

    const toolCalls = isSolving ? d.live_tool_calls || [] : (res && res.tool_calls) || [];
    const sources = (res && res.sources) || [];
    const reasoning = (res && res.reasoning) || "";

    const metaParts = [];
    if (it.label) metaParts.push(`原题号 ${it.label}`);
    if (it.context_id) metaParts.push(`绑定 ${it.context_id}`);
    if (res && res.used_vision) metaParts.push("👁 多模态已看图");
    else if (it.needs_vision) metaParts.push(`👁 含图待解 (${it.effective_crop_count})`);
    if (res && res.elapsed_sec) metaParts.push(`${res.elapsed_sec}s`);
    if (res && res.usage && res.usage.total_tokens) metaParts.push(`${res.usage.total_tokens} tok`);
    if (res && res.wrapup_reason) metaParts.push(`收尾: ${res.wrapup_reason}`);

    el.innerHTML = `
      <div class="detail-header">
        <div>
          <strong style="font-size:16px">${escapeHtml(it.id)}</strong>
          <span class="badge ${it.stale ? "badge-warn" : "badge-neutral"}">${it.stale ? "材料已变更" : STATUS_LABELS[it.status] || it.status}</span>
          <div class="muted" style="margin-top:4px">${escapeHtml(metaParts.join(" · "))}</div>
        </div>
        <div class="detail-pick">${escapeHtml(pick)}</div>
      </div>
      ${res && res.warning ? `<div class="warn-pill">⚠ ${escapeHtml(res.warning)}</div>` : ""}
      <div id="live-answer-body" class="detail-answer-body">${escapeHtml(answerText)}</div>
      ${
        toolCalls.length
          ? `<div class="detail-section"><details><summary>工具调用轨迹 (${toolCalls.length})</summary><pre class="detail-pre">${escapeHtml(
              toolCalls.map((tc) => `[r${tc.round || "?"}] ${tc.name}(${tc.arguments || ""}) -> ok=${tc.ok}`).join("\n")
            )}</pre></details></div>`
          : ""
      }
      ${
        sources.length
          ? `<div class="detail-section"><details><summary>检索来源 (${sources.length})</summary><pre class="detail-pre">${escapeHtml(
              sources.map((s) => `- [${s.collection}] ${s.title} (${s.source})`).join("\n")
            )}</pre></details></div>`
          : ""
      }
      ${
        reasoning
          ? `<div class="detail-section"><details><summary>思考过程</summary><pre class="detail-pre">${escapeHtml(reasoning)}</pre></details></div>`
          : ""
      }
    `;
  }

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
    $("img-viewer-title").textContent = `#${idx + 1}/${d.images.length} · ${im.filename}`;
    $("btn-img-prev").disabled = idx <= 0;
    $("btn-img-next").disabled = idx >= d.images.length - 1;

    const existingImg = document.getElementById("viewer-img");
    const wantSrc = `/api/images/${encodeURIComponent(im.id)}`;
    const stageEl = document.getElementById("crop-stage");
    if (existingImg && existingImg.dataset.imgId === im.id && stageEl) {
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
        <img id="viewer-img" data-img-id="${escapeHtml(im.id)}" src="${wantSrc}" alt="${escapeHtml(im.filename)}" draggable="false" ${zoomAttr} />
        <div id="crop-overlay" class="crop-overlay">
          <div id="crop-box" class="crop-box hidden"><span class="crop-box-tag"></span></div>
        </div>
      </div>
    `;
    wireCropOverlay();
    updateCropBoxOverlay();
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

  async function saveDirtyItemIfNeeded(itemId) {
    const dirty = state.dirtyItems.get(itemId);
    if (!dirty) return;
    await api("PATCH", `/api/items/${encodeURIComponent(itemId)}`, {
      label: dirty.label,
      text: dirty.text,
    });
    state.dirtyItems.delete(itemId);
  }

  async function saveDirtyContext(ctxId) {
    const dirty = state.dirtyContexts.get(ctxId);
    const ctx = state.data.contexts[ctxId];
    const payload = dirty
      ? { title: dirty.title, content: dirty.content }
      : { title: ctx.title, content: ctx.content };
    const resp = await api("PATCH", `/api/contexts/${encodeURIComponent(ctxId)}`, payload);
    state.dirtyContexts.delete(ctxId);
    applyState(resp.state);
    showToast(`已保存共享材料 ${ctxId}`);
  }

  async function uploadFiles(fileList) {
    const files = Array.from(fileList || []).filter((f) => f && f.size > 0);
    if (!files.length) return;
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f, f.name || "paste.png"));
    try {
      const resp = await api("POST", "/api/images", fd);
      state.uploadCollapsed = false;
      applyState(resp.state);
      showToast(`已添加 ${files.length} 张图片，可调整顺序后开始 OCR`);
    } catch (err) {
      showToast(`上传失败: ${err.message}`);
    }
  }

  async function openServiceLogModal(svcName) {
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

  function wireEvents() {
    $("btn-pick-files").addEventListener("click", () => $("file-input").click());
    $("file-input").addEventListener("change", (e) => {
      uploadFiles(e.target.files);
      e.target.value = "";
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
        if (item.kind === "file" && item.type.startsWith("image/")) {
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
        showToast("批量 OCR 已启动");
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

    $("vision-mode-select").addEventListener("change", async (e) => {
      try {
        const resp = await api("POST", "/api/solver/vision-mode", { mode: e.target.value });
        applyState(resp.state);
        showToast(`看图求解策略已设为 ${e.target.options[e.target.selectedIndex].text}`);
      } catch (err) {
        showToast(err.message);
        renderTopbar();
      }
    });

    $("service-pills").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-open-log]");
      if (btn) openServiceLogModal(btn.dataset.openLog);
    });

    $("btn-log-close").addEventListener("click", () => $("log-modal").classList.add("hidden"));
    $("btn-log-refresh").addEventListener("click", () => {
      if (state.logModalService) openServiceLogModal(state.logModalService);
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

    $("btn-add-context").addEventListener("click", async () => {
      try {
        const resp = await api("POST", "/api/contexts", { content: "" });
        applyState(resp.state);
      } catch (err) {
        showToast(err.message);
      }
    });

    $("btn-add-item").addEventListener("click", async () => {
      try {
        const resp = await api("POST", "/api/items", {
          text: "",
          context_id: state.data ? state.data.active_context_id : null,
        });
        applyState(resp.state);
      } catch (err) {
        showToast(err.message);
      }
    });

    $("btn-confirm-all").addEventListener("click", async () => {
      try {
        for (const qid of Array.from(state.dirtyItems.keys())) {
          await saveDirtyItemIfNeeded(qid);
        }
        const resp = await api("POST", "/api/items/confirm-batch", {});
        applyState(resp.state);
        showToast(`已送入 ${resp.confirmed.length} 道题目`);
      } catch (err) {
        showToast(err.message);
      }
    });

    $("filter-tabs").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-filter]");
      if (!btn) return;
      state.filter = btn.dataset.filter;
      $("filter-tabs")
        .querySelectorAll(".filter-tab")
        .forEach((b) => b.classList.toggle("active", b.dataset.filter === state.filter));
      renderStream();
    });

    $("answer-strip").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-jump]");
      if (!btn) return;
      const qid = btn.dataset.jump;
      state.selectedItemId = qid;
      state.selectedTarget = { kind: "question", id: qid };
      state.inspectorTab = "answer";
      renderAll();
      const card = document.querySelector(
        `[data-entry-kind="question"][data-entry-id="${CSS.escape(qid)}"]`
      );
      if (card) card.scrollIntoView({ behavior: "smooth", block: "center" });
    });

    // Thumbnail drag-to-reorder, click-to-preview, and delete.
    const thumbStrip = $("thumb-strip");
    thumbStrip.addEventListener("click", async (e) => {
      const del = e.target.closest("[data-del-img]");
      if (del) {
        e.stopPropagation();
        try {
          const resp = await api("DELETE", `/api/images/${encodeURIComponent(del.dataset.delImg)}`);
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
        renderInspector();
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
        const resp = await api("PUT", "/api/images/order", { ordered_ids: ids });
        applyState(resp.state);
      } catch (err) {
        showToast(err.message);
      }
    });

    // Stream list delegation
    const streamList = $("stream-list");
    streamList.addEventListener("input", (e) => {
      const t = e.target;
      if (t.dataset.ctxTitle || t.dataset.ctxContent) {
        const cid = t.dataset.ctxTitle || t.dataset.ctxContent;
        const base = state.data.contexts[cid];
        const prev = state.dirtyContexts.get(cid) || { title: base.title, content: base.content };
        if (t.dataset.ctxTitle) prev.title = t.value;
        if (t.dataset.ctxContent) prev.content = t.value;
        state.dirtyContexts.set(cid, prev);
      } else if (t.dataset.itemLabel || t.dataset.itemText) {
        const qid = t.dataset.itemLabel || t.dataset.itemText;
        const base = state.data.items[qid];
        const prev = state.dirtyItems.get(qid) || { label: base.label, text: base.text };
        if (t.dataset.itemLabel) prev.label = t.value;
        if (t.dataset.itemText) prev.text = t.value;
        state.dirtyItems.set(qid, prev);
      }
    });

    streamList.addEventListener("change", async (e) => {
      const globChk = e.target.closest("[data-ctx-global]");
      if (globChk) {
        const cid = globChk.dataset.ctxGlobal;
        try {
          const resp = await api("PATCH", `/api/contexts/${encodeURIComponent(cid)}`, {
            is_global: Boolean(globChk.checked),
          });
          applyState(resp.state);
          showToast(globChk.checked ? `${cid} 已设为全卷通用约定` : `${cid} 已取消全卷通用`);
        } catch (err) {
          showToast(err.message);
        }
        return;
      }

      const sel = e.target.closest("[data-item-ctx]");
      if (!sel) return;
      const qid = sel.dataset.itemCtx;
      const newCtx = sel.value || null;
      try {
        await saveDirtyItemIfNeeded(qid);
        const resp = await api("PATCH", `/api/items/${encodeURIComponent(qid)}`, {
          context_id: newCtx,
          cascade: true,
        });
        applyState(resp.state);
        const cascaded = resp.cascaded_ids || [];
        if (cascaded.length > 0) {
          const rangeLabel =
            cascaded.length === 1
              ? cascaded[0]
              : `${cascaded[0]}–${cascaded[cascaded.length - 1]}`;
          const verb = newCtx ? `绑定到 ${newCtx}` : "解绑为独立题";
          const oldCtx = resp.old_context_id || null;
          const prevActive = resp.previous_active_context_id || null;
          showToast(`已连带将后续 ${cascaded.length} 道草稿题 (${rangeLabel}) ${verb}`, {
            actionLabel: `仅改 ${qid}`,
            onAction: async () => {
              try {
                const undoResp = await api("POST", "/api/items/bind-batch", {
                  item_ids: cascaded,
                  context_id: oldCtx,
                  binding_source: "auto",
                  restore_active_context_id: prevActive,
                });
                applyState(undoResp.state);
                showToast(`已恢复 ${rangeLabel}，仅修改了 ${qid}`);
              } catch (undoErr) {
                showToast(undoErr.message);
              }
            },
          });
        }
      } catch (err) {
        showToast(err.message);
      }
    });

    streamList.addEventListener("keydown", async (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        const t = e.target;
        if (t.dataset.itemText || t.dataset.itemLabel) {
          e.preventDefault();
          const qid = t.dataset.itemText || t.dataset.itemLabel;
          try {
            await saveDirtyItemIfNeeded(qid);
            const resp = await api("POST", `/api/items/${encodeURIComponent(qid)}/confirm`);
            applyState(resp.state);
            showToast(`${qid} 已确认送答`);
          } catch (err) {
            showToast(err.message);
          }
        } else if (t.dataset.ctxContent || t.dataset.ctxTitle) {
          e.preventDefault();
          const cid = t.dataset.ctxContent || t.dataset.ctxTitle;
          try {
            await saveDirtyContext(cid);
          } catch (err) {
            showToast(err.message);
          }
        }
      }
    });

    streamList.addEventListener("click", async (e) => {
      // Crop thumbnail delete or preview
      const delCrop = e.target.closest("[data-del-crop]");
      if (delCrop) {
        e.stopPropagation();
        const [kind, tid, cid] = delCrop.dataset.delCrop.split(":");
        try {
          const resp = await api(
            "DELETE",
            `/api/crops/${encodeURIComponent(kind)}/${encodeURIComponent(tid)}/${encodeURIComponent(cid)}`
          );
          applyState(resp.state);
          showToast("已移除附图");
        } catch (err) {
          showToast(err.message);
        }
        return;
      }

      const prevCrop = e.target.closest("[data-preview-crop]");
      if (prevCrop) {
        e.stopPropagation();
        const cid = prevCrop.dataset.previewCrop;
        $("crop-preview-title").textContent = `附图预览 · ${cid}`;
        $("crop-preview-img").src = `/api/crops/${encodeURIComponent(cid)}`;
        $("crop-preview-modal").classList.remove("hidden");
        return;
      }

      const btn = e.target.closest("button");
      if (btn) {
        try {
          if (btn.dataset.cropFor) {
            const [kind, tid, imgId] = btn.dataset.cropFor.split(":");
            state.selectedTarget = { kind, id: tid };
            if (kind === "question") state.selectedItemId = tid;
            if (imgId) state.selectedImageId = imgId;
            state.cropBbox = null;
            state.cropMode = true;
            state.inspectorTab = "image";
            renderAll();
            showToast(`请在右侧原图拖拽框选区域，将附加到 ${tid}`);
            return;
          }
          if (btn.dataset.viewImg) {
            state.selectedImageId = btn.dataset.viewImg;
            state.cropBbox = null;
            state.inspectorTab = "image";
            renderInspector();
            return;
          }
          if (btn.dataset.saveCtx) {
            await saveDirtyContext(btn.dataset.saveCtx);
            return;
          }
          if (btn.dataset.rerunCtx) {
            const resp = await api(
              "POST",
              `/api/contexts/${encodeURIComponent(btn.dataset.rerunCtx)}/rerun-stale`,
              { only_stale: true }
            );
            applyState(resp.state);
            showToast(`已将 ${resp.requeued.length} 道过期题重新入队`);
            return;
          }
          if (btn.dataset.delCtx) {
            const resp = await api("DELETE", `/api/contexts/${encodeURIComponent(btn.dataset.delCtx)}`);
            state.dirtyContexts.delete(btn.dataset.delCtx);
            applyState(resp.state);
            return;
          }
          if (btn.dataset.saveItem) {
            await saveDirtyItemIfNeeded(btn.dataset.saveItem);
            const st = await api("GET", "/api/state");
            applyState(st);
            showToast(`已保存 ${btn.dataset.saveItem}`);
            return;
          }
          if (btn.dataset.confirmItem) {
            const qid = btn.dataset.confirmItem;
            await saveDirtyItemIfNeeded(qid);
            const resp = await api("POST", `/api/items/${encodeURIComponent(qid)}/confirm`);
            applyState(resp.state);
            showToast(`${qid} 已送入答题队列`);
            return;
          }
          if (btn.dataset.prioritizeItem) {
            const qid = btn.dataset.prioritizeItem;
            await saveDirtyItemIfNeeded(qid);
            const resp = await api("POST", `/api/items/${encodeURIComponent(qid)}/prioritize`);
            applyState(resp.state);
            showToast(`${qid} 已置顶优先`);
            return;
          }
          if (btn.dataset.rerunItem) {
            const qid = btn.dataset.rerunItem;
            await saveDirtyItemIfNeeded(qid);
            const resp = await api("POST", `/api/items/${encodeURIComponent(qid)}/rerun`);
            applyState(resp.state);
            showToast(`${qid} 已重新入队`);
            return;
          }
          if (btn.dataset.inspectItem) {
            state.selectedItemId = btn.dataset.inspectItem;
            state.selectedTarget = { kind: "question", id: btn.dataset.inspectItem };
            state.inspectorTab = "answer";
            renderAll();
            return;
          }
          if (btn.dataset.delItem) {
            const resp = await api("DELETE", `/api/items/${encodeURIComponent(btn.dataset.delItem)}`);
            state.dirtyItems.delete(btn.dataset.delItem);
            applyState(resp.state);
            return;
          }
          if (btn.dataset.mergeUp) {
            const [kind, id] = btn.dataset.mergeUp.split(":");
            if (kind === "question") await saveDirtyItemIfNeeded(id);
            if (kind === "context" && state.dirtyContexts.has(id)) await saveDirtyContext(id);
            const resp = await api("POST", "/api/entries/merge-up", { kind, id });
            state.dirtyItems.delete(id);
            state.dirtyContexts.delete(id);
            applyState(resp.state);
            showToast("已向上合并");
            return;
          }
          if (btn.dataset.convert) {
            const [kind, id] = btn.dataset.convert.split(":");
            if (kind === "question") await saveDirtyItemIfNeeded(id);
            if (kind === "context" && state.dirtyContexts.has(id)) await saveDirtyContext(id);
            const resp = await api("POST", "/api/entries/convert", { kind, id });
            state.dirtyItems.delete(id);
            state.dirtyContexts.delete(id);
            applyState(resp.state);
            return;
          }
          if (btn.dataset.splitItem) {
            const qid = btn.dataset.splitItem;
            const ta = streamList.querySelector(`[data-item-text="${CSS.escape(qid)}"]`);
            const offset = ta ? ta.selectionStart : -1;
            await saveDirtyItemIfNeeded(qid);
            const resp = await api("POST", `/api/items/${encodeURIComponent(qid)}/split`, { offset });
            applyState(resp.state);
            showToast(`已拆出新题 ${resp.created.id}`);
            return;
          }
        } catch (err) {
          showToast(err.message);
        }
        return;
      }

      const ctxCard = e.target.closest("[data-select-target]");
      if (ctxCard) {
        const [kind, id] = ctxCard.dataset.selectTarget.split(":");
        state.selectedTarget = { kind, id };
        renderCropDock();
        return;
      }

      const card = e.target.closest("[data-select-item]");
      if (card) {
        state.selectedItemId = card.dataset.selectItem;
        state.selectedTarget = { kind: "question", id: card.dataset.selectItem };
        renderInspector();
      }
    });

    // Right inspector tabs & image/cropper controls
    $("tab-answer").addEventListener("click", () => {
      state.inspectorTab = "answer";
      renderInspector();
    });
    $("tab-image").addEventListener("click", () => {
      state.inspectorTab = "image";
      renderInspector();
    });
    $("chk-auto-follow").addEventListener("change", (e) => {
      state.autoFollow = Boolean(e.target.checked);
    });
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

  function connectSSE() {
    const es = new EventSource("/api/events");
    es.onmessage = (ev) => {
      let msg;
      try {
        msg = JSON.parse(ev.data);
      } catch (_) {
        return;
      }
      if (msg.event === "snapshot" || msg.event === "state_updated") {
        if (msg.state) applyState(msg.state);
      } else if (msg.event === "solve_delta" && state.data) {
        if (state.data.solving_item_id === msg.item_id) {
          state.data.live_stream_text = (state.data.live_stream_text || "") + (msg.text || "");
          if (
            state.inspectorTab === "answer" &&
            (state.selectedItemId === msg.item_id || state.autoFollow)
          ) {
            const bodyEl = $("live-answer-body");
            if (bodyEl) {
              bodyEl.textContent = state.data.live_stream_text;
            } else {
              renderAnswerDetail();
            }
          }
        }
      } else if (msg.event === "solve_tool_call" && state.data) {
        if (state.data.solving_item_id === msg.item_id) {
          state.data.live_tool_calls = [...(state.data.live_tool_calls || []), msg.tool];
          renderAnswerDetail();
        }
      } else if (msg.event === "service_status" && state.data && msg.service) {
        state.data.services = { ...(state.data.services || {}), [msg.service.name]: msg.service };
        renderTopbar();
      }
    };
    es.onerror = () => {
      // Browser EventSource automatically reconnects.
    };
  }

  wireEvents();
  api("GET", "/api/state?probe=true")
    .then((st) => applyState(st))
    .catch((err) => showToast(`初始化失败: ${err.message}`));
  connectSSE();
})();
