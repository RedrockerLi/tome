(() => {
  "use strict";

  const {
    STATUS_LABELS,
    state,
    ui,
    $,
    escapeHtml,
    showToast,
    api,
    saveDirtyItemIfNeeded,
    saveDirtyContextIfNeeded,
    saveDirtyContext,
    applyState,
    renderAll,
  } = window.TomeApp;

  function countBoundItems(ctxId) {
    const d = state.data;
    let total = 0;
    let stale = 0;
    let risky = 0;
    for (const it of Object.values(d.items)) {
      if (it.context_id === ctxId) {
        total += 1;
        if (it.stale) stale += 1;
        if (it.needs_review) risky += 1;
      }
    }
    return { total, stale, risky };
  }

  function itemMatchesFilter(it) {
    if (state.filter === "all") return true;
    if (state.filter === "draft") return it.status === "draft";
    if (state.filter === "queued") return it.status === "queued" || it.status === "solving";
    if (state.filter === "done") return it.status === "done";
    if (state.filter === "risk") return Boolean(it.needs_review);
    if (state.filter === "stale") return Boolean(it.stale);
    return true;
  }

  function renderRiskFlagsBar(it) {
    if (!it.needs_review) return "";
    const flags = Array.isArray(it.risk_flags) ? it.risk_flags : [];
    const pills = flags.length
      ? flags
          .map((f) => {
            const sev = f.severity === "high" ? "high" : "medium";
            return `<span class="risk-flag-badge risk-sev-${sev}" title="${escapeHtml(f.detail || f.label || "")}">⚑ ${escapeHtml(f.label || f.code || "需复核")}</span>`;
          })
          .join("")
      : `<span class="risk-flag-badge risk-sev-${it.risk_level === "high" ? "high" : "medium"}">⚑ 需人工复核</span>`;
    return `<div class="risk-flags-bar">${pills}</div>`;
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

    const riskTab = $("filter-tab-risk");
    if (riskTab) {
      const riskCount =
        d.risk_summary && typeof d.risk_summary.needs_review === "number"
          ? d.risk_summary.needs_review
          : Object.values(d.items).filter((it) => it.needs_review).length;
      riskTab.textContent = riskCount > 0 ? `需人工复核 (${riskCount})` : "需人工复核";
      riskTab.classList.toggle("has-risk", riskCount > 0);
    }

    const activeEl = document.activeElement;
    const activeKey = activeEl ? activeEl.dataset && activeEl.dataset.editKey : null;
    const selStart =
      activeEl && typeof activeEl.selectionStart === "number" ? activeEl.selectionStart : null;
    const selEnd =
      activeEl && typeof activeEl.selectionEnd === "number" ? activeEl.selectionEnd : null;

    if (d.stream_order.length === 0) {
      container.innerHTML =
        '<div class="empty-state">上传试卷图片或 PDF 文件并点击「开始批量解析 / OCR」后，解析出的共享材料与题目会按连续流逐页出现；含图或复杂公式处可在右侧直接框选原图附加或 VLM 精识。</div>';
      return;
    }

    const contextIds = d.stream_order
      .filter((e) => e.kind === "context" && d.contexts[e.id])
      .map((e) => e.id);

    const htmlParts = [];
    let precedingDraftCount = 0;
    d.stream_order.forEach((entry, idx) => {
      if (entry.kind === "context") {
        const ctx = d.contexts[entry.id];
        if (!ctx) return;
        const { total, stale, risky } = countBoundItems(ctx.id);
        if (state.filter === "stale" && stale === 0) return;
        if (state.filter === "risk" && risky === 0) return;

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
        if (!it) return;
        const dirty = state.dirtyItems.get(it.id);
        const textVal = dirty ? dirty.text : it.text;
        const isSubmittableDraft = it.status === "draft" && Boolean((textVal || "").trim());
        const priorDrafts = precedingDraftCount;
        if (isSubmittableDraft) {
          precedingDraftCount += 1;
        }
        if (!itemMatchesFilter(it)) return;

        const labelVal = dirty ? dirty.label : it.label;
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
        const riskClass = it.needs_review
          ? it.risk_level === "high"
            ? "risk-high"
            : "risk-medium"
          : "";
        const riskHeaderBadge = it.needs_review
          ? `<span class="badge ${it.risk_level === "high" ? "badge-danger" : "badge-warn"}" title="风险分 ${it.risk_score || 0}">${it.risk_level === "high" ? "高风险复核" : "建议复核"}</span>`
          : "";

        htmlParts.push(`
          <article class="card card-question ${statusClass} ${riskClass} ${state.selectedItemId === it.id ? "selected" : ""}" data-entry-kind="question" data-entry-id="${escapeHtml(it.id)}" data-select-item="${escapeHtml(it.id)}">
            <div class="card-header">
              <div class="card-header-left">
                <span class="card-id">${escapeHtml(it.id)}</span>
                <input class="label-input" placeholder="原题号" data-item-label="${escapeHtml(it.id)}" data-edit-key="item-label:${escapeHtml(it.id)}" value="${escapeHtml(labelVal)}" ${solving ? "disabled" : ""} />
                <span class="badge ${statusBadgeClass}">${statusText}</span>
                ${riskHeaderBadge}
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
            ${renderRiskFlagsBar(it)}
            ${warns ? `<div class="warn-list">${warns}</div>` : ""}
            ${renderCropsStrip("question", it.id, it.crops, solving)}
            <textarea class="card-editor" data-item-text="${escapeHtml(it.id)}" data-edit-key="item-body:${escapeHtml(it.id)}" ${solving ? "disabled" : ""}>${escapeHtml(textVal)}</textarea>
            <div class="card-footer">
              <div class="card-actions">
                ${
                  it.status === "draft" || it.status === "error"
                    ? `<button class="btn btn-success btn-xs" data-confirm-item="${escapeHtml(it.id)}" title="${
                        priorDrafts > 0
                          ? `连同前面 ${priorDrafts} 道未提交题目一并送入答题队列 (Ctrl+Enter)`
                          : "确认本题并送入答题队列 (Ctrl+Enter)"
                      }">${
                        priorDrafts > 0
                          ? `确认至此题 (+前${priorDrafts}题)`
                          : "确认送答 (Ctrl+Enter)"
                      }</button>`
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

  function wireReviewEvents() {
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

    async function confirmItemThrough(qid) {
      const order = (state.data && state.data.stream_order) || [];
      const targetIdx = order.findIndex((e) => e.kind === "question" && e.id === qid);
      if (targetIdx >= 0) {
        for (let i = 0; i <= targetIdx; i++) {
          const entry = order[i];
          if (entry.kind === "context" && state.dirtyContexts.has(entry.id)) {
            await saveDirtyContextIfNeeded(entry.id);
          } else if (entry.kind === "question" && state.dirtyItems.has(entry.id)) {
            await saveDirtyItemIfNeeded(entry.id);
          }
        }
      } else {
        await saveDirtyItemIfNeeded(qid);
      }
      const resp = await api("POST", `/api/items/${encodeURIComponent(qid)}/confirm`, {
        include_preceding: true,
      });
      applyState(resp.state);
      const count = Array.isArray(resp.confirmed) ? resp.confirmed.length : 1;
      if (count > 1) {
        showToast(`已连同前面 ${count - 1} 道未提交题目一起送答（共 ${count} 题）`);
      } else {
        showToast(`${qid} 已送入答题队列`);
      }
    }

    $("btn-confirm-all").addEventListener("click", async () => {
      try {
        for (const cid of Array.from(state.dirtyContexts.keys())) {
          await saveDirtyContextIfNeeded(cid);
        }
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
            await confirmItemThrough(qid);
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
            if (ui.renderInspector) ui.renderInspector();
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
            await confirmItemThrough(qid);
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
        if (ui.renderCropDock) ui.renderCropDock();
        return;
      }

      const card = e.target.closest("[data-select-item]");
      if (card) {
        state.selectedItemId = card.dataset.selectItem;
        state.selectedTarget = { kind: "question", id: card.dataset.selectItem };
        if (ui.renderInspector) ui.renderInspector();
      }
    });
  }

  ui.renderStream = renderStream;
  ui.wireReviewEvents = wireReviewEvents;
})();
