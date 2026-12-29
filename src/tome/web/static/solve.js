(() => {
  "use strict";

  const {
    STATUS_LABELS,
    state,
    ui,
    $,
    escapeHtml,
    applyState,
    renderAll,
  } = window.TomeApp;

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

    const riskCount =
      d.risk_summary && typeof d.risk_summary.needs_review === "number"
        ? d.risk_summary.needs_review
        : orderedIds.filter((qid) => d.items[qid].needs_review).length;
    if (riskCount === 0 && state.stripRiskOnly) {
      state.stripRiskOnly = false;
    }

    const riskToggleBtn = $("btn-strip-risk-only");
    if (riskToggleBtn) {
      riskToggleBtn.classList.toggle("hidden", riskCount === 0);
      riskToggleBtn.classList.toggle("active", Boolean(state.stripRiskOnly));
      riskToggleBtn.textContent = `仅看风险题 (${riskCount})`;
    }

    const visibleIds = state.stripRiskOnly
      ? orderedIds.filter((qid) => d.items[qid].needs_review)
      : orderedIds;

    const strip = $("answer-strip");
    strip.innerHTML = visibleIds
      .map((qid) => {
        const it = d.items[qid];
        const riskLevel = it.needs_review
          ? it.risk_level === "high"
            ? "high"
            : "medium"
          : "";
        const cls = [
          "ans-chip",
          it.status,
          it.stale ? "stale" : "",
          riskLevel ? `risk-${riskLevel}` : "",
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
        const riskTitles = Array.isArray(it.risk_flags)
          ? it.risk_flags.map((f) => f.label || f.code).filter(Boolean).join("、")
          : "";
        const riskDot = riskLevel
          ? `<span class="risk-dot risk-${riskLevel}" title="需复核: ${escapeHtml(riskTitles || riskLevel)}"></span>`
          : "";
        return `<button class="${cls}" data-jump="${escapeHtml(qid)}" title="${escapeHtml(riskTitles ? `需复核: ${riskTitles}` : title)}">${riskDot}<span>${escapeHtml(title)}</span>${val}</button>`;
      })
      .join("");
  }

  function renderRiskCallout(it) {
    if (!it.needs_review) return "";
    const level = it.risk_level === "high" ? "high" : "medium";
    const heading =
      level === "high"
        ? `高风险 · 需人工复核（风险分 ${it.risk_score || 0}）`
        : `中风险 · 建议复核（风险分 ${it.risk_score || 0}）`;
    const flags = Array.isArray(it.risk_flags) ? it.risk_flags : [];
    const items = flags.length
      ? flags
          .map((f) => {
            const sev = f.severity === "high" ? "high" : "medium";
            return `<li><span class="risk-flag-badge risk-sev-${sev}">${escapeHtml(f.label || f.code || "风险")}</span><span>${escapeHtml(f.detail || "")}</span></li>`;
          })
          .join("")
      : `<li><span>该题被标记为需人工复核，请结合原图与解析确认答案。</span></li>`;
    return `
      <div class="risk-callout risk-callout-${level}">
        <div class="risk-callout-title">⚑ ${escapeHtml(heading)}</div>
        <ul class="risk-callout-list">${items}</ul>
      </div>
    `;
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
      ${!isSolving ? renderRiskCallout(it) : ""}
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

  function renderInspector() {
    $("tab-answer").classList.toggle("active", state.inspectorTab === "answer");
    $("tab-image").classList.toggle("active", state.inspectorTab === "image");
    $("panel-answer").classList.toggle("hidden", state.inspectorTab !== "answer");
    $("panel-image").classList.toggle("hidden", state.inspectorTab !== "image");

    renderAnswerDetail();
    if (ui.renderImageViewer) ui.renderImageViewer();
  }

  function wireSolveEvents() {
    const riskToggleBtn = $("btn-strip-risk-only");
    if (riskToggleBtn) {
      riskToggleBtn.addEventListener("click", () => {
        state.stripRiskOnly = !state.stripRiskOnly;
        renderAnswerStrip();
      });
    }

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
      } else if ((msg.event === "question_solved" || msg.event === "question_error") && state.data && msg.item) {
        state.data.items = { ...(state.data.items || {}), [msg.item_id]: msg.item };
        renderAll();
      } else if (msg.event === "service_status" && state.data && msg.service) {
        state.data.services = { ...(state.data.services || {}), [msg.service.name]: msg.service };
        if (ui.renderTopbar) ui.renderTopbar();
      }
    };
    es.onerror = () => {
      // Browser EventSource automatically reconnects.
    };
  }

  ui.renderAnswerStrip = renderAnswerStrip;
  ui.renderAnswerDetail = renderAnswerDetail;
  ui.renderInspector = renderInspector;
  ui.wireSolveEvents = wireSolveEvents;
  ui.connectSSE = connectSSE;
})();
