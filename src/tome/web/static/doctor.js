(() => {
  "use strict";

  const { ui, $, escapeHtml, showToast, api } = window.TomeApp;

  const STATUS_META = {
    ok: { label: "通过", badgeClass: "badge-success", cardClass: "doctor-check-ok" },
    warn: { label: "警告", badgeClass: "badge-warn", cardClass: "doctor-check-warn" },
    error: { label: "阻塞", badgeClass: "badge-danger", cardClass: "doctor-check-error" },
  };

  let running = false;

  function renderReport(report) {
    const body = $("doctor-body");
    const badge = $("doctor-summary-badge");
    const elapsed = $("doctor-elapsed");
    const summary = (report && report.summary) || { pass: 0, warn: 0, error: 0 };
    const checks = (report && report.checks) || [];

    if (summary.error > 0) {
      badge.className = "badge badge-danger";
      badge.textContent = `阻塞 ${summary.error} · 警告 ${summary.warn} · 通过 ${summary.pass}`;
    } else if (summary.warn > 0) {
      badge.className = "badge badge-warn";
      badge.textContent = `通过 ${summary.pass} · 警告 ${summary.warn}`;
    } else {
      badge.className = "badge badge-success";
      badge.textContent = `全部通过 (${summary.pass}/${checks.length})`;
    }

    const kbText = report && report.kb_name ? `KB: ${report.kb_name} · ` : "";
    elapsed.textContent = `${kbText}耗时 ${report && report.elapsed_ms != null ? report.elapsed_ms : 0} ms`;

    if (!checks.length) {
      body.innerHTML = '<div class="empty-state">未返回任何检查项。</div>';
      return;
    }

    const bannerCls =
      summary.error > 0
        ? "doctor-summary doctor-summary-error"
        : summary.warn > 0
        ? "doctor-summary doctor-summary-warn"
        : "doctor-summary doctor-summary-ok";
    const bannerMsg =
      summary.error > 0
        ? `发现 ${summary.error} 项阻塞问题，建议修复后再进入考场。`
        : summary.warn > 0
        ? `无阻塞项，存在 ${summary.warn} 项告警，请确认是否符合离线考场预期。`
        : "所有离线考前就绪检查均已通过，可放心开始考试。";

    const itemsHtml = checks
      .map((chk) => {
        const meta = STATUS_META[chk.status] || STATUS_META.warn;
        const hintHtml = chk.hint
          ? `<div class="doctor-hint">💡 建议：${escapeHtml(chk.hint)}</div>`
          : "";
        return `
          <div class="doctor-check-card ${meta.cardClass}" data-doctor-check="${escapeHtml(chk.id)}">
            <div class="doctor-check-head">
              <div class="doctor-check-title">
                <span class="badge ${meta.badgeClass}">${meta.label}</span>
                <strong>${escapeHtml(chk.name || chk.id)}</strong>
                <span class="muted">${escapeHtml(chk.id)}</span>
              </div>
            </div>
            <div class="doctor-check-msg">${escapeHtml(chk.message || "")}</div>
            ${hintHtml}
          </div>
        `;
      })
      .join("");

    body.innerHTML = `
      <div class="${bannerCls}">${escapeHtml(bannerMsg)}</div>
      <div class="doctor-check-list">${itemsHtml}</div>
    `;
  }

  async function runDoctorCheck() {
    if (running) return;
    running = true;
    const btnRerun = $("btn-doctor-rerun");
    const badge = $("doctor-summary-badge");
    const elapsed = $("doctor-elapsed");
    const body = $("doctor-body");

    if (btnRerun) {
      btnRerun.disabled = true;
      btnRerun.textContent = "体检中…";
    }
    if (badge) {
      badge.className = "badge badge-info";
      badge.textContent = "检查中…";
    }
    if (elapsed) elapsed.textContent = "";
    if (body) body.innerHTML = '<div class="empty-state">正在执行离线考前体检，请稍候…</div>';

    try {
      const report = await api("GET", "/api/doctor");
      renderReport(report);
    } catch (err) {
      if (badge) {
        badge.className = "badge badge-danger";
        badge.textContent = "体检失败";
      }
      if (body) {
        body.innerHTML = `<div class="doctor-summary doctor-summary-error">请求 /api/doctor 失败：${escapeHtml(err.message)}</div>`;
      }
      showToast(`考前体检失败: ${err.message}`);
    } finally {
      running = false;
      if (btnRerun) {
        btnRerun.disabled = false;
        btnRerun.textContent = "重新体检";
      }
    }
  }

  function openDoctorModal() {
    const modal = $("doctor-modal");
    if (!modal) return;
    modal.classList.remove("hidden");
    runDoctorCheck();
  }

  function closeDoctorModal() {
    const modal = $("doctor-modal");
    if (modal) modal.classList.add("hidden");
  }

  function wireDoctorEvents() {
    const btnOpen = $("btn-doctor");
    if (btnOpen) btnOpen.addEventListener("click", () => openDoctorModal());

    const btnRerun = $("btn-doctor-rerun");
    if (btnRerun) btnRerun.addEventListener("click", () => runDoctorCheck());

    const btnClose = $("btn-doctor-close");
    if (btnClose) btnClose.addEventListener("click", () => closeDoctorModal());

    const modal = $("doctor-modal");
    if (modal) {
      modal.addEventListener("click", (e) => {
        if (e.target === modal) closeDoctorModal();
      });
    }

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && modal && !modal.classList.contains("hidden")) {
        closeDoctorModal();
      }
    });
  }

  ui.openDoctorModal = openDoctorModal;
  ui.runDoctorCheck = runDoctorCheck;
  ui.wireDoctorEvents = wireDoctorEvents;
})();
