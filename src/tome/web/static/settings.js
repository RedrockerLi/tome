(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  function wb() {
    return window.TomeWorkbench;
  }

  const ui = {
    open: false,
    tab: "models",
    dirty: false,
    saving: false,
    busyService: null,
    selectedProfile: "",
    original: null,
    draft: null,
    extraBodyText: {}, // profileName -> raw JSON string
    pyProbe: {
      loading: false,
      error: "",
      python_executable: "",
      python_version: "",
      library_catalog: null,
      custom_results: [],
      hasProbed: false,
    },
    pyEnvCustomMode: false,
    symbolBrowser: {
      open: false,
      module: "networkx",
      query: "",
      loading: false,
      error: "",
      version: "",
      total: 0,
      truncated: false,
      symbols: [],
    },
  };

  function deepClone(obj) {
    return JSON.parse(JSON.stringify(obj));
  }

  function esc(v) {
    return wb().escapeHtml(v);
  }

  function setStatus(msg, kind = "") {
    const el = $("settings-status");
    if (!el) return;
    el.textContent = msg;
    el.className = `settings-status ${kind || "muted"}`;
  }

  function markDirty() {
    ui.dirty = true;
    setStatus("有未保存的更改，点击「保存并应用」生效", "dirty");
  }

  function initDraftFromServer(data) {
    ui.original = deepClone(data);
    ui.draft = deepClone(data);
    ui.dirty = false;
    ui.extraBodyText = {};
    const profiles = (data.models && data.models.profiles) || {};
    for (const [pname, pval] of Object.entries(profiles)) {
      if (pval && (pval.kind || "chat") === "chat") {
        ui.extraBodyText[pname] = JSON.stringify(pval.extra_body || {}, null, 2);
      }
    }
    const preferred = (data.models && data.models.solver_text) || "";
    ui.selectedProfile = profiles[preferred] ? preferred : Object.keys(profiles)[0] || "";

    const pc = (data.tools && data.tools.python_calc) || {};
    const curExe = String(pc.python_executable || "").trim();
    const envs = Array.isArray(data.python_calc_environments) ? data.python_calc_environments : [];
    const matchedEnv = envs.some((ev) => ev && ev.executable === curExe);
    ui.pyEnvCustomMode = Boolean(curExe && !matchedEnv);

    const serverProbe = data.python_calc_env_probe;
    if (serverProbe && typeof serverProbe === "object") {
      ui.pyProbe = {
        loading: false,
        error: serverProbe.error || "",
        python_executable: serverProbe.python_executable || curExe,
        python_version: serverProbe.python_version || "",
        library_catalog:
          Array.isArray(serverProbe.library_catalog) && serverProbe.library_catalog.length
            ? serverProbe.library_catalog
            : Array.isArray(data.python_calc_library_catalog)
              ? data.python_calc_library_catalog
              : null,
        custom_results: Array.isArray(serverProbe.custom_results) ? serverProbe.custom_results : [],
        hasProbed: !serverProbe.error,
      };
    } else {
      ui.pyProbe = {
        loading: false,
        error: "",
        python_executable: curExe,
        python_version: "",
        library_catalog: Array.isArray(data.python_calc_library_catalog)
          ? data.python_calc_library_catalog
          : null,
        custom_results: [],
        hasProbed: false,
      };
    }
  }

  function serviceNames() {
    return Object.keys((ui.draft && ui.draft.services) || {});
  }

  function renderServiceSelectOptions(selectedVal) {
    const names = serviceNames();
    const opts = [`<option value="">（不绑定本地服务 / 外部接口）</option>`];
    const seen = new Set([""]);
    for (const name of names) {
      seen.add(name);
      opts.push(
        `<option value="${esc(name)}" ${selectedVal === name ? "selected" : ""}>${esc(name)}</option>`
      );
    }
    if (selectedVal && !seen.has(selectedVal)) {
      opts.push(
        `<option value="${esc(selectedVal)}" selected>${esc(selectedVal)}（未在服务列表中）</option>`
      );
    }
    return opts.join("");
  }

  function keyBadge(configured, envName) {
    if (!envName) return `<span class="badge badge-neutral">无需密钥</span>`;
    return configured
      ? `<span class="badge badge-success" title="环境变量 ${esc(envName)} 已配置">已配置</span>`
      : `<span class="badge badge-warn" title="环境变量 ${esc(envName)} 当前为空">未配置</span>`;
  }

  function renderRoleProfileOptions(kind, selectedVal, allowEmptyLabel = "") {
    const profiles = (ui.draft && ui.draft.models && ui.draft.models.profiles) || {};
    const opts = [];
    if (allowEmptyLabel) {
      opts.push(`<option value="" ${!selectedVal ? "selected" : ""}>${esc(allowEmptyLabel)}</option>`);
    }
    for (const [name, prof] of Object.entries(profiles)) {
      if ((prof.kind || "chat") !== kind) continue;
      const svcTag = prof.service ? ` → ${prof.service}` : "（外部）";
      opts.push(
        `<option value="${esc(name)}" ${selectedVal === name ? "selected" : ""}>${esc(name)} · ${esc(prof.model || "未填模型")}${esc(svcTag)}</option>`
      );
    }
    return opts.join("");
  }

  function profileRoleBadges(name) {
    const m = (ui.draft && ui.draft.models) || {};
    const tags = [];
    if (m.solver_text === name) tags.push("纯文本解题");
    if (m.vision === name) tags.push("多模态");
    if (m.embedding === name) tags.push("Embedding");
    return tags;
  }

  function renderModelsTab() {
    const d = ui.draft;
    const m = d.models || { solver_text: "", vision: "", embedding: "", profiles: {} };
    const profiles = m.profiles || {};
    const names = Object.keys(profiles);
    if (!profiles[ui.selectedProfile]) {
      ui.selectedProfile = names[0] || "";
    }
    const sel = ui.selectedProfile;
    const p = profiles[sel] || null;
    const kind = p ? p.kind || "chat" : "chat";

    const profileOptions = names
      .map((name) => {
        const entry = profiles[name] || {};
        const kLabel = (entry.kind || "chat") === "embedding" ? "Embedding" : "Chat";
        const roles = profileRoleBadges(name);
        const suffix = roles.length ? ` [${roles.join(" / ")}]` : "";
        return `<option value="${esc(name)}" ${name === sel ? "selected" : ""}>${esc(name)} (${kLabel})${esc(suffix)}</option>`;
      })
      .join("");

    const extraJson = sel ? (ui.extraBodyText[sel] ?? JSON.stringify((p && p.extra_body) || {}, null, 2)) : "{}";

    return `
      <div class="settings-section">
        <div class="settings-section-head">
          <h3>角色绑定</h3>
          <span class="muted">调用对应角色时按绑定配置发请求；若配置绑定了本地服务则自动启动</span>
        </div>
        <div class="settings-grid-3">
          <div class="settings-field">
            <label>纯文本解题 (solver_text)</label>
            <select data-bind="models.solver_text">
              ${renderRoleProfileOptions("chat", m.solver_text || "")}
            </select>
            <span class="settings-hint">无附图题目使用此模型。</span>
          </div>
          <div class="settings-field">
            <label>多模态 / 识图 (vision)</label>
            <select data-bind="models.vision">
              ${renderRoleProfileOptions("chat", m.vision || "", "（同纯文本解题模型）")}
            </select>
            <span class="settings-hint">有附图解题、VLM 识图与框选精识用此模型。</span>
          </div>
          <div class="settings-field">
            <label>向量检索 (embedding)</label>
            <select data-bind="models.embedding">
              ${renderRoleProfileOptions("embedding", m.embedding || "")}
            </select>
            <span class="settings-hint">知识库建库与混合检索使用此模型。</span>
          </div>
        </div>
      </div>

      <div class="settings-section">
        <div class="settings-section-head">
          <h3>模型 Profile 池</h3>
          <div class="settings-toolbar-group">
            <button type="button" class="btn btn-secondary btn-xs" id="btn-prof-add-chat">+ 新建 Chat</button>
            <button type="button" class="btn btn-secondary btn-xs" id="btn-prof-add-emb">+ 新建 Embedding</button>
            <button type="button" class="btn btn-danger btn-xs" id="btn-prof-del" ${names.length <= 1 ? "disabled" : ""}>删除当前</button>
          </div>
        </div>

        <div class="settings-toolbar-row">
          <label class="inline-control">
            <span>选择编辑:</span>
            <select id="settings-profile-select">${profileOptions}</select>
          </label>
          ${
            sel
              ? `<div class="settings-toolbar-group">
                  ${profileRoleBadges(sel)
                    .map((t) => `<span class="badge badge-info">${esc(t)}</span>`)
                    .join("")}
                </div>`
              : ""
          }
        </div>

        ${
          p
            ? `
          <div class="settings-grid">
            <div class="settings-field">
              <label>模型类型 (kind)</label>
              <select data-prof-field="kind">
                <option value="chat" ${kind === "chat" ? "selected" : ""}>Chat / 多模态对话 (chat)</option>
                <option value="embedding" ${kind === "embedding" ? "selected" : ""}>向量模型 (embedding)</option>
              </select>
            </div>
            <div class="settings-field">
              <label>绑定本地服务 (service)</label>
              <select data-prof-field="service">
                ${renderServiceSelectOptions(p.service || "")}
              </select>
              <span class="settings-hint">在「本地服务」页维护启动命令；接外部/云端时选不绑定。</span>
            </div>
            <div class="settings-field">
              <label>Base URL</label>
              <input type="text" class="mono" data-prof-field="base_url" value="${esc(p.base_url || "")}" />
            </div>
            <div class="settings-field">
              <label>模型名称 (model)</label>
              <input type="text" class="mono" data-prof-field="model" value="${esc(p.model || "")}" />
            </div>
            <div class="settings-field">
              <label><span>API Key 环境变量（可留空）</span>${keyBadge(p.api_key_configured, p.api_key_env)}</label>
              <input type="text" class="mono" data-prof-field="api_key_env" value="${esc(p.api_key_env || "")}" placeholder="如 OPENAI_API_KEY，本地免鉴权可留空" />
            </div>
            <div class="settings-field">
              <label>超时 (秒) / 最大重试</label>
              <div style="display:flex; gap:6px;">
                <input type="number" min="5" step="1" data-prof-field="timeout_sec" data-type="float" value="${esc(p.timeout_sec ?? 120)}" title="timeout_sec" />
                <input type="number" min="0" max="20" step="1" data-prof-field="max_retries" data-type="int" value="${esc(p.max_retries ?? 5)}" title="max_retries" />
              </div>
            </div>
          </div>

          ${
            kind === "chat"
              ? `
            <div class="settings-grid">
              <div class="settings-field">
                <label>Temperature</label>
                <input type="number" min="0" max="2" step="0.05" data-prof-field="temperature" data-type="float" value="${esc(p.temperature ?? 0)}" />
              </div>
              <div class="settings-field">
                <label>Max Tokens</label>
                <input type="number" min="64" step="256" data-prof-field="max_tokens" data-type="int" value="${esc(p.max_tokens ?? 32768)}" />
              </div>
            </div>
            <div class="settings-field">
              <label>Extra Body (JSON)</label>
              <textarea class="mono" data-extra-json="${esc(sel)}" rows="3">${esc(extraJson)}</textarea>
              <span class="settings-hint">附加到 Chat Completions 请求体的 JSON 扩展字段（如 <code>chat_template_kwargs</code>）。</span>
            </div>
          `
              : `
            <div class="settings-grid">
              <div class="settings-field">
                <label>单批最大条数 (batch_size)</label>
                <input type="number" min="1" step="1" data-prof-field="batch_size" data-type="int" value="${esc(p.batch_size ?? 8)}" />
              </div>
              <div class="settings-field">
                <label>单批最大字符数 (max_batch_chars)</label>
                <input type="number" min="256" step="100" data-prof-field="max_batch_chars" data-type="int" value="${esc(p.max_batch_chars ?? 4500)}" />
              </div>
            </div>
          `
          }
        `
            : `<div class="empty-state">暂无模型 Profile，请点击右上角新建。</div>`
        }
      </div>
    `;
  }

  function renderServicesTab() {
    const d = ui.draft;
    const svcs = d.services || {};
    const liveStatuses = (wb().getState() && wb().getState().services) || d.service_statuses || {};
    const names = Object.keys(svcs);

    const cards = names.length
      ? names
          .map((name) => {
            const cfg = svcs[name] || {};
            const st = liveStatuses[name] || { state: "stopped", managed: false, healthy: false };
            const isSaved = Boolean(ui.original && ui.original.services && ui.original.services[name]);
            const isBusy = ui.busyService === name;
            const stateText =
              st.state === "running"
                ? `运行中${st.pid ? ` (PID ${st.pid})` : ""}`
                : st.state === "external"
                  ? "外部运行中"
                  : st.state === "starting"
                    ? "启动中"
                    : st.state === "stopping"
                      ? "停止中"
                      : st.state === "error"
                        ? "异常"
                        : "已停止";

            return `
              <div class="service-card" data-svc-card="${esc(name)}">
                <div class="service-card-head">
                  <div class="service-card-title">
                    <span class="svc-dot ${esc(st.state || "stopped")}"></span>
                    <span>${esc(name)}</span>
                    <span class="badge badge-neutral">${esc(stateText)}</span>
                    ${!isSaved ? `<span class="badge badge-warn">未保存</span>` : ""}
                  </div>
                  <div class="service-card-actions">
                    <button type="button" class="btn btn-ghost btn-xs" data-svc-act="probe" data-svc-name="${esc(name)}" ${!isSaved || isBusy ? "disabled" : ""}>探测</button>
                    <button type="button" class="btn btn-secondary btn-xs" data-svc-act="start" data-svc-name="${esc(name)}" ${!isSaved || isBusy ? "disabled" : ""}>启动</button>
                    <button type="button" class="btn btn-secondary btn-xs" data-svc-act="restart" data-svc-name="${esc(name)}" ${!isSaved || isBusy ? "disabled" : ""}>重启</button>
                    <button type="button" class="btn btn-ghost btn-xs" data-svc-act="stop" data-svc-name="${esc(name)}" ${!isSaved || isBusy ? "disabled" : ""}>停止</button>
                    <button type="button" class="btn btn-ghost btn-xs" data-svc-act="logs" data-svc-name="${esc(name)}" ${!isSaved ? "disabled" : ""}>日志</button>
                    <button type="button" class="btn btn-danger btn-xs" data-svc-del="${esc(name)}">删除</button>
                  </div>
                </div>
                ${st.error ? `<div class="settings-hint" style="color: var(--danger);">${esc(st.error)}</div>` : ""}
                <div class="settings-field">
                  <label>启动命令 (start_command)</label>
                  <textarea class="mono" rows="3" data-svc-name="${esc(name)}" data-svc-field="start_command">${esc(cfg.start_command || "")}</textarea>
                </div>
                <div class="settings-grid">
                  <div class="settings-field">
                    <label>健康检查地址 (health_url)</label>
                    <input type="text" class="mono" data-svc-name="${esc(name)}" data-svc-field="health_url" value="${esc(cfg.health_url || "")}" />
                  </div>
                  <div class="settings-field">
                    <label>自定义停止命令 (stop_command，可留空)</label>
                    <input type="text" class="mono" data-svc-name="${esc(name)}" data-svc-field="stop_command" value="${esc(cfg.stop_command || "")}" />
                  </div>
                </div>
                <div class="settings-grid-3">
                  <div class="settings-field">
                    <label>启动超时 (秒)</label>
                    <input type="number" min="1" step="1" data-svc-name="${esc(name)}" data-svc-field="startup_timeout_sec" data-type="float" value="${esc(cfg.startup_timeout_sec ?? 180)}" />
                  </div>
                  <div class="settings-field">
                    <label>停止超时 (秒)</label>
                    <input type="number" min="1" step="1" data-svc-name="${esc(name)}" data-svc-field="shutdown_timeout_sec" data-type="float" value="${esc(cfg.shutdown_timeout_sec ?? 20)}" />
                  </div>
                  <div class="settings-field">
                    <label>GPU 调度</label>
                    <label class="settings-check" style="margin-top: 4px;">
                      <input type="checkbox" data-svc-name="${esc(name)}" data-svc-field="exclusive_gpu" ${cfg.exclusive_gpu ? "checked" : ""} />
                      <span>独占 GPU（切换前停互斥服务）</span>
                    </label>
                  </div>
                </div>
              </div>
            `;
          })
          .join("")
      : `<div class="empty-state">尚未配置本地服务，点击右上角「+ 新增服务」添加。</div>`;

    return `
      <div class="settings-section">
        <div class="settings-section-head">
          <h3>本地模型服务 (services)</h3>
          <div class="settings-toolbar-group">
            <button type="button" class="btn btn-secondary btn-xs" id="btn-svc-add">+ 新增服务</button>
          </div>
        </div>
        <div class="settings-hint">本地服务与模型调用完全解耦：在这里定义进程启动命令，然后在「模型配置」中按需绑定即可。修改启动命令后需先「保存并应用」，再对运行中的服务点「重启」。</div>
        ${cards}
      </div>
    `;
  }

  function activePyLibCatalog() {
    const curExe = String(
      (ui.draft && ui.draft.tools && ui.draft.tools.python_calc && ui.draft.tools.python_calc.python_executable) || ""
    ).trim();
    if (ui.pyProbe && Array.isArray(ui.pyProbe.library_catalog) && ui.pyProbe.python_executable === curExe) {
      return ui.pyProbe.library_catalog;
    }
    return Array.isArray(ui.draft && ui.draft.python_calc_library_catalog)
      ? ui.draft.python_calc_library_catalog
      : [];
  }

  function renderToolsTab() {
    const d = ui.draft;
    const tools = d.tools || {};
    const sk = tools.search_knowledge || {};
    const pc = tools.python_calc || {};
    if (!Array.isArray(pc.custom_injections)) pc.custom_injections = [];
    const skEnabled = Boolean(sk.enabled);
    const pcMode = pc.enabled === "auto" || pc.enabled === "always" ? pc.enabled : "off";
    const pcDotState = pcMode === "always" ? "running" : pcMode === "auto" ? "starting" : "stopped";
    const pcBadgeText =
      pcMode === "always" ? "始终暴露" : pcMode === "auto" ? "自动按需门控" : "已关闭";
    const extraKwStr = Array.isArray(pc.gate_extra_keywords)
      ? pc.gate_extra_keywords.join(", ")
      : "";

    const envs = Array.isArray(d.python_calc_environments) ? d.python_calc_environments : [];
    const curExe = String(pc.python_executable || "").trim();
    const matchedEnv = envs.some((ev) => ev && ev.executable === curExe);
    const selectVal = ui.pyEnvCustomMode || (curExe && !matchedEnv) ? "__custom__" : curExe;
    const envOptions = [
      `<option value="" ${selectVal === "" ? "selected" : ""}>当前 tome 运行环境（默认）</option>`,
      ...envs
        .filter((ev) => ev && !ev.is_current)
        .map(
          (ev) =>
            `<option value="${esc(ev.executable)}" ${selectVal === ev.executable ? "selected" : ""}>${esc(ev.label)} (${esc(ev.executable)})</option>`
        ),
      `<option value="__custom__" ${selectVal === "__custom__" ? "selected" : ""}>自定义解释器路径…</option>`,
    ].join("");

    let envStatusHtml = "";
    if (ui.pyProbe.loading) {
      envStatusHtml = `<span class="badge badge-neutral">正在探测环境…</span>`;
    } else if (ui.pyProbe.error) {
      envStatusHtml = `<span class="settings-lib-badge missing" title="${esc(ui.pyProbe.error)}">探测失败: ${esc(ui.pyProbe.error)}</span>`;
    } else if (ui.pyProbe.hasProbed && ui.pyProbe.python_version) {
      envStatusHtml = `<span class="settings-lib-badge ok" title="${esc(ui.pyProbe.python_executable)}">Python ${esc(ui.pyProbe.python_version)} · 已检验</span>`;
    } else if (curExe) {
      envStatusHtml = `<span class="settings-lib-badge pending">待检验</span>`;
    }

    const selectedLibs = new Set(Array.isArray(pc.libraries) ? pc.libraries : []);
    const libCatalog = activePyLibCatalog();
    const unprobedExternal = Boolean(curExe && !ui.pyProbe.hasProbed && !ui.pyProbe.error);
    const libItemsHtml = libCatalog
      .map((lib) => {
        const installed = unprobedExternal ? true : Boolean(lib.installed);
        const checked = installed && selectedLibs.has(lib.name);
        const aliasText = Array.isArray(lib.aliases) && lib.aliases.length
          ? lib.aliases.join("/")
          : lib.name;
        const badgeClass = unprobedExternal ? "pending" : installed ? "ok" : "missing";
        const badgeText = unprobedExternal
          ? "待检验"
          : installed
            ? `v${lib.version || "installed"}`
            : "未安装";
        const apiHintHtml = lib.api_hint
          ? `<div class="settings-hint mono">${esc(lib.api_hint)}</div>`
          : "";
        return `
          <label class="settings-lib-item ${installed ? "" : "unavailable"}">
            <input type="checkbox"
                   data-bind-lib="tools.python_calc.libraries"
                   data-lib-name="${esc(lib.name)}"
                   ${checked ? "checked" : ""}
                   ${installed ? "" : "disabled"} />
            <div class="settings-lib-meta">
              <div class="settings-lib-title">
                <strong>${esc(lib.name)}</strong>
                <span class="mono settings-lib-alias">${esc(aliasText)}</span>
                <span class="settings-lib-badge ${badgeClass}">${esc(badgeText)}</span>
              </div>
              <div class="settings-hint">${esc(lib.description || "")}</div>
              ${apiHintHtml}
            </div>
          </label>
        `;
      })
      .join("");

    const probeResultsByIdx = new Map();
    for (const r of ui.pyProbe.custom_results || []) {
      if (r && typeof r.index === "number") probeResultsByIdx.set(r.index, r);
    }

    const customRowsHtml = pc.custom_injections.length
      ? pc.custom_injections
          .map((item, idx) => {
            const kind = item.kind === "symbol" ? "symbol" : "module";
            const pr = probeResultsByIdx.get(idx);
            let stClass = "pending";
            let stLabel = "待检验";
            let stDetail = "";
            if (pr && pr.target === String(item.target || "").trim() && pr.kind === kind) {
              stDetail = pr.detail || "";
              if (pr.status === "ok") {
                stClass = "ok";
                stLabel = "✓ 可用";
              } else if (pr.status === "blocked") {
                stClass = "blocked";
                stLabel = "⛔ 安全拦截";
              } else if (pr.status === "missing_module") {
                stClass = "missing";
                stLabel = "✗ 模块缺失";
              } else if (pr.status === "missing_symbol") {
                stClass = "missing";
                stLabel = "✗ 符号缺失";
              } else {
                stClass = "missing";
                stLabel = "✗ 异常";
              }
            }
            const targetPlaceholder =
              kind === "symbol"
                ? "如 networkx.immediate_dominators"
                : "如 scipy.optimize 或 sympy.ntheory";
            return `
              <div class="injection-row" data-inj-idx="${idx}">
                <div class="injection-row-main">
                  <select data-inj-field="kind" data-inj-idx="${idx}">
                    <option value="module" ${kind === "module" ? "selected" : ""}>模块</option>
                    <option value="symbol" ${kind === "symbol" ? "selected" : ""}>函数/符号</option>
                  </select>
                  <input type="text" class="mono" data-inj-field="target" data-inj-idx="${idx}" value="${esc(item.target || "")}" placeholder="${esc(targetPlaceholder)}" />
                  <input type="text" class="mono" data-inj-field="alias" data-inj-idx="${idx}" value="${esc(item.alias || "")}" placeholder="别名 (可选)" />
                  <input type="text" data-inj-field="hint" data-inj-idx="${idx}" value="${esc(item.hint || "")}" placeholder="签名/用途提示 (同步给模型)" />
                  <span class="settings-lib-badge injection-status ${stClass}" title="${esc(stDetail)}">${esc(stLabel)}</span>
                  <button type="button" class="btn btn-danger btn-xs" data-inj-del="${idx}">删除</button>
                </div>
                ${stDetail ? `<div class="injection-detail ${stClass === "ok" ? "muted" : ""}">${esc(stDetail)}</div>` : ""}
              </div>
            `;
          })
          .join("")
      : `<div class="settings-hint">尚未添加自定义注入项。点击「+ 添加模块」「+ 添加函数」或「浏览模块函数」从当前环境挑选。</div>`;

    const sb = ui.symbolBrowser;
    const quickMods = [
      "math",
      "statistics",
      "itertools",
      "numpy",
      "numpy.linalg",
      "sympy",
      "networkx",
      "scipy.optimize",
      "scipy.stats",
    ];
    const quickModChips = quickMods
      .map(
        (m) =>
          `<button type="button" class="btn btn-ghost btn-xs mono" data-sb-mod="${esc(m)}">${esc(m)}</button>`
      )
      .join("");
    const sbRowsHtml = sb.loading
      ? `<div class="settings-hint">正在读取模块导出符号…</div>`
      : sb.error
        ? `<div class="settings-hint" style="color: var(--danger);">${esc(sb.error)}</div>`
        : sb.symbols.length
          ? sb.symbols
              .map((sym) => {
                const fullTarget = `${sb.module}.${sym.name}`;
                const alreadyAdded = pc.custom_injections.some(
                  (it) => it && it.kind === "symbol" && it.target === fullTarget
                );
                return `
                  <div class="sb-item">
                    <div class="sb-item-meta">
                      <div class="sb-item-title">
                        <span class="settings-lib-badge pending">${esc(sym.kind)}</span>
                        <span class="mono"><strong>${esc(sym.name)}</strong>${esc(sym.signature || "")}</span>
                      </div>
                      ${sym.doc ? `<div class="settings-hint">${esc(sym.doc)}</div>` : ""}
                    </div>
                    <button type="button" class="btn ${alreadyAdded ? "btn-ghost" : "btn-secondary"} btn-xs"
                            data-sb-inject="${esc(sym.name)}"
                            data-sb-sig="${esc(sym.signature || "")}"
                            ${alreadyAdded ? "disabled" : ""}>${alreadyAdded ? "已添加" : "+ 注入"}</button>
                  </div>
                `;
              })
              .join("")
          : `<div class="settings-hint">点击「查询」加载模块中的安全公开符号。</div>`;

    const symbolBrowserHtml = sb.open
      ? `
        <div class="symbol-browser">
          <div class="settings-toolbar-row">
            <strong>浏览模块函数 / 符号</strong>
            <button type="button" class="btn btn-ghost btn-xs" id="btn-sb-close">收起</button>
          </div>
          <div class="sb-chips">${quickModChips}</div>
          <div class="sb-controls">
            <input type="text" class="mono" id="sb-module-input" value="${esc(sb.module)}" placeholder="模块名，如 networkx 或 sympy.ntheory" />
            <input type="text" id="sb-query-input" value="${esc(sb.query)}" placeholder="按名称筛选（可选，如 dom）" />
            <button type="button" class="btn btn-secondary btn-xs" id="btn-sb-query" ${sb.loading ? "disabled" : ""}>查询</button>
          </div>
          ${sb.version ? `<div class="settings-hint">模块 <code>${esc(sb.module)}</code> v${esc(sb.version)} · 共 ${sb.total} 项${sb.truncated ? "（已截断显示前 " + sb.symbols.length + " 项）" : ""}</div>` : ""}
          <div class="sb-list">${sbRowsHtml}</div>
        </div>
      `
      : "";

    return `
      <div class="settings-section">
        <div class="settings-section-head">
          <h3>工具配置（当前知识库: ${esc(d.kb_name)}）</h3>
          <span class="muted">写入 kb/${esc(d.kb_name)}/profile.yaml · 与「本地服务」一致的卡片配置模型 · 保存后立即热刷新</span>
        </div>

        <div class="tool-card">
          <div class="service-card-head">
            <div class="service-card-title">
              <span class="svc-dot ${skEnabled ? "running" : "stopped"}"></span>
              <span>知识库检索 (search_knowledge)</span>
              <span class="badge ${skEnabled ? "badge-success" : "badge-neutral"}">${skEnabled ? "已启用" : "已关闭"}</span>
            </div>
            <div class="service-card-actions">
              <select data-bind="tools.search_knowledge.enabled" data-type="bool" aria-label="知识库检索工具策略">
                <option value="true" ${skEnabled ? "selected" : ""}>启用</option>
                <option value="false" ${!skEnabled ? "selected" : ""}>关闭</option>
              </select>
            </div>
          </div>
          <div class="settings-grid">
            <div class="settings-field">
              <label>检索默认返回条数 (default_top_k)</label>
              <input type="number" min="1" max="50" step="1" data-bind="tools.search_knowledge.default_top_k" data-type="int" value="${esc(sk.default_top_k ?? 5)}" />
            </div>
            <div class="settings-field">
              <label>检索最大返回条数 (max_top_k)</label>
              <input type="number" min="1" max="50" step="1" data-bind="tools.search_knowledge.max_top_k" data-type="int" value="${esc(sk.max_top_k ?? 12)}" />
            </div>
          </div>
        </div>

        <div class="tool-card">
          <div class="service-card-head">
            <div class="service-card-title">
              <span class="svc-dot ${pcDotState}"></span>
              <span>受控 Python 计算 (python_calc)</span>
              <span class="badge ${pcMode === "off" ? "badge-neutral" : "badge-info"}">${esc(pcBadgeText)}</span>
            </div>
            <div class="service-card-actions">
              <select data-bind="tools.python_calc.enabled" aria-label="受控 Python 计算策略">
                <option value="off" ${pcMode === "off" ? "selected" : ""}>关闭 (off)</option>
                <option value="auto" ${pcMode === "auto" ? "selected" : ""}>自动按需门控 (auto，推荐)</option>
                <option value="always" ${pcMode === "always" ? "selected" : ""}>始终暴露 (always)</option>
              </select>
              <button type="button" class="btn btn-secondary btn-xs" id="btn-pycalc-probe" ${ui.pyProbe.loading ? "disabled" : ""}>${ui.pyProbe.loading ? "检验中…" : "检验环境与注入项"}</button>
            </div>
          </div>

          <div class="pycalc-subblock">
            <div class="settings-toolbar-row">
              <strong>Python 执行环境与沙箱配额</strong>
              ${envStatusHtml}
            </div>
            <div class="settings-grid">
              <div class="settings-field">
                <label>选择执行环境</label>
                <select id="pycalc-env-select">${envOptions}</select>
              </div>
              <div class="settings-field">
                <label>解释器路径（留空 = 当前 tome 环境）</label>
                <input type="text" class="mono" data-bind="tools.python_calc.python_executable" value="${esc(curExe)}" placeholder="留空使用当前 Python 环境，或输入解释器绝对路径" />
              </div>
            </div>
            <div class="settings-grid">
              <div class="settings-field">
                <label>单题最多成功调用次数 (max_calls)</label>
                <input type="number" min="1" max="20" step="1" data-bind="tools.python_calc.max_calls" data-type="int" value="${esc(pc.max_calls ?? 2)}" />
              </div>
              <div class="settings-field">
                <label>单次超时秒数 (timeout_sec)</label>
                <input type="number" min="1" max="30" step="0.5" data-bind="tools.python_calc.timeout_sec" data-type="float" value="${esc(pc.timeout_sec ?? 5.0)}" />
              </div>
              <div class="settings-field">
                <label>子进程内存上限 MB (memory_limit_mb)</label>
                <input type="number" min="256" max="4096" step="64" data-bind="tools.python_calc.memory_limit_mb" data-type="int" value="${esc(pc.memory_limit_mb ?? 1024)}" />
              </div>
              <div class="settings-field">
                <label>单次输出字符上限 (max_output_chars)</label>
                <input type="number" min="200" max="8000" step="100" data-bind="tools.python_calc.max_output_chars" data-type="int" value="${esc(pc.max_output_chars ?? 2000)}" />
              </div>
              <div class="settings-field span-2">
                <label>自动门控额外触发词（逗号分隔，可留空）</label>
                <input type="text" data-bind-csv="tools.python_calc.gate_extra_keywords" value="${esc(extraKwStr)}" placeholder="例如: 带宽, 吞吐量, FLOPS" />
              </div>
            </div>
          </div>

          <div class="pycalc-subblock">
            <div class="settings-toolbar-row">
              <strong>基础计算库（快速选择）</strong>
              <div class="pycalc-preset-bar">
                <button type="button" class="btn btn-ghost btn-xs" data-pylib-preset="stdlib">仅标准库</button>
                <button type="button" class="btn btn-ghost btn-xs" data-pylib-preset="core">数理常用</button>
                <button type="button" class="btn btn-ghost btn-xs" data-pylib-preset="all">全选已安装</button>
              </div>
            </div>
            <div class="settings-lib-grid">${libItemsHtml}</div>
            <div class="settings-hint">标准库（math/fractions/decimal/statistics/itertools/struct 等）与 IEEE binary32/位运算 helper 始终预注入；代码内仅允许白名单内预注入模块/符号的 import。</div>
          </div>

          <div class="pycalc-subblock">
            <div class="settings-toolbar-row">
              <strong>自定义注入（模块 / 函数）</strong>
              <div class="settings-toolbar-group">
                <button type="button" class="btn btn-secondary btn-xs" id="btn-inj-add-module">+ 添加模块</button>
                <button type="button" class="btn btn-secondary btn-xs" id="btn-inj-add-symbol">+ 添加函数</button>
                <button type="button" class="btn btn-secondary btn-xs" id="btn-sb-toggle">${sb.open ? "收起符号浏览" : "浏览模块函数"}</button>
                <button type="button" class="btn btn-ghost btn-xs" id="btn-inj-probe" ${ui.pyProbe.loading ? "disabled" : ""}>检验全部</button>
              </div>
            </div>
            <div class="settings-hint">所有自定义注入项仍受安全门控保护：禁止系统/网络/I/O/反射模块黑名单、禁止 dunder 与 read_/write_ 属性，并在独立子进程资源限额与 audit hook 下执行。</div>
            ${symbolBrowserHtml}
            <div class="injection-list">${customRowsHtml}</div>
          </div>
        </div>
      </div>
    `;
  }

  function renderSolverKbTab() {
    const d = ui.draft;
    const agent = d.agent || {};
    const ret = d.retrieval || {};

    return `
      <div class="settings-section">
        <div class="settings-section-head">
          <h3>解题 Agent 预算与提示词（当前知识库: ${esc(d.kb_name)}）</h3>
          <span class="muted">写入 kb/${esc(d.kb_name)}/profile.yaml</span>
        </div>
        <div class="settings-grid-3">
          <div class="settings-field">
            <label>最大工具轮次 (max_tool_rounds)</label>
            <input type="number" min="0" max="20" step="1" data-bind="agent.max_tool_rounds" data-type="int" value="${esc(agent.max_tool_rounds ?? 4)}" />
          </div>
          <div class="settings-field">
            <label>单题时间预算 (秒，0=关闭)</label>
            <input type="number" min="0" step="5" data-bind="agent.time_budget_sec" data-type="float" value="${esc(agent.time_budget_sec ?? 200)}" />
          </div>
          <div class="settings-field">
            <label>收尾预留时间 (秒)</label>
            <input type="number" min="0" step="5" data-bind="agent.wrapup_reserve_sec" data-type="float" value="${esc(agent.wrapup_reserve_sec ?? 40)}" />
          </div>
        </div>
        <div class="settings-field">
          <label>选择题附加系统提示词 (choice_system_prompt，可留空)</label>
          <textarea data-bind="agent.choice_system_prompt" rows="2" placeholder="可选：补充该学科特有的审题提醒">${esc(agent.choice_system_prompt || "")}</textarea>
        </div>
        <div class="settings-field">
          <label>简答题附加系统提示词 (open_system_prompt，可留空)</label>
          <textarea data-bind="agent.open_system_prompt" rows="2" placeholder="可选：补充开放题作答要求">${esc(agent.open_system_prompt || "")}</textarea>
        </div>
      </div>

      <div class="settings-section">
        <div class="settings-section-head">
          <h3>RAG 混合检索参数（当前知识库: ${esc(d.kb_name)}）</h3>
          <span class="muted">写入 kb/${esc(d.kb_name)}/profile.yaml</span>
        </div>
        <div class="settings-grid">
          <label class="settings-check">
            <input type="checkbox" data-bind="retrieval.prefetch_enabled" ${ret.prefetch_enabled ? "checked" : ""} />
            <span>启用题前自动预检 (prefetch_enabled)</span>
          </label>
          <label class="settings-check">
            <input type="checkbox" data-bind="retrieval.per_option_prefetch" ${ret.per_option_prefetch ? "checked" : ""} />
            <span>按选项独立预检 (per_option_prefetch)</span>
          </label>
        </div>
        <div class="settings-grid-3">
          <div class="settings-field">
            <label>预检 Top-K</label>
            <input type="number" min="1" max="50" step="1" data-bind="retrieval.prefetch_top_k" data-type="int" value="${esc(ret.prefetch_top_k ?? 8)}" />
          </div>
          <div class="settings-field">
            <label>预检字符预算</label>
            <input type="number" min="200" step="200" data-bind="retrieval.prefetch_char_budget" data-type="int" value="${esc(ret.prefetch_char_budget ?? 6000)}" />
          </div>
          <div class="settings-field">
            <label>工具检索字符预算</label>
            <input type="number" min="200" step="200" data-bind="retrieval.tool_char_budget" data-type="int" value="${esc(ret.tool_char_budget ?? 4000)}" />
          </div>
          <div class="settings-field">
            <label>单片段最大字符</label>
            <input type="number" min="100" step="100" data-bind="retrieval.per_snippet_chars" data-type="int" value="${esc(ret.per_snippet_chars ?? 1000)}" />
          </div>
          <div class="settings-field">
            <label>RRF K 值</label>
            <input type="number" min="1" step="1" data-bind="retrieval.rrf_k" data-type="int" value="${esc(ret.rrf_k ?? 40)}" />
          </div>
          <div class="settings-field">
            <label>Dense / Lexical 权重</label>
            <div style="display:flex; gap:6px;">
              <input type="number" min="0" step="0.05" data-bind="retrieval.dense_weight" data-type="float" value="${esc(ret.dense_weight ?? 1.15)}" title="dense_weight" />
              <input type="number" min="0" step="0.05" data-bind="retrieval.lexical_weight" data-type="float" value="${esc(ret.lexical_weight ?? 1.0)}" title="lexical_weight" />
            </div>
          </div>
        </div>
      </div>
    `;
  }

  function renderGeneralTab() {
    const d = ui.draft;
    const exam = d.exam || {};
    const ocr = d.ocr || {};

    return `
      <div class="settings-section">
        <div class="settings-section-head">
          <h3>工作台运行偏好</h3>
          <span class="muted">保存后立即生效</span>
        </div>
        <div class="settings-grid">
          <div class="settings-field">
            <label>默认批量识图方式</label>
            <select data-bind="ocr.default_backend">
              <option value="cpu" ${ocr.default_backend === "cpu" ? "selected" : ""}>CPU 极速扫（RapidOCR，约 2 秒/页）</option>
              <option value="vlm" ${ocr.default_backend === "vlm" ? "selected" : ""}>多模态模型整页识图（使用模型配置中的 vision）</option>
            </select>
            <span class="settings-hint">原图局部框选精识始终调用「模型配置」中的多模态模型。</span>
          </div>
          <div class="settings-field">
            <label>图片缩放最大边长 (px)</label>
            <input type="number" min="512" max="8192" step="64" data-bind="ocr.max_image_side" data-type="int" value="${esc(ocr.max_image_side ?? 2048)}" />
            <span class="settings-hint">上传照片送入 OCR 或多模态模型前的最大边长上限。</span>
          </div>
          <div class="settings-field">
            <label>并发答题数 (concurrency)</label>
            <input type="number" min="1" max="16" step="1" data-bind="exam.concurrency" data-type="int" value="${esc(exam.concurrency ?? 1)}" />
            <span class="settings-hint">本地单槽模型保持 1；使用云端接口时可按需提高。</span>
          </div>
          <div class="settings-field">
            <label>流水线行为</label>
            <label class="settings-check">
              <input type="checkbox" data-bind="exam.auto_switch_after_ocr" ${exam.auto_switch_after_ocr ? "checked" : ""} />
              <span>批量 OCR 结束后自动预热推理服务</span>
            </label>
            <label class="settings-check">
              <input type="checkbox" data-bind="stream_solve" ${d.stream_solve ? "checked" : ""} />
              <span>推理过程实时流式输出（SSE）</span>
            </label>
          </div>
        </div>
      </div>

      <div class="settings-section">
        <div class="settings-section-head">
          <h3>Web 服务监听</h3>
          <span class="muted">修改后需重启 tome exam 生效</span>
        </div>
        <div class="settings-grid">
          <div class="settings-field">
            <label>监听地址 (exam.host)</label>
            <input type="text" class="mono" data-bind="exam.host" value="${esc(exam.host || "127.0.0.1")}" />
          </div>
          <div class="settings-field">
            <label>监听端口 (exam.port)</label>
            <input type="number" min="1" max="65535" step="1" data-bind="exam.port" data-type="int" value="${esc(exam.port ?? 8765)}" />
          </div>
        </div>
      </div>

      <div class="settings-paths">
        <div><strong>全局配置:</strong> ${esc(d.config_path || "（当前会话未绑定 config.yaml）")}</div>
        <div><strong>当前 KB 配置:</strong> ${esc(d.kb_profile_path || "（未找到 profile.yaml）")}</div>
      </div>
    `;
  }

  function renderBody() {
    if (!ui.draft) return;
    $("settings-kb-tag").textContent = `KB: ${ui.draft.kb_name}`;
    document.querySelectorAll(".settings-tab").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.settingsTab === ui.tab);
    });

    const body = $("settings-body");
    if (ui.tab === "models") body.innerHTML = renderModelsTab();
    else if (ui.tab === "services") body.innerHTML = renderServicesTab();
    else if (ui.tab === "tools") body.innerHTML = renderToolsTab();
    else if (ui.tab === "solver_kb") body.innerHTML = renderSolverKbTab();
    else if (ui.tab === "general") body.innerHTML = renderGeneralTab();

    const saveBtn = $("btn-settings-save");
    saveBtn.disabled = ui.saving;
    saveBtn.textContent = ui.saving ? "保存中…" : "保存并应用";
  }

  function setByPath(obj, path, value) {
    const parts = path.split(".");
    let cur = obj;
    for (let i = 0; i < parts.length - 1; i++) {
      const k = parts[i];
      if (!cur[k] || typeof cur[k] !== "object") cur[k] = {};
      cur = cur[k];
    }
    cur[parts[parts.length - 1]] = value;
  }

  function parseInputValue(el) {
    if (el.type === "checkbox") return Boolean(el.checked);
    const dtype = el.dataset.type;
    if (dtype === "bool") return el.value === "true";
    if (dtype === "int") {
      const n = parseInt(el.value, 10);
      return Number.isNaN(n) ? el.value : n;
    }
    if (dtype === "float") {
      const n = parseFloat(el.value);
      return Number.isNaN(n) ? el.value : n;
    }
    return el.value;
  }

  function handleBodyInput(e) {
    if (!ui.draft) return;
    const target = e.target;

    if (target.id === "settings-profile-select") {
      ui.selectedProfile = target.value;
      renderBody();
      return;
    }

    if (target.id === "pycalc-env-select") {
      const val = target.value;
      if (val === "__custom__") {
        ui.pyEnvCustomMode = true;
      } else {
        ui.pyEnvCustomMode = false;
        setByPath(ui.draft, "tools.python_calc.python_executable", val);
        ui.pyProbe = {
          loading: false,
          error: "",
          python_executable: val,
          python_version: "",
          library_catalog: val ? null : (Array.isArray(ui.draft.python_calc_library_catalog) ? ui.draft.python_calc_library_catalog : null),
          custom_results: [],
          hasProbed: false,
        };
        markDirty();
      }
      renderBody();
      return;
    }

    if (target.id === "sb-module-input") {
      ui.symbolBrowser.module = target.value;
      return;
    }
    if (target.id === "sb-query-input") {
      ui.symbolBrowser.query = target.value;
      return;
    }

    if (target.dataset.injField !== undefined && target.dataset.injIdx !== undefined) {
      const idx = parseInt(target.dataset.injIdx, 10);
      const field = target.dataset.injField;
      const list = ui.draft.tools && ui.draft.tools.python_calc && ui.draft.tools.python_calc.custom_injections;
      if (Array.isArray(list) && list[idx]) {
        list[idx][field] = target.value;
        markDirty();
        if (field === "kind") renderBody();
      }
      return;
    }

    if (target.dataset.bind) {
      setByPath(ui.draft, target.dataset.bind, parseInputValue(target));
      markDirty();
      if (target.dataset.bind === "tools.python_calc.python_executable") {
        ui.pyProbe.hasProbed = false;
        ui.pyProbe.error = "";
        ui.pyProbe.python_version = "";
        ui.pyProbe.custom_results = [];
        return;
      }
      if (
        target.dataset.bind.startsWith("models.") ||
        target.dataset.bind === "tools.search_knowledge.enabled" ||
        target.dataset.bind === "tools.python_calc.enabled"
      ) {
        renderBody();
      }
      return;
    }

    if (target.dataset.bindCsv) {
      const list = target.value
        .split(/[,，\n]+/)
        .map((s) => s.trim())
        .filter(Boolean);
      setByPath(ui.draft, target.dataset.bindCsv, list);
      markDirty();
      return;
    }

    if (target.dataset.bindLib) {
      const path = target.dataset.bindLib;
      const body = $("settings-body");
      const checkedLibs = Array.from(
        body.querySelectorAll(`input[data-bind-lib="${path}"]:checked`)
      )
        .map((el) => el.dataset.libName)
        .filter(Boolean);
      setByPath(ui.draft, path, checkedLibs);
      markDirty();
      return;
    }

    if (target.dataset.profField && ui.selectedProfile) {
      const prof = ui.draft.models.profiles[ui.selectedProfile];
      if (prof) {
        const field = target.dataset.profField;
        const val = parseInputValue(target);
        prof[field] = val;
        if (field === "kind") {
          if (val === "chat") {
            prof.temperature = prof.temperature ?? 0.0;
            prof.max_tokens = prof.max_tokens ?? 32768;
            prof.extra_body = prof.extra_body || {};
            ui.extraBodyText[ui.selectedProfile] = JSON.stringify(prof.extra_body, null, 2);
          } else {
            prof.batch_size = prof.batch_size ?? 8;
            prof.max_batch_chars = prof.max_batch_chars ?? 4500;
          }
          renderBody();
        }
        markDirty();
      }
      return;
    }

    if (target.dataset.svcField && target.dataset.svcName) {
      const svc = ui.draft.services[target.dataset.svcName];
      if (svc) {
        svc[target.dataset.svcField] = parseInputValue(target);
        markDirty();
      }
      return;
    }

    if (target.dataset.extraJson) {
      ui.extraBodyText[target.dataset.extraJson] = target.value;
      markDirty();
    }
  }

  function addProfile(kind) {
    const placeholder = kind === "embedding" ? "openai-embedding" : "cloud-chat";
    const raw = window.prompt(`请输入新 ${kind} Profile 名称（不含空格，例如 ${placeholder}）：`);
    if (!raw) return;
    const name = raw.trim();
    if (!name || /\s/.test(name)) {
      setStatus("Profile 名称不能为空且不能包含空格", "error");
      return;
    }
    if (ui.draft.models.profiles[name]) {
      setStatus(`Profile '${name}' 已存在`, "error");
      return;
    }
    if (kind === "embedding") {
      ui.draft.models.profiles[name] = {
        kind: "embedding",
        base_url: "http://127.0.0.1:3034/v1",
        model: "",
        api_key_env: "",
        service: "",
        batch_size: 8,
        max_batch_chars: 4500,
        timeout_sec: 180,
        max_retries: 3,
      };
    } else {
      ui.draft.models.profiles[name] = {
        kind: "chat",
        base_url: "http://localhost:8800/v1",
        model: "",
        api_key_env: "OPENAI_API_KEY",
        service: "",
        timeout_sec: 120,
        temperature: 0.0,
        max_tokens: 32768,
        max_retries: 5,
        extra_body: {},
      };
      ui.extraBodyText[name] = "{}";
    }
    ui.selectedProfile = name;
    markDirty();
    renderBody();
  }

  async function runPyCalcProbe() {
    if (!ui.draft || ui.pyProbe.loading) return;
    const pc = (ui.draft.tools && ui.draft.tools.python_calc) || {};
    ui.pyProbe.loading = true;
    ui.pyProbe.error = "";
    setStatus("正在检验 Python 执行环境与注入项…", "dirty");
    renderBody();
    try {
      const resp = await wb().api("POST", "/api/tools/python-calc/probe", {
        python_executable: pc.python_executable || "",
        libraries: Array.isArray(pc.libraries) ? pc.libraries : [],
        custom_injections: Array.isArray(pc.custom_injections) ? pc.custom_injections : [],
      });
      ui.pyProbe = {
        loading: false,
        error: "",
        python_executable: resp.python_executable || pc.python_executable || "",
        python_version: resp.python_version || "",
        library_catalog: Array.isArray(resp.library_catalog) ? resp.library_catalog : null,
        custom_results: Array.isArray(resp.custom_results) ? resp.custom_results : [],
        hasProbed: true,
      };
      const results = ui.pyProbe.custom_results;
      const badCount = results.filter((r) => r && r.status !== "ok").length;
      if (badCount > 0) {
        setStatus(`环境探测完成（Python ${resp.python_version || "?"}），有 ${badCount} 个自定义注入项未通过检验`, "error");
      } else {
        setStatus(`环境探测通过（Python ${resp.python_version || "?"}），所有注入项可用`, "ok");
      }
    } catch (err) {
      ui.pyProbe.loading = false;
      ui.pyProbe.hasProbed = false;
      ui.pyProbe.error = err.message;
      setStatus(`环境探测失败: ${err.message}`, "error");
    } finally {
      renderBody();
    }
  }

  async function runSymbolBrowserQuery() {
    if (!ui.draft || ui.symbolBrowser.loading) return;
    const modName = String(ui.symbolBrowser.module || "").trim();
    if (!modName) {
      ui.symbolBrowser.error = "请输入模块名，如 networkx 或 numpy.linalg";
      renderBody();
      return;
    }
    const pc = (ui.draft.tools && ui.draft.tools.python_calc) || {};
    ui.symbolBrowser.loading = true;
    ui.symbolBrowser.error = "";
    renderBody();
    try {
      const resp = await wb().api("POST", "/api/tools/python-calc/inspect-module", {
        python_executable: pc.python_executable || "",
        module: modName,
        query: String(ui.symbolBrowser.query || "").trim(),
        limit: 80,
      });
      ui.symbolBrowser.module = resp.module || modName;
      ui.symbolBrowser.version = resp.version || "";
      ui.symbolBrowser.total = Number(resp.total || 0);
      ui.symbolBrowser.truncated = Boolean(resp.truncated);
      ui.symbolBrowser.symbols = Array.isArray(resp.symbols) ? resp.symbols : [];
    } catch (err) {
      ui.symbolBrowser.symbols = [];
      ui.symbolBrowser.version = "";
      ui.symbolBrowser.total = 0;
      ui.symbolBrowser.truncated = false;
      ui.symbolBrowser.error = err.message;
    } finally {
      ui.symbolBrowser.loading = false;
      renderBody();
    }
  }

  async function handleBodyClick(e) {
    if (!ui.draft) return;
    const btn = e.target.closest("button");
    if (!btn) return;

    if (btn.id === "btn-pycalc-probe" || btn.id === "btn-inj-probe") {
      await runPyCalcProbe();
      return;
    }

    if (btn.dataset.pylibPreset) {
      const preset = btn.dataset.pylibPreset;
      const catalog = activePyLibCatalog();
      const installedNames = catalog
        .filter((item) => item && (Boolean(item.installed) || (ui.draft.tools.python_calc.python_executable && !ui.pyProbe.hasProbed)))
        .map((item) => item.name);
      let next = [];
      if (preset === "stdlib") {
        next = [];
      } else if (preset === "core") {
        const core = new Set(["numpy", "sympy", "mpmath"]);
        next = installedNames.filter((n) => core.has(n));
      } else if (preset === "all") {
        next = installedNames;
      }
      setByPath(ui.draft, "tools.python_calc.libraries", next);
      markDirty();
      renderBody();
      return;
    }

    if (btn.id === "btn-inj-add-module" || btn.id === "btn-inj-add-symbol") {
      const pc = ui.draft.tools.python_calc;
      if (!Array.isArray(pc.custom_injections)) pc.custom_injections = [];
      pc.custom_injections.push({
        kind: btn.id === "btn-inj-add-symbol" ? "symbol" : "module",
        target: "",
        alias: "",
        hint: "",
      });
      markDirty();
      renderBody();
      return;
    }

    if (btn.dataset.injDel !== undefined) {
      const idx = parseInt(btn.dataset.injDel, 10);
      const pc = ui.draft.tools.python_calc;
      if (Array.isArray(pc.custom_injections) && idx >= 0 && idx < pc.custom_injections.length) {
        pc.custom_injections.splice(idx, 1);
        ui.pyProbe.custom_results = [];
        markDirty();
        renderBody();
      }
      return;
    }

    if (btn.id === "btn-sb-toggle") {
      ui.symbolBrowser.open = !ui.symbolBrowser.open;
      renderBody();
      if (ui.symbolBrowser.open && !ui.symbolBrowser.symbols.length && !ui.symbolBrowser.error) {
        await runSymbolBrowserQuery();
      }
      return;
    }
    if (btn.id === "btn-sb-close") {
      ui.symbolBrowser.open = false;
      renderBody();
      return;
    }
    if (btn.dataset.sbMod) {
      ui.symbolBrowser.module = btn.dataset.sbMod;
      ui.symbolBrowser.query = "";
      await runSymbolBrowserQuery();
      return;
    }
    if (btn.id === "btn-sb-query") {
      await runSymbolBrowserQuery();
      return;
    }
    if (btn.dataset.sbInject) {
      const symName = btn.dataset.sbInject;
      const sig = btn.dataset.sbSig || "";
      const modName = String(ui.symbolBrowser.module || "").trim();
      const target = `${modName}.${symName}`;
      const pc = ui.draft.tools.python_calc;
      if (!Array.isArray(pc.custom_injections)) pc.custom_injections = [];
      if (!pc.custom_injections.some((it) => it && it.kind === "symbol" && it.target === target)) {
        pc.custom_injections.push({
          kind: "symbol",
          target,
          alias: symName,
          hint: sig ? `${symName}${sig}` : "",
        });
        markDirty();
        setStatus(`已添加函数注入: ${symName} (${target})`, "dirty");
        renderBody();
      }
      return;
    }

    if (btn.id === "btn-prof-add-chat") {
      addProfile("chat");
      return;
    }
    if (btn.id === "btn-prof-add-emb") {
      addProfile("embedding");
      return;
    }

    if (btn.id === "btn-prof-del") {
      const profiles = ui.draft.models.profiles || {};
      const names = Object.keys(profiles);
      if (names.length <= 1 || !ui.selectedProfile) return;
      const delName = ui.selectedProfile;
      if (!window.confirm(`确定删除模型 Profile「${delName}」吗？`)) return;
      delete profiles[delName];
      delete ui.extraBodyText[delName];
      const nextChat = Object.keys(profiles).find((k) => (profiles[k].kind || "chat") === "chat") || "";
      const nextEmb = Object.keys(profiles).find((k) => profiles[k].kind === "embedding") || "";
      if (ui.draft.models.solver_text === delName) ui.draft.models.solver_text = nextChat;
      if (ui.draft.models.vision === delName) ui.draft.models.vision = "";
      if (ui.draft.models.embedding === delName) ui.draft.models.embedding = nextEmb;
      ui.selectedProfile = Object.keys(profiles)[0] || "";
      markDirty();
      renderBody();
      return;
    }

    if (btn.id === "btn-svc-add") {
      const raw = window.prompt("请输入新服务名称（不含空格，例如 embedding_local）：");
      if (!raw) return;
      const name = raw.trim();
      if (!name || /\s/.test(name)) {
        setStatus("服务名称不能为空且不能包含空格", "error");
        return;
      }
      if (ui.draft.services[name]) {
        setStatus(`服务 '${name}' 已存在`, "error");
        return;
      }
      ui.draft.services[name] = {
        start_command: "",
        stop_command: "",
        health_url: "http://127.0.0.1:3034/health",
        startup_timeout_sec: 120,
        shutdown_timeout_sec: 15,
        exclusive_gpu: false,
        cwd: "",
      };
      markDirty();
      renderBody();
      return;
    }

    if (btn.dataset.svcDel) {
      const name = btn.dataset.svcDel;
      if (!window.confirm(`确定从配置中移除服务「${name}」吗？（若服务正在运行需先停止）`)) return;
      delete ui.draft.services[name];
      // Clear dangling references on profiles so save won't fail unexpectedly
      for (const prof of Object.values((ui.draft.models && ui.draft.models.profiles) || {})) {
        if (prof && prof.service === name) prof.service = "";
      }
      markDirty();
      renderBody();
      return;
    }

    if (btn.dataset.svcAct && btn.dataset.svcName) {
      const name = btn.dataset.svcName;
      const act = btn.dataset.svcAct;
      if (act === "logs") {
        wb().openServiceLogModal(name);
        return;
      }
      if (ui.dirty && (act === "start" || act === "restart")) {
        wb().showToast("提示：你有未保存的修改，当前操作将使用已保存的配置");
      }
      ui.busyService = name;
      setStatus(`正在对服务 ${name} 执行 ${act}…`, "dirty");
      renderBody();
      try {
        const resp = await wb().api(
          "POST",
          `/api/services/${encodeURIComponent(name)}/${encodeURIComponent(act)}`
        );
        if (resp.state) {
          wb().applyState(resp.state);
          if (ui.draft) ui.draft.service_statuses = resp.state.services || {};
        }
        const st = resp.service ? resp.service.state : "";
        setStatus(`服务 ${name} ${act} 完成（当前状态: ${st || "已更新"}）`, "ok");
        wb().showToast(`服务 ${name} 状态: ${st || "已更新"}`);
      } catch (err) {
        setStatus(`服务 ${name} 操作失败: ${err.message}`, "error");
        wb().showToast(`服务操作失败: ${err.message}`);
      } finally {
        ui.busyService = null;
        renderBody();
      }
    }
  }

  function buildPayloadFromDraft() {
    const payload = deepClone(ui.draft);
    const profiles = (payload.models && payload.models.profiles) || {};
    for (const [pname, pval] of Object.entries(profiles)) {
      if ((pval.kind || "chat") === "chat") {
        const raw = (ui.extraBodyText[pname] || "").trim();
        if (raw) {
          try {
            const parsed = JSON.parse(raw);
            if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
              throw new Error("必须为 JSON 对象");
            }
            pval.extra_body = parsed;
          } catch (err) {
            throw new Error(`模型 Profile '${pname}' 的 extra_body JSON 格式错误: ${err.message}`);
          }
        } else {
          pval.extra_body = {};
        }
      }
      delete pval.api_key_configured;
    }

    if (payload.tools && payload.tools.python_calc && Array.isArray(payload.tools.python_calc.custom_injections)) {
      payload.tools.python_calc.custom_injections = payload.tools.python_calc.custom_injections.filter(
        (it) => it && String(it.target || "").trim()
      );
    }

    return {
      stream_solve: payload.stream_solve,
      models: payload.models,
      services: payload.services,
      ocr: payload.ocr,
      exam: payload.exam,
      tools: payload.tools,
      agent: payload.agent,
      retrieval: payload.retrieval,
    };
  }

  async function loadSettings({ preserveStatus = false } = {}) {
    const body = $("settings-body");
    if (!ui.draft) body.innerHTML = `<div class="empty-state">正在加载配置…</div>`;
    try {
      const data = await wb().api("GET", "/api/settings");
      initDraftFromServer(data);
      renderBody();
      if (!preserveStatus) {
        setStatus("修改后点击「保存并应用」将写回配置文件并热刷新运行态", "");
      }
    } catch (err) {
      body.innerHTML = `<div class="empty-state">加载设置失败: ${esc(err.message)}</div>`;
      setStatus(`加载设置失败: ${err.message}`, "error");
    }
  }

  async function saveSettings() {
    if (!ui.draft || ui.saving) return;
    let payload;
    try {
      payload = buildPayloadFromDraft();
    } catch (err) {
      setStatus(err.message, "error");
      wb().showToast(err.message);
      return;
    }

    ui.saving = true;
    setStatus("正在校验、保存并热刷新配置…", "dirty");
    renderBody();
    try {
      const resp = await wb().api("PUT", "/api/settings", payload);
      if (resp.state) wb().applyState(resp.state);
      if (resp.settings) initDraftFromServer(resp.settings);
      const summary =
        (resp.effects && resp.effects.messages && resp.effects.messages.join("；")) || "设置已保存并应用";
      setStatus(summary, "ok");
      wb().showToast(summary, { durationMs: 4200 });
    } catch (err) {
      setStatus(`保存失败: ${err.message}`, "error");
      wb().showToast(`保存失败: ${err.message}`);
    } finally {
      ui.saving = false;
      renderBody();
    }
  }

  function openModal() {
    ui.open = true;
    $("settings-modal").classList.remove("hidden");
    loadSettings();
  }

  function closeModal({ force = false } = {}) {
    if (!force && ui.dirty) {
      if (!window.confirm("有尚未保存的设置更改，确定直接关闭并放弃更改吗？")) {
        return;
      }
    }
    ui.open = false;
    $("settings-modal").classList.add("hidden");
  }

  function wireSettingsModal() {
    const openBtn = $("btn-open-settings");
    if (!openBtn) return;

    openBtn.addEventListener("click", () => openModal());
    $("btn-settings-close").addEventListener("click", () => closeModal());
    $("btn-settings-cancel").addEventListener("click", () => closeModal());
    $("btn-settings-reload").addEventListener("click", () => loadSettings());
    $("btn-settings-reset").addEventListener("click", () => {
      if (!ui.original) return;
      initDraftFromServer(ui.original);
      renderBody();
      setStatus("已撤销未保存的修改", "");
    });
    $("btn-settings-save").addEventListener("click", () => saveSettings());

    $("settings-modal").addEventListener("click", (e) => {
      if (e.target === $("settings-modal")) closeModal();
    });

    $("settings-nav").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-settings-tab]");
      if (!btn) return;
      ui.tab = btn.dataset.settingsTab;
      renderBody();
    });

    const body = $("settings-body");
    body.addEventListener("input", handleBodyInput);
    body.addEventListener("change", handleBodyInput);
    body.addEventListener("click", handleBodyClick);

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && ui.open) {
        const logOpen = !$("log-modal").classList.contains("hidden");
        if (!logOpen) closeModal();
      }
    });
  }

  wireSettingsModal();
})();
