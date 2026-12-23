/* Verist Local Zero-Spoiler Web UI */

const state = {
  runs: [],
  activeRunId: null,
  activeTab: "overview",
  overview: null,
  structure: null,
  selectedSpines: new Set(),
  exportMode: "marked",
  spoilerMask: true,
  pollTimer: null,
};

const $ = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function toast(msg, kind = "ok") {
  const stack = $("toastStack");
  const el = document.createElement("div");
  el.className = `toast toast-${kind}`;
  el.textContent = msg;
  stack.appendChild(el);
  setTimeout(() => el.remove(), 3800);
}

async function api(path, options = {}) {
  const init = {
    method: options.method || "GET",
    headers: { "Content-Type": "application/json" },
  };
  if (options.body !== undefined) {
    init.body = JSON.stringify(options.body);
  }
  const resp = await fetch(path, init);
  const data = await resp.json().catch(() => ({ error: "ERR_BAD_RESPONSE" }));
  if (!resp.ok) {
    const code = data?.error || `HTTP_${resp.status}`;
    const err = new Error(code);
    err.code = code;
    err.status = resp.status;
    throw err;
  }
  return data;
}

function statusBadgeClass(status) {
  if (!status) return "badge";
  if (status.startsWith("PAUSED") || status === "NEEDS_HUMAN_REVIEW" || status === "UNCHECKABLE") return "badge badge-warn";
  if (status === "FAILED") return "badge badge-err";
  if (["EXPORTED", "PATCHED", "SUCCEEDED", "COMPLETED", "APPROVED", "AUTO_APPROVED", "AUTO_APPLIED", "passed"].includes(status)) {
    return "badge badge-ok";
  }
  if (["RUNNING", "PENDING", "ALIGNED", "SLICED", "SKIPPED_LAYOUT_PROTECTED"].includes(status)) {
    return "badge badge-accent";
  }
  return "badge";
}

function formatScopeMessage(coverage) {
  const c = coverage || {};
  const code = c.scope_message_code || "";
  if (code === "SCOPE_NONE") return { text: "当前尚未授权任何复审范围（全书未检查）", cls: "warn" };
  if (code === "SCOPE_PARTIAL_DONE") {
    return {
      text: `已完成本次授权范围处理（${c.authorized_nodes || 0}/${c.total_nodes || 0} 节点，其余未授权范围未检查）`,
      cls: "warn",
    };
  }
  if (code === "SCOPE_PARTIAL_PENDING") {
    return {
      text: `部分授权（${c.authorized_nodes || 0}/${c.total_nodes || 0} 节点）：授权范围内尚有未决或待处理项，其余未授权范围未检查`,
      cls: "warn",
    };
  }
  if (code === "SCOPE_FULL_DONE") return { text: "全书授权范围流程已完成（导出不含未决误改承诺）", cls: "ok" };
  if (code === "SCOPE_FULL_PENDING") return { text: "全书已授权，尚有待处理、待复核或待导出项", cls: "warn" };
  return { text: "范围状态未知", cls: "" };
}

function outcomeLabel(outcome) {
  const labels = {
    KEEP_ORIGINAL: "保留原文",
    AUTO_APPROVED: "已批准待导出",
    AUTO_APPLIED: "已实际应用",
    NEEDS_HUMAN_REVIEW: "待人工复核",
    UNCHECKABLE: "无法完成检查",
    SKIPPED_LAYOUT_PROTECTED: "排版保护跳过",
  };
  return outcome ? (labels[outcome] || outcome) : "未处理";
}

function fmtTime(iso) {
  if (!iso) return "—";
  try {
    return new Date(iso).toLocaleString("zh-CN", {
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return iso;
  }
}

/* Simple character-level prefix/suffix diff for replace_text */
function renderInlineDiff(oldText, newText) {
  const a = String(oldText ?? "");
  const b = String(newText ?? "");
  if (!a) return { oldHtml: escapeHtml(a), newHtml: `<mark class="diff-add">${escapeHtml(b)}</mark>` };
  let start = 0;
  const minLen = Math.min(a.length, b.length);
  while (start < minLen && a[start] === b[start]) start++;
  let endA = a.length;
  let endB = b.length;
  while (endA > start && endB > start && a[endA - 1] === b[endB - 1]) {
    endA--;
    endB--;
  }
  const prefix = escapeHtml(a.slice(0, start));
  const delMid = escapeHtml(a.slice(start, endA));
  const addMid = escapeHtml(b.slice(start, endB));
  const suffix = escapeHtml(a.slice(endA));
  return {
    oldHtml: prefix + (delMid ? `<mark class="diff-del">${delMid}</mark>` : "") + suffix,
    newHtml: prefix + (addMid ? `<mark class="diff-add">${addMid}</mark>` : "") + suffix,
  };
}

/* Theme */
function initTheme() {
  const saved = localStorage.getItem("verist-theme");
  const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  const theme = saved || (prefersDark ? "dark" : "light");
  document.documentElement.dataset.theme = theme;
  $("themeToggle").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("verist-theme", next);
  });
}

/* Health & Runs Sidebar */
async function loadHealth() {
  try {
    const data = await api("/api/health");
    const t = data.tools || {};
    $("healthPanel").innerHTML = `
      <div class="health-row">
        <span><span class="dot ${t.calibre ? "dot-ok" : "dot-off"}"></span>Calibre</span>
        <span class="mono muted">${t.calibre ? "就绪" : "未检测到"}</span>
      </div>
      <div class="health-row">
        <span><span class="dot ${t.llama_server ? "dot-ok" : "dot-off"}"></span>llama-server</span>
        <span class="mono muted">${t.llama_server ? "就绪" : "未检测到"}</span>
      </div>
      <div class="health-row">
        <span><span class="dot ${t.epubcheck ? "dot-ok" : "dot-off"}"></span>EPUBCheck</span>
        <span class="mono muted">${t.epubcheck ? escapeHtml(t.epubcheck_mode || "ok") : "跳过"}</span>
      </div>
      <div class="health-row">
        <span class="muted">模型</span>
        <span class="mono muted" title="${escapeHtml(data.llm_model)}" style="max-width:165px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${escapeHtml(data.llm_model || "—")}</span>
      </div>
    `;
  } catch (err) {
    $("healthPanel").innerHTML = `<div class="muted small">健康检查失败 (${escapeHtml(err.code || err.message)})</div>`;
  }
}

async function loadRuns(autoSelect = false) {
  try {
    const data = await api("/api/runs");
    state.runs = data.runs || [];
    renderRunsList();
    if (autoSelect && !state.activeRunId && state.runs.length > 0) {
      await selectRun(state.runs[0].run_id);
    }
  } catch (err) {
    toast(`加载运行列表失败: ${err.code || err.message}`, "err");
  }
}

function renderRunsList() {
  const box = $("runsList");
  if (!state.runs.length) {
    box.innerHTML = `<div class="muted small" style="padding:10px 6px;">暂无运行档案</div>`;
    return;
  }
  box.innerHTML = state.runs
    .map((r) => {
      const active = r.run_id === state.activeRunId ? "active" : "";
      const scopePct = r.zh_node_count ? Math.round((r.authorized_node_count / r.zh_node_count) * 100) : 0;
      const titleHtml = r.label
        ? `<span class="run-item-id" title="${escapeHtml(r.label)}">${escapeHtml(r.label)}</span>`
        : `<span class="run-item-id mono">${escapeHtml(r.run_id)}</span>`;
      const idOrHash = r.label
        ? `${escapeHtml(r.run_id.slice(-12))} · ZH:${escapeHtml((r.zh_sha256_prefix || "").slice(0, 6))}`
        : `ZH:${escapeHtml((r.zh_sha256_prefix || "").slice(0, 8))}`;
      return `
        <button class="run-item ${active}" data-run-id="${escapeHtml(r.run_id)}" type="button">
          <div class="run-item-top">
            ${titleHtml}
            <span class="${statusBadgeClass(r.status)}">${escapeHtml(r.status.replace("PAUSED_", "暂停:"))}</span>
          </div>
          <div class="run-item-sub mono">
            <span>${idOrHash}</span>
            <span>授权 ${scopePct}% · 补丁 ${r.approved_patches_count}</span>
          </div>
        </button>
      `;
    })
    .join("");

  box.querySelectorAll(".run-item").forEach((btn) => {
    btn.addEventListener("click", () => selectRun(btn.dataset.runId));
  });
}

async function selectRun(runId) {
  state.activeRunId = runId;
  state.selectedSpines.clear();
  $("emptyState").classList.add("hidden");
  $("runWorkspace").classList.remove("hidden");
  $("exportResultBox").classList.add("hidden");
  renderRunsList();
  await refreshActiveRun();
}

async function refreshActiveRun() {
  if (!state.activeRunId) return;
  try {
    const overview = await api(`/api/runs/${encodeURIComponent(state.activeRunId)}/overview`);
    state.overview = overview;
    renderHeaderAndPipeline(overview);
    renderPauseBanner(overview);
    renderOverviewTab(overview);
    scheduleJobPollIfNeeded(overview);

    if (state.activeTab === "scope") await loadStructureTab();
    if (state.activeTab === "patches") await loadPatchesTab();
    if (state.activeTab === "glossary") await loadGlossaryAndTasksTab();
  } catch (err) {
    toast(`读取总览失败: ${err.code || err.message}`, "err");
  }
}

function renderHeaderAndPipeline(ov) {
  const run = ov.run;
  const titleEl = $("activeRunTitle");
  if (run.label) {
    titleEl.textContent = run.label;
    titleEl.className = "";
  } else {
    titleEl.textContent = run.run_id;
    titleEl.className = "mono";
  }
  $("renameForm").classList.add("hidden");
  $("renameInput").value = run.label || "";
  const badge = $("activeRunStatus");
  badge.textContent = run.status;
  badge.className = statusBadgeClass(run.status);

  const bl = run.style_baseline || {};
  const metaItems = [];
  if (run.label) metaItems.push(`ID ${escapeHtml(run.run_id)}`);
  metaItems.push(
    `ZH ${escapeHtml(run.zh_sha256_prefix || "—")}`,
    `EN ${escapeHtml(run.en_sha256_prefix || "未绑定")}`,
    `文字 ${escapeHtml(bl.script || "—")}`,
    `引号 ${escapeHtml(bl.quote_style || "—")}`,
    `创建 ${escapeHtml(fmtTime(run.created_at))}`
  );
  $("activeRunMeta").innerHTML = metaItems.map((s) => `<span>${s}</span>`).join("");

  const scope = ov.scope || {};
  const coverage = ov.coverage || {};
  const outcomes = ov.outcomes || {};
  const pending = ov.pending_tasks || {};
  const pByKind = pending.pending_by_kind || {};
  const focusPending = (pByKind.suspected_omission || 0) + (pByKind.surface_anomaly || 0) + (pByKind.fact_conflict || 0);
  const hasScope = (scope.total_authorized || 0) > 0;
  const pendingCount = pending.authorized_pending || 0;
  const humanPending = outcomes.needs_human_review || 0;
  const isPartialScope = coverage.scope_status === "PARTIAL";
  const reviewIncomplete = !hasScope || pendingCount > 0 || humanPending > 0 || isPartialScope;

  const order = ["EXTRACTED", "ALIGNED", "SLICED", "PATCHED", "EXPORTED"];
  const currentStatus = run.pause_state ? run.pause_state.resume_status : run.status;
  const idx = order.indexOf(currentStatus);
  const steps = [
    { key: "EXTRACTED", label: "1. 提取" },
    { key: "ALIGNED", label: "2. 对齐" },
    { key: "SLICED", label: "3. 初筛" },
    { key: "PATCHED", label: "4. 复审" },
    { key: "EXPORTED", label: "5. 导出" },
  ];
  $("pipelineSteps").innerHTML = steps
    .map((s, i) => {
      let cls = "step-pill";
      let label = s.label;
      if (run.pause_state && i === Math.max(idx, 0)) {
        cls += " paused";
      } else if (s.key === "PATCHED" && i <= idx && reviewIncomplete) {
        cls += " partial";
        if (!hasScope) label = "4. 复审（未授权）";
        else if (pendingCount > 0) label = `4. 复审（余 ${pendingCount}）`;
        else if (humanPending > 0) label = `4. 复审（待复核 ${humanPending}）`;
        else label = "4. 复审（部分授权）";
      } else if (i < idx || (s.key === "EXPORTED" && currentStatus === "EXPORTED")) {
        cls += " done";
      } else if (i === idx) {
        cls += " current";
      }
      return `<span class="${cls}">${escapeHtml(label)}</span>`;
    })
    .join("");

  const paused = Boolean(run.pause_state);
  const hasEn = Boolean(run.has_en_source);
  $("btnAlign").disabled = paused || !hasEn;
  $("btnGlossary").disabled = paused || !hasEn;
  $("btnTriage").disabled = paused;
  $("btnReview").disabled = paused;

  const pendingBadge = $("pendingReviewBadge");
  if ((scope.total_authorized || 0) === 0) {
    pendingBadge.textContent = "待解锁作用域";
    pendingBadge.classList.remove("hidden");
  } else if (pending.authorized_pending > 0) {
    pendingBadge.textContent = `待审 漏译${pByKind.suspected_omission || 0}·异常${pByKind.surface_anomaly || 0}·硬冲突${pByKind.fact_conflict || 0}·漂移${pByKind.alignment_drift || 0}`;
    pendingBadge.classList.remove("hidden");
  } else if ((pending.authorized_total || 0) > 0) {
    pendingBadge.textContent = "授权内待审已清空";
    pendingBadge.classList.remove("hidden");
  } else {
    pendingBadge.classList.add("hidden");
  }

  const guide = $("scopeGuideBanner");
  const needScopeGuide = !paused && (scope.total_authorized || 0) === 0 && (run.status === "SLICED" || run.status === "ALIGNED");
  guide.classList.toggle("hidden", !needScopeGuide);
  if (needScopeGuide) {
    const hiddenTotal = pending.hidden_out_of_scope_count || 0;
    $("scopeGuideDesc").textContent =
      `当前尚未授予任何作用域（授权 0 / ${scope.total_nodes || 0} 节点，另有 ${hiddenTotal} 条初筛待审项处于锁定区）。单本小说推荐一键授权全书直接开始复审（先校后读，主界面与导出仍保持零剧透）；多篇合集请前往「结构与作用域锁」自选章节。`;
  }
  if (focusPending === 0 && pending.authorized_pending > 0 && $("reviewPresetSelect").value === "focus_all") {
    $("reviewPresetSelect").title = "重点类别待审为 0，如需审核对齐漂移可切换至“全部类别”";
  }
}

function renderPauseBanner(ov) {
  const ps = ov.run.pause_state;
  const banner = $("pauseBanner");
  if (!ps) {
    banner.classList.add("hidden");
    return;
  }
  banner.classList.remove("hidden");
  $("pauseTitle").textContent = `运行已暂停：${ps.reason}`;
  $("pauseDesc").textContent =
    ps.reason === "PAUSED_INSUFFICIENT_VRAM"
      ? "检测到当前可用显存低于安全基线（绝不干扰本机 Ollama）。释放显存后可重试本地复审，或切换外部 Agent 接力。"
      : "检测到中英文版本结构发散度超过阈值，已自动暂停以避免误对齐。可点击保守继续，或通过“多源优选”重选英文底本。";

  const actionLabels = {
    retry_local_llm: "已释放显存 · 恢复本地复审",
    handoff_external_agent: "转交外部 Agent 接力",
    continue_conservative: "确认保守继续",
    replace_english_source: "需新建运行重选英文源",
  };
  $("pauseActions").innerHTML = (ps.allowed_actions || [])
    .map((act) => {
      if (act === "replace_english_source") {
        return `<button class="btn btn-secondary btn-sm" data-open-select="1" type="button">${escapeHtml(actionLabels[act])}</button>`;
      }
      return `<button class="btn btn-primary btn-sm" data-resume-action="${escapeHtml(act)}" type="button">${escapeHtml(actionLabels[act] || act)}</button>`;
    })
    .join("");

  $("pauseActions").querySelectorAll("[data-resume-action]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        await api(`/api/runs/${encodeURIComponent(state.activeRunId)}/resume`, {
          method: "POST",
          body: { action: btn.dataset.resumeAction },
        });
        toast(`已执行恢复动作：${btn.dataset.resumeAction}`);
        await Promise.all([loadRuns(), refreshActiveRun()]);
      } catch (err) {
        toast(`恢复失败: ${err.code || err.message}`, "err");
      }
    });
  });

  $("pauseActions").querySelectorAll("[data-open-select]").forEach((btn) => {
    btn.addEventListener("click", () => openModal("select"));
  });

  const diag = ps.diagnostics || {};
  $("pauseDiagnostics").innerHTML = Object.entries(diag)
    .map(([k, v]) => `<span><strong>${escapeHtml(k)}</strong>: ${escapeHtml(Array.isArray(v) ? v.join(", ") : v)}</span>`)
    .join("");
}

function renderOverviewTab(ov) {
  const scope = ov.scope || {};
  const align = ov.alignment || {};
  const triage = ov.triage || {};
  const review = ov.review || {};
  const glossary = ov.glossary || {};
  const outcomes = ov.outcomes || review.outcomes || {};
  const coverage = ov.coverage || review.coverage || {};
  const scopePct = scope.total_nodes ? ((scope.total_authorized / scope.total_nodes) * 100).toFixed(1) : "0.0";
  const totalTriage = (triage.authorized_count || 0) + (triage.hidden_out_of_scope_count || 0);
  const scopeInfo = formatScopeMessage(coverage);

  $("kpiGrid").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">作用域授权覆盖</div>
      <div class="kpi-value mono">${scope.total_authorized || 0} / ${scope.total_nodes || 0}</div>
      <div class="kpi-sub mono">${scopePct}% 节点已解锁（${escapeHtml(coverage.scope_status || "NONE")}）</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">初筛扫描 / 深度复审</div>
      <div class="kpi-value mono">${coverage.triage_scanned || 0} / ${coverage.deep_reviewed || 0}</div>
      <div class="kpi-sub mono">有效段落 中${align.zh_effective_nodes || 0} · 英${align.en_effective_nodes || 0}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">待人工复核 / 无法检查</div>
      <div class="kpi-value mono">${outcomes.needs_human_review || 0} / ${outcomes.uncheckable || 0}</div>
      <div class="kpi-sub mono">未处理 ${outcomes.unprocessed || 0} · 排版跳过 ${outcomes.skipped_layout_protected || 0}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">已应用 / 已批准补丁</div>
      <div class="kpi-value mono">${outcomes.auto_applied || 0} / ${ov.approved_patches_count || 0}</div>
      <div class="kpi-sub mono">普通 ${coverage.normal_edits_applied || 0} · 系统补译 ${coverage.restore_edits_applied || 0}</div>
    </div>
  `;

  const rels = align.by_relation || {};
  const kinds = triage.by_kind || {};
  const rows = [
    ["EN:ZH 1:1", rels["1:1"] || 0],
    ["1:0 疑似删节", rels["1:0"] || 0],
    ["1:2 / 2:1", `${rels["1:2"] || 0} / ${rels["2:1"] || 0}`],
    ["保留原文", outcomes.keep_original || 0],
    ["待导出已批准", outcomes.auto_approved || 0],
    ["已实际应用", outcomes.auto_applied || 0],
    ["待人工复核", outcomes.needs_human_review || 0],
    ["无法完成检查", outcomes.uncheckable || 0],
    ["排版保护跳过", outcomes.skipped_layout_protected || 0],
    ["初筛可见 / 术语", `${triage.authorized_count || 0}/${totalTriage} · ${glossary.authorized_terms || 0}`],
    ["suspected_omission", kinds.suspected_omission || 0],
    ["surface / fact_conflict", `${kinds.surface_anomaly || 0} / ${kinds.fact_conflict || 0}`],
  ];
  $("distributionPanel").innerHTML = `
    <div class="scope-note ${escapeHtml(scopeInfo.cls)}" style="margin-top:0;margin-bottom:10px;">${escapeHtml(scopeInfo.text)}</div>
    <div class="kv-list">${rows
      .map(([k, v]) => `<div class="kv-box"><div class="k">${escapeHtml(k)}</div><div class="v mono">${escapeHtml(v)}</div></div>`)
      .join("")}</div>
  `;

  const jobs = ov.jobs || [];
  if (!jobs.length) {
    $("jobsPanel").innerHTML = `<div class="muted small">尚无异步后台作业</div>`;
  } else {
    const fmtJobSummary = (j) => {
      if (j.error_code) return j.error_code;
      const r = j.result;
      if (!r) return j.status === "RUNNING" || j.status === "PENDING" ? "执行中…" : "—";
      if (j.kind === "review") {
        return `已审 ${r.reviewed_count || 0} · 通过 ${r.approved_patches_count || 0}`;
      }
      if (j.kind === "align") {
        const rels = r.by_relation || {};
        return `中${r.zh_effective_nodes || 0}/英${r.en_effective_nodes || 0} · 1:0 ${rels["1:0"] || 0}`;
      }
      return "已完成";
    };
    $("jobsPanel").innerHTML = `
      <table class="data-table compact">
        <thead><tr><th>类型</th><th>状态</th><th>结果摘要</th><th>更新时间</th></tr></thead>
        <tbody>
          ${jobs
            .map(
              (j) => `
              <tr>
                <td class="mono">${escapeHtml(j.kind)}</td>
                <td><span class="${statusBadgeClass(j.status)}">${escapeHtml(j.status)}</span></td>
                <td class="mono muted">${escapeHtml(fmtJobSummary(j))}</td>
                <td class="mono muted">${escapeHtml(fmtTime(j.updated_at))}</td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>
    `;
  }
}

function scheduleJobPollIfNeeded(ov) {
  if (state.pollTimer) {
    clearTimeout(state.pollTimer);
    state.pollTimer = null;
  }
  const activeJob = (ov.jobs || []).find((j) => j.status === "PENDING" || j.status === "RUNNING");
  $("jobPollHint").textContent = activeJob ? `运行中: ${activeJob.kind} ...` : "";
  if (activeJob) {
    state.pollTimer = setTimeout(async () => {
      await Promise.all([loadRuns(), refreshActiveRun()]);
    }, 2500);
  }
}

/* Tab 2: Structure & Scope */
async function loadStructureTab() {
  if (!state.activeRunId) return;
  try {
    const data = await api(`/api/runs/${encodeURIComponent(state.activeRunId)}/structure`);
    state.structure = data;
    $("scopeSummaryText").textContent = `已授权 ${data.total_authorized} / ${data.total_nodes} 节点`;
    const tbody = $("structureTableBody");
    tbody.innerHTML = (data.spine || [])
      .map((s) => {
        const pct = s.node_count ? Math.round((s.authorized_count / s.node_count) * 100) : 0;
        const safety = s.edit_safety || {};
        const checked = state.selectedSpines.has(s.spine_index) ? "checked" : "";
        const range = s.first_node_id
          ? `${s.first_node_id}${s.last_node_id && s.last_node_id !== s.first_node_id ? ` .. ${s.last_node_id}` : ""}`
          : "—";
        return `
          <tr>
            <td class="col-check"><input type="checkbox" class="spine-chk" data-idx="${s.spine_index}" ${checked} /></td>
            <td class="mono">${escapeHtml(s.anonymous_id)} ${s.image_only ? `<span class="badge badge-subtle">插图页</span>` : ""}</td>
            <td class="mono">${s.spine_index}</td>
            <td class="num mono">${s.node_count}</td>
            <td class="num mono">${s.char_count}</td>
            <td class="mono muted small">plain:${safety.plain || 0} · atomic:${safety.atomic_inline || 0} · complex:${safety.complex_markup || 0}</td>
            <td class="mono small">
              <span class="progress-bar"><span class="progress-fill" style="width:${pct}%"></span></span>
              ${s.authorized_count}/${s.node_count}
            </td>
            <td class="mono small muted">${escapeHtml(range)}</td>
          </tr>
        `;
      })
      .join("");

    tbody.querySelectorAll(".spine-chk").forEach((chk) => {
      chk.addEventListener("change", () => {
        const idx = Number(chk.dataset.idx);
        if (chk.checked) state.selectedSpines.add(idx);
        else state.selectedSpines.delete(idx);
      });
    });
  } catch (err) {
    toast(`加载匿名结构失败: ${err.code || err.message}`, "err");
  }
}

/* Tab 3: Unresolved Queue (Zero-Spoiler) & Patches & Export */
async function loadUnresolvedPanel() {
  if (!state.activeRunId) return;
  const outcome = $("unresolvedOutcomeFilter")?.value || "";
  const qs = new URLSearchParams({ limit: "100" });
  if (outcome) qs.set("outcome", outcome);
  const box = $("unresolvedContainer");
  if (!box) return;
  try {
    const data = await api(`/api/runs/${encodeURIComponent(state.activeRunId)}/unresolved?${qs}`);
    const items = data.items || [];
    $("unresolvedHint").textContent = items.length
      ? `当前挂起 ${items.length} 条（零剧透匿名坐标；读前导出默认保守保留原文）`
      : "当前无挂起的未决项。";
    if (!items.length) {
      box.innerHTML = `<div class="muted small">暂无待人工复核、无法完成检查或排版保护跳过项。</div>`;
      return;
    }
    box.innerHTML = `
      <div class="table-wrap">
        <table class="data-table compact">
          <thead>
            <tr>
              <th>匿名标识</th>
              <th>Spine</th>
              <th>节点坐标</th>
              <th>类别</th>
              <th>状态</th>
              <th>原因码</th>
              <th>操作</th>
            </tr>
          </thead>
          <tbody>
            ${items
              .map(
                (item) => `
              <tr>
                <td class="mono small">${escapeHtml(item.item_id)}</td>
                <td class="mono">${item.spine_index ?? "—"}</td>
                <td class="mono small muted">${escapeHtml(item.node_id || "—")}</td>
                <td class="mono small">${escapeHtml(item.kind || "unknown")}</td>
                <td><span class="${statusBadgeClass(item.outcome)}">${escapeHtml(outcomeLabel(item.outcome))}</span></td>
                <td class="mono small muted">${escapeHtml(item.reason_code || "—")}</td>
                <td>
                  <button class="btn btn-ghost btn-sm" type="button" data-inspect-unresolved="${escapeHtml(item.item_id)}" data-outcome="${escapeHtml(item.outcome || "")}">展开授权详情</button>
                </td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table>
      </div>
      <div id="unresolvedDetailBox" class="unresolved-detail hidden"></div>
    `;
    box.querySelectorAll("[data-inspect-unresolved]").forEach((btn) => {
      btn.addEventListener("click", () => inspectUnresolvedItem(btn.dataset.inspectUnresolved, btn.dataset.outcome));
    });
  } catch (err) {
    box.innerHTML = `<div class="muted small">读取挂起清单失败 (${escapeHtml(err.code || err.message)})</div>`;
  }
}

async function inspectUnresolvedItem(itemId, outcome) {
  const detailBox = $("unresolvedDetailBox");
  if (!detailBox) return;
  detailBox.classList.remove("hidden");
  detailBox.innerHTML = `<div class="muted small">正在校验授权并加载详情…</div>`;
  try {
    const d = await api(`/api/runs/${encodeURIComponent(state.activeRunId)}/unresolved/${encodeURIComponent(itemId)}`);
    const zhHtml = (d.nodes || [])
      .map((n) => `<div class="diff-box"><div class="diff-box-title mono">中文原文 · ${escapeHtml(n.node_id)}</div>${escapeHtml(n.original_text || "")}</div>`)
      .join("");
    const enHtml = (d.bilingual || []).length
      ? `<div class="diff-box"><div class="diff-box-title">英文对照</div>${(d.bilingual || []).map((b) => escapeHtml(b.raw_text || "")).join("\n")}</div>`
      : "";
    const propHtml = d.proposed_text
      ? `<div class="diff-box restored-preview"><div class="diff-box-title">挂起建议文本</div><mark class="diff-add">${escapeHtml(d.proposed_text)}</mark></div>`
      : "";
    const isHumanPatch = String(itemId).startsWith("patch:") && (d.outcome === "NEEDS_HUMAN_REVIEW" || outcome === "NEEDS_HUMAN_REVIEW");
    const patchId = isHumanPatch ? String(itemId).slice(6) : null;
    const actionsHtml = isHumanPatch
      ? `<div class="unresolved-actions">
           <button class="btn btn-primary btn-sm" type="button" data-resolve-patch="${escapeHtml(patchId)}" data-decision="APPROVE">人工确认批准（进入导出）</button>
           <button class="btn btn-secondary btn-sm" type="button" data-resolve-patch="${escapeHtml(patchId)}" data-decision="REJECT_KEEP_ORIGINAL">驳回并保留原文</button>
         </div>`
      : "";
    detailBox.innerHTML = `
      <div class="patch-meta mono" style="margin-bottom:8px;">
        <span class="${statusBadgeClass(d.outcome)}">${escapeHtml(outcomeLabel(d.outcome))}</span>
        <span class="badge badge-subtle">${escapeHtml(d.reason_code || "—")}</span>
        <span class="small muted">${escapeHtml(d.item_id)}</span>
      </div>
      <div class="diff-grid">${zhHtml}${propHtml || enHtml}</div>
      ${propHtml && enHtml ? `<div style="margin-top:8px;">${enHtml}</div>` : ""}
      ${actionsHtml}
    `;
    detailBox.querySelectorAll("[data-resolve-patch]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        try {
          const res = await api(`/api/runs/${encodeURIComponent(state.activeRunId)}/patches/${encodeURIComponent(btn.dataset.resolvePatch)}/resolve`, {
            method: "POST",
            body: { decision: btn.dataset.decision },
          });
          toast(`人工裁定已完成：${res.verdict}`);
          await Promise.all([loadRuns(false), refreshActiveRun()]);
        } catch (err) {
          toast(`裁定失败: ${err.code || err.message}`, "err");
        }
      });
    });
  } catch (err) {
    const msg = err.code === "ERR_OUT_OF_SCOPE"
      ? "该挂起项涉及未授权节点，按零剧透作用域锁禁止展开正文（请先在读完后授权对应章节）。"
      : `加载详情失败: ${err.code || err.message}`;
    detailBox.innerHTML = `<div class="small" style="color:var(--warn);">${escapeHtml(msg)}</div>`;
  }
}

async function loadPatchesTab() {
  if (!state.activeRunId) return;
  loadUnresolvedPanel();
  const kw = $("patchKeyword").value.trim();
  const verdictFilter = $("patchVerdictFilter").value;
  const qs = new URLSearchParams({ include_original: "true" });
  if (kw) qs.set("keyword", kw);
  try {
    const data = await api(`/api/runs/${encodeURIComponent(state.activeRunId)}/patches?${qs}`);
    let items = data.patches || [];
    if (verdictFilter === "APPROVED") items = items.filter((p) => p.verdict === "APPROVED");
    else if (verdictFilter === "NEEDS_HUMAN_REVIEW") items = items.filter((p) => p.verdict === "NEEDS_HUMAN_REVIEW");
    else if (verdictFilter === "OTHER") items = items.filter((p) => p.verdict !== "APPROVED" && p.verdict !== "NEEDS_HUMAN_REVIEW");

    const box = $("patchesContainer");
    if (!items.length) {
      box.innerHTML = `<div class="muted small">当前授权范围内暂无匹配的补丁记录。</div>`;
      return;
    }
    box.innerHTML = items
      .map((p) => {
        const isInsert = p.op === "insert_after";
        const isRestore = isInsert || p.category === "omission_restore";
        let bodyHtml = "";
        if (isInsert) {
          bodyHtml = `
            <div class="diff-grid">
              <div class="diff-box">
                <div class="diff-box-title">锚点前序段（原书保留）</div>
                ${escapeHtml(p.original_text || "")}
              </div>
              <div class="diff-box restored-preview">
                <div class="diff-box-title">系统补译插入段（verist-restored 预览）</div>
                <mark class="diff-add">${escapeHtml(p.new_text || "")}</mark>
              </div>
            </div>
          `;
        } else {
          const diff = renderInlineDiff(p.original_text || "", p.new_text || "");
          const restoredCls = p.category === "omission_restore" ? "restored-preview" : "";
          bodyHtml = `
            <div class="diff-grid">
              <div class="diff-box">
                <div class="diff-box-title">原书段落</div>
                ${diff.oldHtml}
              </div>
              <div class="diff-box ${restoredCls}">
                <div class="diff-box-title">${isRestore ? "修订后段落（含系统补译）" : "修订后段落"}</div>
                ${diff.newHtml}
              </div>
            </div>
          `;
        }
        const maskCls = state.spoilerMask ? "spoiler-masked" : "";
        return `
          <article class="patch-card ${maskCls}">
            <div class="patch-head">
              <div class="patch-meta mono">
                <span class="${statusBadgeClass(p.verdict)}">${escapeHtml(p.verdict)}</span>
                <span class="badge">${escapeHtml(p.category)}</span>
                ${isRestore ? `<span class="badge badge-accent">系统补译</span>` : ""}
                <span class="badge badge-subtle">${escapeHtml(p.op)}</span>
                <span class="small muted">${escapeHtml(p.patch_id)}</span>
                <span class="small muted">${escapeHtml(p.node_id)}</span>
              </div>
            </div>
            ${bodyHtml}
            <div class="patch-reason">说明：${escapeHtml(p.reason || "—")}</div>
          </article>
        `;
      })
      .join("");
    box.querySelectorAll(".patch-card .diff-grid").forEach((grid) => {
      grid.addEventListener("click", () => {
        grid.closest(".patch-card")?.classList.remove("spoiler-masked");
      });
    });
  } catch (err) {
    toast(`查询补丁失败: ${err.code || err.message}`, "err");
  }
}

/* Tab 4: Glossary & Tasks */
async function loadGlossaryAndTasksTab() {
  if (!state.activeRunId) return;
  const variantsOnly = $("variantsOnlyChk").checked;
  const unreviewedOnly = $("unreviewedOnlyChk").checked;
  const kind = $("taskKindFilter").value;
  try {
    const [gData, tData] = await Promise.all([
      api(`/api/runs/${encodeURIComponent(state.activeRunId)}/glossary?limit=100&variants_only=${variantsOnly}`),
      api(`/api/runs/${encodeURIComponent(state.activeRunId)}/tasks?limit=30&unreviewed_only=${unreviewedOnly}${kind ? `&kind=${encodeURIComponent(kind)}` : ""}`),
    ]);

    $("glossaryHint").textContent = `授权可见 ${gData.terms?.length || 0} 条 · 未授权隐藏 ${gData.hidden_out_of_scope_count || 0} 条`;
    const gBody = $("glossaryTableBody");
    if (!gData.terms?.length) {
      gBody.innerHTML = `<tr><td colspan="5" class="muted">暂无授权内术语（先执行“挖掘术语”并授予作用域）</td></tr>`;
    } else {
      gBody.innerHTML = gData.terms
        .map(
          (t) => `
          <tr>
            <td class="mono">${escapeHtml(t.en_term)}</td>
            <td><strong>${escapeHtml(t.preferred_zh)}</strong></td>
            <td class="num mono">${t.zh_match_count}/${t.en_count}</td>
            <td class="num mono">${Math.round((t.consensus_ratio || 0) * 100)}%</td>
            <td class="small muted">${(t.variants || []).map((v) => escapeHtml(v.zh || v)).join("、") || "—"}</td>
          </tr>`
        )
        .join("");
    }

    const totalAuth = tData.total_authorized_tasks ?? (tData.tasks?.length || 0);
    $("tasksHint").textContent = unreviewedOnly
      ? `待复审 ${totalAuth} 条（当前展示 ${tData.tasks?.length || 0} 条）· 未授权隐藏 ${tData.hidden_out_of_scope_count || 0} 条`
      : `全部初筛 ${totalAuth} 条（当前展示 ${tData.tasks?.length || 0} 条）· 未授权隐藏 ${tData.hidden_out_of_scope_count || 0} 条`;
    const tBox = $("tasksContainer");
    if (!tData.tasks?.length) {
      tBox.innerHTML = unreviewedOnly
        ? `<div class="muted small">当前授权范围内待复审任务已清空（取消勾选「仅看未复审」可查看全部初筛记录）。</div>`
        : `<div class="muted small">当前授权范围内暂无初筛任务切片。</div>`;
    } else {
      const maskCls = state.spoilerMask ? "spoiler-masked" : "";
      tBox.innerHTML = tData.tasks
        .map((task) => {
          const zhText = (task.zh_nodes || []).map((n) => n.raw_text || n.text || "").join("\n") || "（1:0 英文疑似漏段）";
          const enText = (task.en_nodes || []).map((n) => n.raw_text || n.text || "").join("\n") || "—";
          return `
            <article class="task-card ${maskCls}">
              <div class="patch-head">
                <div class="patch-meta mono">
                  <span class="badge badge-accent">${escapeHtml(task.kind)}</span>
                  <span class="badge">${escapeHtml(task.severity)}</span>
                  <span class="small muted">${escapeHtml(task.task_id)}</span>
                </div>
              </div>
              <div class="diff-grid">
                <div class="diff-box"><div class="diff-box-title">中文</div>${escapeHtml(zhText)}</div>
                <div class="diff-box"><div class="diff-box-title">英文</div>${escapeHtml(enText)}</div>
              </div>
            </article>
          `;
        })
        .join("");
      tBox.querySelectorAll(".task-card .diff-grid").forEach((grid) => {
        grid.addEventListener("click", () => {
          grid.closest(".task-card")?.classList.remove("spoiler-masked");
        });
      });
    }
  } catch (err) {
    toast(`加载术语与任务失败: ${err.code || err.message}`, "err");
  }
}

/* Modal */
function openModal(tab = "select") {
  $("newRunModal").classList.remove("hidden");
  switchModalTab(tab);
}

function closeModal() {
  $("newRunModal").classList.add("hidden");
}

function switchModalTab(tab) {
  document.querySelectorAll(".modal-tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.modalTab === tab);
  });
  $("modal-select").classList.toggle("hidden", tab !== "select");
  $("modal-direct").classList.toggle("hidden", tab !== "direct");
}

/* Wire Events */
function bindEvents() {
  $("refreshRunsBtn").addEventListener("click", () => loadRuns(false));
  $("refreshRunBtn").addEventListener("click", () => refreshActiveRun());

  $("toggleRenameBtn").addEventListener("click", () => {
    const form = $("renameForm");
    form.classList.toggle("hidden");
    if (!form.classList.contains("hidden")) {
      $("renameInput").value = state.overview?.run?.label || "";
      $("renameInput").focus();
    }
  });
  $("cancelRenameBtn").addEventListener("click", () => {
    $("renameForm").classList.add("hidden");
  });
  $("saveRenameBtn").addEventListener("click", async () => {
    if (!state.activeRunId) return;
    const label = $("renameInput").value.trim() || null;
    try {
      await api(`/api/runs/${encodeURIComponent(state.activeRunId)}`, {
        method: "PATCH",
        body: { label },
      });
      toast(label ? `已重命名为：${label}` : "已清除任务别名");
      $("renameForm").classList.add("hidden");
      await Promise.all([loadRuns(false), refreshActiveRun()]);
    } catch (err) {
      toast(`重命名失败: ${err.code || err.message}`, "err");
    }
  });
  $("renameInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") $("saveRenameBtn").click();
    if (e.key === "Escape") $("renameForm").classList.add("hidden");
  });
  $("openNewModalBtn").addEventListener("click", () => openModal("select"));
  $("emptyNewBtn").addEventListener("click", () => openModal("select"));
  $("closeModalBtn").addEventListener("click", closeModal);
  $("newRunModal").addEventListener("click", (e) => {
    if (e.target === $("newRunModal")) closeModal();
  });
  document.querySelectorAll(".modal-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchModalTab(btn.dataset.modalTab));
  });

  /* Main Tabs */
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      state.activeTab = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.add("hidden"));
      $(`tab-${state.activeTab}`).classList.remove("hidden");
      if (state.activeTab === "scope") await loadStructureTab();
      if (state.activeTab === "patches") await loadPatchesTab();
      if (state.activeTab === "glossary") await loadGlossaryAndTasksTab();
    });
  });

  /* Pipeline actions */
  $("btnAlign").addEventListener("click", async () => {
    try {
      const res = await api(`/api/runs/${encodeURIComponent(state.activeRunId)}/align`, {
        method: "POST",
        body: { force_continue: false },
      });
      toast(`已启动对齐作业 (${res.job_id.slice(0, 12)})`);
      await refreshActiveRun();
    } catch (err) {
      toast(`启动对齐失败: ${err.code || err.message}`, "err");
    }
  });

  $("btnGlossary").addEventListener("click", async () => {
    try {
      const res = await api(`/api/runs/${encodeURIComponent(state.activeRunId)}/glossary`, { method: "POST" });
      toast(`术语挖掘完成：共 ${res.total_terms} 条（授权可见 ${res.authorized_terms} 条）`);
      await refreshActiveRun();
    } catch (err) {
      toast(`术语挖掘失败: ${err.code || err.message}`, "err");
    }
  });

  $("btnTriage").addEventListener("click", async () => {
    try {
      const res = await api(`/api/runs/${encodeURIComponent(state.activeRunId)}/triage`, { method: "POST" });
      const modeHint = res.bilingual_checked === false ? "（纯中文检查，无双语完整性保证）" : "";
      toast(`异常初筛完成：授权可见 ${res.authorized_count} 条${modeHint}`);
      await refreshActiveRun();
    } catch (err) {
      toast(`异常初筛失败: ${err.code || err.message}`, "err");
    }
  });

  const buildReviewPayload = () => {
    const preset = $("reviewPresetSelect").value;
    if (preset === "focus_all") {
      return { kind: null, kinds: ["suspected_omission", "surface_anomaly", "fact_conflict"], limit: 10000 };
    }
    if (preset === "all_all") {
      return { kind: null, kinds: null, limit: 10000 };
    }
    return { kind: null, kinds: null, limit: 50 };
  };

  const startReviewFlow = async () => {
    const totalAuth = state.overview?.scope?.total_authorized || 0;
    if (totalAuth === 0) {
      $("scopeGuideBanner").classList.remove("hidden");
      $("scopeGuideBanner").scrollIntoView({ behavior: "smooth", block: "nearest" });
      toast("请先确认复审范围：单本可点下方「一键授权全书并开始复审」", "warn");
      return;
    }
    try {
      const res = await api(`/api/runs/${encodeURIComponent(state.activeRunId)}/review`, {
        method: "POST",
        body: buildReviewPayload(),
      });
      toast(`已启动本地复审作业 (${res.job_id.slice(0, 12)})`);
      await refreshActiveRun();
    } catch (err) {
      toast(`启动复审失败: ${err.code || err.message}`, "err");
    }
  };

  $("btnReview").addEventListener("click", startReviewFlow);

  $("guideOpenScopeBtn").addEventListener("click", () => {
    document.querySelector('.tab-btn[data-tab="scope"]')?.click();
  });

  $("guideGrantAndReviewBtn").addEventListener("click", async () => {
    if (!state.activeRunId) return;
    try {
      const granted = await api(`/api/runs/${encodeURIComponent(state.activeRunId)}/scope`, {
        method: "POST",
        body: { nodes: null, spine_indices: null, grant_all: true, label: "full_book" },
      });
      toast(`已授权全书 ${granted.granted_count} 个节点，正在启动复审…`);
      await refreshActiveRun();
      const res = await api(`/api/runs/${encodeURIComponent(state.activeRunId)}/review`, {
        method: "POST",
        body: buildReviewPayload(),
      });
      toast(`本地复审已启动 (${res.job_id.slice(0, 12)})`);
      await Promise.all([loadRuns(false), refreshActiveRun()]);
    } catch (err) {
      toast(`一键全书复审失败: ${err.code || err.message}`, "err");
    }
  });

  $("grantFullBookBtn").addEventListener("click", async () => {
    if (!state.activeRunId) return;
    const label = $("scopeLabelInput").value.trim() || "full_book";
    try {
      const res = await api(`/api/runs/${encodeURIComponent(state.activeRunId)}/scope`, {
        method: "POST",
        body: { nodes: null, spine_indices: null, grant_all: true, label },
      });
      toast(`已授权全书 ${res.granted_count} 个节点`);
      await Promise.all([loadRuns(false), refreshActiveRun()]);
    } catch (err) {
      toast(`全书授权失败: ${err.code || err.message}`, "err");
    }
  });

  /* Scope grant */
  $("selectAllSpines").addEventListener("change", (e) => {
    state.selectedSpines.clear();
    if (e.target.checked && state.structure) {
      state.structure.spine.forEach((s) => state.selectedSpines.add(s.spine_index));
    }
    document.querySelectorAll(".spine-chk").forEach((c) => {
      c.checked = e.target.checked;
    });
  });

  $("clearSpineSelBtn").addEventListener("click", () => {
    state.selectedSpines.clear();
    $("selectAllSpines").checked = false;
    document.querySelectorAll(".spine-chk").forEach((c) => (c.checked = false));
  });

  $("grantSelectedSpinesBtn").addEventListener("click", async () => {
    if (!state.selectedSpines.size) return toast("请先勾选至少一个 Spine 行", "warn");
    const spec = Array.from(state.selectedSpines)
      .sort((a, b) => a - b)
      .join(",");
    const label = $("scopeLabelInput").value.trim() || null;
    try {
      const res = await api(`/api/runs/${encodeURIComponent(state.activeRunId)}/scope`, {
        method: "POST",
        body: { nodes: null, spine_indices: spec, label },
      });
      toast(`已授权 ${res.granted_count} 个节点`);
      state.selectedSpines.clear();
      await Promise.all([loadRuns(), refreshActiveRun()]);
    } catch (err) {
      toast(`授权失败: ${err.code || err.message}`, "err");
    }
  });

  $("grantNodesBtn").addEventListener("click", async () => {
    const nodes = $("scopeNodesInput").value.trim();
    if (!nodes) return toast("请输入 node_id 或区间", "warn");
    const label = $("scopeLabelInput").value.trim() || null;
    try {
      const res = await api(`/api/runs/${encodeURIComponent(state.activeRunId)}/scope`, {
        method: "POST",
        body: { nodes, spine_indices: null, label },
      });
      toast(`已精确授权 ${res.granted_count} 个节点`);
      $("scopeNodesInput").value = "";
      await Promise.all([loadRuns(), refreshActiveRun()]);
    } catch (err) {
      toast(`授权失败: ${err.code || err.message}`, "err");
    }
  });

  /* Export & Patches */
  document.querySelectorAll("[data-export-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.exportMode = btn.dataset.exportMode;
      document.querySelectorAll("[data-export-mode]").forEach((b) => b.classList.toggle("active", b === btn));
    });
  });

  $("exportBtn").addEventListener("click", async () => {
    const pendingCount = state.overview?.pending_tasks?.authorized_pending || 0;
    const totalAuth = state.overview?.scope?.total_authorized || 0;
    const approvedCount = state.overview?.approved_patches_count || 0;
    const humanPending = state.overview?.outcomes?.needs_human_review || 0;
    if (pendingCount > 0) {
      const ok = window.confirm(
        `当前仍有 ${pendingCount} 条授权内待审任务尚未复审，本次导出仅包含已批准的 ${approvedCount} 条补丁（待人工复核项将保守保留原文）。是否继续导出？`
      );
      if (!ok) return;
    } else if (totalAuth === 0) {
      const ok = window.confirm("当前尚未授权任何复审作用域，本次将按零补丁导出原书副本。是否继续导出？");
      if (!ok) return;
    }
    const outName = $("exportOutName").value.trim() || null;
    const tagMetadata = $("exportTagMetadata").checked;
    const check = $("exportRunCheck").checked;
    try {
      const res = await api(`/api/runs/${encodeURIComponent(state.activeRunId)}/export`, {
        method: "POST",
        body: { mode: state.exportMode, out_name: outName, tag_metadata: tagMetadata, check },
      });
      const ec = res.epubcheck;
      let ecHtml = "";
      if (ec) {
        const ecCls = ec.status === "passed" ? "badge-ok" : ec.status === "failed" ? "badge-err" : "badge-warn";
        ecHtml = `
          <div style="margin-top:6px;">
            EPUBCheck: <span class="badge ${ecCls}">${escapeHtml(ec.status)}</span>
            <span class="mono muted small">fatal:${ec.fatal_count} · error:${ec.error_count} · warning:${ec.warning_count}</span>
          </div>
        `;
      }
      const cov = res.coverage || state.overview?.coverage || {};
      const out = state.overview?.outcomes || {};
      const scopeInfo = formatScopeMessage(cov);
      const humanNoteHtml =
        humanPending > 0
          ? `<div class="small" style="margin-top:6px;color:var(--warn);">挂起提示：${humanPending} 条「待人工复核」项已默认保守保留原文，可在读完后于下方零剧透挂起区按需展开。</div>`
          : "";
      const pendingNoteHtml =
        pendingCount > 0
          ? `<div class="small" style="margin-top:6px;color:var(--warn);">提示：当前仍有 ${pendingCount} 条授权内待审任务未复审，本次导出仅包含已批准补丁。</div>`
          : "";
      $("exportResultBox").classList.remove("hidden");
      $("exportResultBox").innerHTML = `
        <div class="mono">
          导出成功：<strong>${escapeHtml(res.out_name)}</strong>
          · 模式 ${escapeHtml(res.mode)}
          · 应用补丁 ${res.applied_patch_count} 条（普通修正 ${res.normal_edit_count ?? 0} / 系统补译 ${res.restore_edit_count ?? 0}）
          · 改写条目 ${res.modified_entry_count} 个
        </div>
        <div class="coverage-strip mono">
          <span>授权覆盖 ${cov.authorized_nodes ?? totalAuth}/${cov.total_nodes ?? (state.overview?.scope?.total_nodes || 0)}</span>
          <span>初筛扫描 ${cov.triage_scanned ?? 0} · 深度复审 ${cov.deep_reviewed ?? 0}</span>
          <span>未处理 ${out.unprocessed ?? pendingCount}</span>
          <span>待人工复核 ${out.needs_human_review ?? humanPending}</span>
          <span>无法检查 ${out.uncheckable ?? 0}</span>
          <span>排版跳过 ${out.skipped_layout_protected ?? 0}</span>
        </div>
        <div class="scope-note ${escapeHtml(scopeInfo.cls)}">${escapeHtml(scopeInfo.text)}</div>
        ${humanNoteHtml}
        ${pendingNoteHtml}
        ${ecHtml}
      `;
      toast(`导出完成：${res.out_name}`);
      await Promise.all([loadRuns(), refreshActiveRun()]);
    } catch (err) {
      toast(`导出失败: ${err.code || err.message}`, "err");
    }
  });

  $("searchPatchesBtn").addEventListener("click", loadPatchesTab);
  $("patchVerdictFilter").addEventListener("change", loadPatchesTab);
  $("unresolvedOutcomeFilter")?.addEventListener("change", loadUnresolvedPanel);
  $("refreshUnresolvedBtn")?.addEventListener("click", loadUnresolvedPanel);
  $("variantsOnlyChk").addEventListener("change", loadGlossaryAndTasksTab);
  $("unreviewedOnlyChk").addEventListener("change", loadGlossaryAndTasksTab);
  $("taskKindFilter").addEventListener("change", loadGlossaryAndTasksTab);

  const syncSpoilerMask = (checked) => {
    state.spoilerMask = checked;
    $("spoilerMaskChk").checked = checked;
    $("tasksSpoilerMaskChk").checked = checked;
    if (state.activeTab === "patches") loadPatchesTab();
    if (state.activeTab === "glossary") loadGlossaryAndTasksTab();
  };
  $("spoilerMaskChk").addEventListener("change", (e) => syncSpoilerMask(e.target.checked));
  $("tasksSpoilerMaskChk").addEventListener("change", (e) => syncSpoilerMask(e.target.checked));

  /* Native local file picker buttons */
  async function pickLocalFiles(role, multiple, btn) {
    btn.disabled = true;
    try {
      const res = await api("/api/dialog/pick-files", {
        method: "POST",
        body: { role, multiple },
      });
      return res.paths || [];
    } catch (err) {
      toast(`打开文件对话框失败: ${err.code || err.message}`, "err");
      return [];
    } finally {
      btn.disabled = false;
    }
  }

  $("browseSelZhBtn").addEventListener("click", async (e) => {
    const paths = await pickLocalFiles("zh", false, e.currentTarget);
    if (paths.length) $("selZhPath").value = paths[0];
  });

  $("browseSelEnBtn").addEventListener("click", async (e) => {
    const paths = await pickLocalFiles("en", true, e.currentTarget);
    if (!paths.length) return;
    const existing = $("selEnPaths")
      .value.split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean);
    const merged = Array.from(new Set([...existing, ...paths]));
    $("selEnPaths").value = merged.join("\n");
  });

  $("browseDirZhBtn").addEventListener("click", async (e) => {
    const paths = await pickLocalFiles("zh", false, e.currentTarget);
    if (paths.length) $("dirZhPath").value = paths[0];
  });

  $("browseDirEnBtn").addEventListener("click", async (e) => {
    const paths = await pickLocalFiles("en", false, e.currentTarget);
    if (paths.length) $("dirEnPath").value = paths[0];
  });

  /* Modal actions */
  $("runSelectSourceBtn").addEventListener("click", async () => {
    const zhPath = $("selZhPath").value.trim();
    const enPaths = $("selEnPaths")
      .value.split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean);
    const initRun = $("selInitRun").checked;
    const label = $("selRunLabel").value.trim() || null;
    if (!zhPath || !enPaths.length) return toast("请填写中文 EPUB 与至少一个英文候选路径", "warn");
    const btn = $("runSelectSourceBtn");
    btn.disabled = true;
    btn.textContent = "体检中...";
    try {
      const res = await api("/api/select-source", {
        method: "POST",
        body: { zh_path: zhPath, en_paths: enPaths, init_run: initRun, label },
      });
      const box = $("selectSourceResult");
      box.classList.remove("hidden");
      const zh = res.zh_summary || {};
      box.innerHTML = `
        <div class="small mono muted" style="margin-bottom:8px;">
          中文底本 ZH:${escapeHtml(zh.sha256_prefix)} · 有效段落 ${zh.effective_nodes} · 字数 ${zh.effective_chars}
          ${res.all_edition_warning ? `<span class="badge badge-warn" style="margin-left:6px;">全部候选触发版本预警</span>` : ""}
        </div>
        <div class="table-wrap">
          <table class="data-table compact">
            <thead>
              <tr>
                <th>候选</th><th>格式</th><th>解析</th><th class="num">段落</th><th class="num">段落差</th><th class="num">英/中字比</th><th class="num">综合分</th><th>状态</th>
              </tr>
            </thead>
            <tbody>
              ${(res.candidates || [])
                .map((c) => {
                  const rec = c.candidate_id === res.recommended_candidate_id ? `<span class="badge badge-ok">推荐</span>` : "";
                  const warn = c.edition_warning ? `<span class="badge badge-warn">预警</span>` : "";
                  if (c.status !== "ok") {
                    return `<tr><td class="mono">${escapeHtml(c.candidate_id)}</td><td colspan="6" class="mono muted">${escapeHtml(c.error_code || "ERR")}</td><td><span class="badge badge-err">失败</span></td></tr>`;
                  }
                  return `
                    <tr>
                      <td class="mono">${escapeHtml(c.candidate_id)} ${rec}</td>
                      <td class="mono">${escapeHtml(c.source_format)}${c.converted ? "→epub" : ""}</td>
                      <td class="mono">${escapeHtml(c.parse_mode)}</td>
                      <td class="num mono">${c.effective_nodes}</td>
                      <td class="num mono">${(c.node_divergence_ratio * 100).toFixed(1)}%</td>
                      <td class="num mono">${c.char_ratio}</td>
                      <td class="num mono"><strong>${c.compatibility_score}</strong></td>
                      <td>${warn || `<span class="badge badge-ok">正常</span>`}</td>
                    </tr>`;
                })
                .join("")}
            </tbody>
          </table>
        </div>
      `;
      if (res.run) {
        toast(`已用推荐源创建运行：${res.run.run_id}`);
        await loadRuns(false);
        await selectRun(res.run.run_id);
        closeModal();
      } else {
        toast(`体检完成，推荐候选：${res.recommended_candidate_id || "无"}`);
      }
    } catch (err) {
      toast(`多源体检失败: ${err.code || err.message}`, "err");
    } finally {
      btn.disabled = false;
      btn.textContent = "开始匿名体检";
    }
  });

  $("createRunDirectBtn").addEventListener("click", async () => {
    const zhPath = $("dirZhPath").value.trim();
    const enPath = $("dirEnPath").value.trim() || null;
    const label = $("dirRunLabel").value.trim() || null;
    if (!zhPath) return toast("请填写中文 EPUB 路径", "warn");
    try {
      const run = await api("/api/runs", {
        method: "POST",
        body: { zh_path: zhPath, en_path: enPath, label },
      });
      toast(`运行已创建：${run.run_id}`);
      await loadRuns(false);
      await selectRun(run.run_id);
      closeModal();
    } catch (err) {
      toast(`创建运行失败: ${err.code || err.message}`, "err");
    }
  });
}

async function boot() {
  initTheme();
  bindEvents();
  await Promise.all([loadHealth(), loadRuns(true)]);
}

boot();
