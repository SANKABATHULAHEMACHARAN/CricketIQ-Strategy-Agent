/* CricketIQ Frontend Application — Vanilla JS + Chart.js */

(() => {
  "use strict";

  const state = {
    currentView: "dashboard",
    sampleScenarios: [],
    players: [],
    selectedPlayerIds: new Set(),
    activeMatchContext: null,
    charts: {
      dashRunRate: null,
      dashPlayers: null,
      playerCompare: null,
      simTrajectory: null,
      teamCompare: null,
    },
  };

  const VIEW_META = {
    dashboard: ["Analytics Dashboard", "T20, ODI & Test tactical intelligence powered by verified cricket calculation tools"],
    analyzer: ["Match Situation Analyzer", "Enter live or manual match data and run the AI Cricket Strategy Agent"],
    players: ["Player Performance Analyzer", "Manage SQLite player records and compare batting & bowling metrics"],
    simulator: ["Match Scenario Simulator", "Compare scoring-rate trajectories (estimates only, not guaranteed predictions)"],
    teams: ["Team Comparison", "Head-to-head comparison aggregated strictly from supplied player stats"],
    ask: ["Ask CricketIQ", "Interactive AI strategy chat with inspectable real tool execution traces"],
    history: ["Analysis History", "Review saved match analyses, comparisons, and scenario simulations"],
  };

  // ── Utilities ──────────────────────────────────────────────────────────
  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderSimpleMarkdown(md) {
    const safe = escapeHtml(md || "");
    const lines = safe.split(/\r?\n/);
    let html = "";
    let inList = false;

    const inline = (txt) =>
      txt
        .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
        .replace(/\*(.+?)\*/g, "<em>$1</em>")
        .replace(/`([^`]+)`/g, '<code class="mono">$1</code>');

    for (const raw of lines) {
      const line = raw.trim();
      if (!line) {
        if (inList) {
          html += "</ul>";
          inList = false;
        }
        continue;
      }
      if (line.startsWith("### ")) {
        if (inList) { html += "</ul>"; inList = false; }
        html += `<h3>${inline(line.slice(4))}</h3>`;
      } else if (line.startsWith("## ")) {
        if (inList) { html += "</ul>"; inList = false; }
        html += `<h3>${inline(line.slice(3))}</h3>`;
      } else if (line.startsWith("&gt; ")) {
        if (inList) { html += "</ul>"; inList = false; }
        html += `<blockquote>${inline(line.slice(5))}</blockquote>`;
      } else if (line.startsWith("- ")) {
        if (!inList) { html += "<ul>"; inList = true; }
        html += `<li>${inline(line.slice(2))}</li>`;
      } else {
        if (inList) { html += "</ul>"; inList = false; }
        html += `<p>${inline(line)}</p>`;
      }
    }
    if (inList) html += "</ul>";
    return html;
  }

  let toastTimer = null;
  function showToast(msg, isError = false) {
    const el = $("global-toast");
    el.textContent = msg;
    el.className = "toast" + (isError ? " error" : "");
    el.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.hidden = true; }, 3400);
  }

  async function api(url, options = {}) {
    const opts = {
      headers: { "Content-Type": "application/json" },
      ...options,
    };
    const res = await fetch(url, opts);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.error || `Request failed (${res.status})`);
    }
    return data;
  }

  function destroyChart(key) {
    if (state.charts[key]) {
      state.charts[key].destroy();
      state.charts[key] = null;
    }
  }

  function renderToolTrace(trace = []) {
    if (!trace || !trace.length) {
      return '<p class="muted-text">No tools were invoked for this response.</p>';
    }
    return trace
      .map((item) => {
        const badgeClass = item.status === "success" ? "tag" : "tag tag-danger";
        return `
          <details class="trace-item">
            <summary class="trace-summary">
              <span>
                <span class="mono muted-text">#${escapeHtml(item.step)}</span>
                <span class="trace-tool-name">${escapeHtml(item.tool)}()</span>
              </span>
              <span>
                <span class="mono muted-text" style="margin-right:8px">${escapeHtml(item.duration_ms)} ms</span>
                <span class="${badgeClass}">${escapeHtml(item.status)}</span>
              </span>
            </summary>
            <div class="trace-body">
              <div><strong>Arguments:</strong></div>
              <pre>${escapeHtml(JSON.stringify(item.arguments, null, 2))}</pre>
              <div><strong>Output:</strong></div>
              <pre>${escapeHtml(JSON.stringify(item.result, null, 2))}</pre>
            </div>
          </details>
        `;
      })
      .join("");
  }

  function formatModeLabel(mode) {
    return mode === "gemini_live" ? "Gemini Live Tool-Agent" : "Fallback Tool-Agent";
  }

  // ── Navigation ─────────────────────────────────────────────────────────
  function switchView(viewName) {
    if (!VIEW_META[viewName]) return;
    state.currentView = viewName;

    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === viewName);
    });
    document.querySelectorAll(".view").forEach((sec) => {
      sec.classList.toggle("active", sec.id === `view-${viewName}`);
    });
    $("page-title").textContent = VIEW_META[viewName][0];
    $("page-subtitle").textContent = VIEW_META[viewName][1];
    $("sidebar").classList.remove("open");

    if (viewName === "dashboard") loadDashboard();
    if (viewName === "players") loadPlayers();
    if (viewName === "teams") loadTeamOptions();
    if (viewName === "history") loadHistoryView();
    if (viewName === "ask") loadChatHistory();
  }

  function initNavigation() {
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });
    document.querySelectorAll("[data-goto]").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.goto));
    });
    $("quick-analyze-btn").addEventListener("click", () => switchView("analyzer"));
    $("mobile-menu-btn").addEventListener("click", () => {
      $("sidebar").classList.toggle("open");
    });

    // History tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
        document.querySelectorAll(".htab-panel").forEach((panel) => {
          panel.hidden = panel.id !== `htab-${btn.dataset.htab}`;
        });
      });
    });
  }

  // ── Engine Status ──────────────────────────────────────────────────────
  async function loadStatus() {
    try {
      const status = await api("/api/status");
      const dot = $("engine-dot");
      const isLive = status.gemini_configured;
      dot.className = "status-dot" + (isLive ? " live" : "");
      $("engine-mode-label").textContent = isLive ? "Gemini Live Agent" : "Local Tool Fallback";
      $("engine-model-label").textContent = isLive ? status.model : "Add GEMINI_API_KEY in .env";
      updateCounts(status.counts);
    } catch (err) {
      $("engine-mode-label").textContent = "API Offline";
      $("engine-model-label").textContent = err.message;
    }
  }

  function updateCounts(counts) {
    if (!counts) return;
    $("kpi-analyses").textContent = counts.analyses_count ?? 0;
    $("kpi-players").textContent = counts.players_count ?? 0;
    $("kpi-simulations").textContent = counts.simulations_count ?? 0;
    $("kpi-comparisons").textContent = counts.comparisons_count ?? 0;
  }

  // ── Sample Scenarios ───────────────────────────────────────────────────
  async function loadSampleScenarios() {
    try {
      const data = await api("/api/sample-scenarios");
      state.sampleScenarios = data.scenarios || [];
      const container = $("sample-scenario-list");
      const dashPresets = $("dash-quick-presets");

      container.innerHTML = state.sampleScenarios
        .map(
          (sc) => `
          <button type="button" class="sample-card" data-sc-id="${escapeHtml(sc.id)}">
            <div class="sample-card-top">
              <span class="tag tag-warn">${escapeHtml(sc.match_format)}</span>
              <span class="tag tag-subtle" style="font-size:9.5px">${escapeHtml(sc.badge)}</span>
            </div>
            <div class="sample-card-title">${escapeHtml(sc.title)}</div>
            <div class="sample-card-meta">${escapeHtml(sc.batting_team)} ${sc.current_score}/${sc.wickets_lost} (${sc.overs_completed}.${sc.balls_completed})${sc.target_score ? " • Tgt " + sc.target_score : ""}</div>
            <div class="sample-card-desc">${escapeHtml(sc.context)}</div>
          </button>
        `
        )
        .join("");

      dashPresets.innerHTML = state.sampleScenarios
        .slice(0, 3)
        .map(
          (sc) => `<button type="button" class="chip" data-dash-sc="${escapeHtml(sc.id)}">Try ${escapeHtml(sc.match_format)}: ${escapeHtml(sc.batting_team)} vs ${escapeHtml(sc.bowling_team)}</button>`
        )
        .join("");

      container.querySelectorAll("[data-sc-id]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const sc = state.sampleScenarios.find((x) => x.id === btn.dataset.scId);
          if (sc) applyScenarioToForm(sc, false);
        });
      });
      dashPresets.querySelectorAll("[data-dash-sc]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const sc = state.sampleScenarios.find((x) => x.id === btn.dataset.dashSc);
          if (sc) {
            switchView("analyzer");
            applyScenarioToForm(sc, true);
          }
        });
      });
    } catch (err) {
      console.error("Failed loading sample scenarios:", err);
    }
  }

  function syncFormatFields() {
    const fmt = $("m-format").value;
    const innsSel = $("m-innings");
    const testField = $("test-overs-rem-field");
    const currentVal = innsSel.value;

    if (fmt === "Test") {
      innsSel.innerHTML = `
        <option value="1">1st Innings</option>
        <option value="2">2nd Innings</option>
        <option value="3">3rd Innings</option>
        <option value="4">4th Innings</option>
      `;
      innsSel.value = ["1", "2", "3", "4"].includes(currentVal) ? currentVal : "4";
      testField.hidden = false;
    } else {
      innsSel.innerHTML = `
        <option value="1">1st Innings</option>
        <option value="2">2nd Innings</option>
      `;
      innsSel.value = ["1", "2"].includes(currentVal) ? currentVal : "2";
      testField.hidden = true;
    }
  }

  function applyScenarioToForm(sc, autoSubmit = false) {
    $("m-format").value = sc.match_format;
    syncFormatFields();
    $("m-innings").value = String(sc.innings_number || 1);
    $("m-batting").value = sc.batting_team;
    $("m-bowling").value = sc.bowling_team;
    $("m-score").value = sc.current_score;
    $("m-wickets").value = sc.wickets_lost;
    $("m-overs").value = sc.overs_completed;
    $("m-balls").value = sc.balls_completed;
    $("m-target").value = sc.target_score ?? "";
    $("m-overs-rem").value = sc.overs_remaining_override ?? "";
    $("match-form-error").hidden = true;
    showToast(`Loaded sample preset: ${sc.title}`);
    if (autoSubmit) {
      $("match-form").requestSubmit();
    }
  }

  // ── Dashboard ──────────────────────────────────────────────────────────
  async function loadDashboard() {
    try {
      const [histData, playersData] = await Promise.all([
        api("/api/history?limit=8"),
        api("/api/players?format=T20"),
      ]);
      updateCounts(histData.counts);
      const history = histData.history || [];

      // Latest summary card
      if (history.length > 0) {
        const latest = history[0];
        const a = latest.analysis;
        $("dash-latest-format").textContent = `${a.match_format} • Inns ${a.innings_number}`;
        $("dash-latest-summary").innerHTML = `
          <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;margin-bottom:10px">
            <strong style="font-size:17px;color:#fff">${escapeHtml(a.batting_team)} vs ${escapeHtml(a.bowling_team)}</strong>
            <span class="mono accent" style="font-size:20px;font-weight:700">${a.current_score}/${a.wickets_lost} (${escapeHtml(a.overs_notation)})</span>
          </div>
          <div class="metric-tiles" style="grid-template-columns:repeat(3,1fr);margin-top:8px">
            <div class="metric-tile"><span>CRR</span><strong class="mono">${a.current_run_rate.toFixed(2)}</strong></div>
            <div class="metric-tile"><span>RRR</span><strong class="mono">${a.required_run_rate !== null ? a.required_run_rate.toFixed(2) : "—"}</strong></div>
            <div class="metric-tile"><span>Wkts Left</span><strong class="mono">${a.wickets_remaining}</strong></div>
          </div>
          <p class="status-line" style="margin-top:10px">${escapeHtml(a.match_phase)} — Advantage: ${escapeHtml(a.advantage_team)}</p>
        `;
        $("dash-agent-badge").textContent = formatModeLabel(latest.agent_mode);
        $("dash-latest-recommendation").innerHTML = renderSimpleMarkdown(latest.ai_response);
        state.activeMatchContext = a;
      }

      // History table
      const tbody = $("dash-history-body");
      if (!history.length) {
        tbody.innerHTML = '<tr><td colspan="8" class="table-empty">No analyses recorded yet.</td></tr>';
      } else {
        tbody.innerHTML = history
          .map(
            (h) => `
            <tr>
              <td><span class="tag">${escapeHtml(h.match_format)}</span></td>
              <td>${escapeHtml(h.batting_team)} vs ${escapeHtml(h.bowling_team)}</td>
              <td class="mono">${h.current_score}/${h.wickets_lost}</td>
              <td class="mono">${h.overs_completed}.${h.balls_completed}</td>
              <td class="mono">${Number(h.current_run_rate).toFixed(2)}</td>
              <td class="mono">${h.required_run_rate !== null ? Number(h.required_run_rate).toFixed(2) : "—"}</td>
              <td><span class="tag ${h.agent_mode === "gemini_live" ? "" : "tag-subtle"}">${escapeHtml(h.agent_mode === "gemini_live" ? "Gemini Live" : "Fallback")}</span></td>
              <td class="muted-text mono" style="font-size:11px">${escapeHtml(h.created_at)}</td>
            </tr>
          `
          )
          .join("");
      }

      // Run rate chart
      renderDashRunRateChart(history);
      // Player spotlight chart
      renderDashPlayersChart(playersData.players || []);
    } catch (err) {
      showToast(`Dashboard load error: ${err.message}`, true);
    }
  }

  function renderDashRunRateChart(history) {
    destroyChart("dashRunRate");
    const ctx = $("dash-runrate-chart").getContext("2d");

    let labels, crrData, rrrData, parData;
    if (history.length > 0) {
      const items = [...history].reverse().slice(-6);
      labels = items.map((h) => `${h.match_format} ${h.batting_team.slice(0, 3).toUpperCase()}`);
      crrData = items.map((h) => h.current_run_rate);
      rrrData = items.map((h) => h.required_run_rate ?? null);
      parData = items.map((h) => h.analysis.format_par_run_rate);
    } else {
      labels = ["T20 Sample Par", "ODI Sample Par", "Test Sample Par"];
      crrData = [8.5, 5.8, 3.4];
      rrrData = [9.4, 7.4, 3.9];
      parData = [8.5, 5.8, 3.4];
    }

    state.charts.dashRunRate = new Chart(ctx, {
      type: "bar",
      data: {
        labels,
        datasets: [
          {
            label: "Current RR",
            data: crrData,
            backgroundColor: "rgba(16, 185, 129, 0.85)",
            borderRadius: 6,
          },
          {
            label: "Required RR",
            data: rrrData,
            backgroundColor: "rgba(245, 158, 11, 0.85)",
            borderRadius: 6,
          },
          {
            label: "Format Par RR",
            data: parData,
            type: "line",
            borderColor: "#38bdf8",
            backgroundColor: "rgba(56, 189, 248, 0.15)",
            tension: 0.3,
            borderWidth: 2,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: "#cbd5e1", font: { size: 11 } } },
        },
        scales: {
          x: { ticks: { color: "#9eb0c9" }, grid: { color: "rgba(30,49,80,0.4)" } },
          y: { beginAtZero: true, ticks: { color: "#9eb0c9" }, grid: { color: "rgba(30,49,80,0.4)" } },
        },
      },
    });
  }

  function renderDashPlayersChart(players) {
    destroyChart("dashPlayers");
    const batters = [...players]
      .filter((p) => p.runs > 100)
      .sort((a, b) => b.runs - a.runs)
      .slice(0, 6);
    const ctx = $("dash-players-chart").getContext("2d");
    state.charts.dashPlayers = new Chart(ctx, {
      type: "bar",
      data: {
        labels: batters.map((p) => p.name.split(" ").pop()),
        datasets: [
          {
            label: "Runs",
            data: batters.map((p) => p.runs),
            backgroundColor: "rgba(16, 185, 129, 0.78)",
            borderRadius: 6,
            yAxisID: "y",
          },
          {
            label: "Strike Rate",
            data: batters.map((p) => p.strike_rate),
            type: "line",
            borderColor: "#38bdf8",
            backgroundColor: "#38bdf8",
            tension: 0.3,
            yAxisID: "y1",
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { labels: { color: "#cbd5e1", font: { size: 11 } } } },
        scales: {
          x: { ticks: { color: "#9eb0c9" }, grid: { color: "rgba(30,49,80,0.4)" } },
          y: { beginAtZero: true, ticks: { color: "#9eb0c9" }, grid: { color: "rgba(30,49,80,0.4)" } },
          y1: { beginAtZero: true, position: "right", ticks: { color: "#7dd3fc" }, grid: { display: false } },
        },
      },
    });
  }

  // ── Match Analyzer ─────────────────────────────────────────────────────
  function initMatchAnalyzer() {
    $("m-format").addEventListener("change", syncFormatFields);
    syncFormatFields();

    $("match-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const errBox = $("match-form-error");
      errBox.hidden = true;
      const btn = $("analyze-submit-btn");

      const payload = {
        match_format: $("m-format").value,
        innings_number: Number($("m-innings").value),
        batting_team: $("m-batting").value.trim(),
        bowling_team: $("m-bowling").value.trim(),
        current_score: Number($("m-score").value),
        wickets_lost: Number($("m-wickets").value),
        overs_completed: Number($("m-overs").value),
        balls_completed: Number($("m-balls").value),
        target_score: $("m-target").value.trim() === "" ? null : Number($("m-target").value),
        overs_remaining_override:
          $("m-format").value === "Test" && $("m-overs-rem").value.trim() !== ""
            ? Number($("m-overs-rem").value)
            : null,
      };

      btn.disabled = true;
      btn.textContent = "Running Agent & Tools…";
      try {
        const res = await api("/api/analyze-match", {
          method: "POST",
          body: JSON.stringify(payload),
        });
        displayMatchAnalysis(res);
        showToast("Match analysis completed & saved to SQLite.");
        loadStatus();
      } catch (err) {
        errBox.textContent = err.message;
        errBox.hidden = false;
      } finally {
        btn.disabled = false;
        btn.textContent = "Run AI Strategy Agent";
      }
    });

    $("send-to-simulator-btn").addEventListener("click", () => {
      const a = state.activeMatchContext;
      if (a && a.runs_remaining > 0 && a.balls_remaining > 0) {
        $("s-format").value = a.match_format;
        $("s-format").dispatchEvent(new Event("change"));
        $("s-runs").value = a.runs_remaining;
        $("s-balls").value = a.balls_remaining;
        $("s-wickets").value = Math.max(1, a.wickets_remaining);
        const rate = Math.min(18, Math.max(1, Number((a.current_run_rate || 7.5).toFixed(1))));
        $("s-rate").value = rate;
        $("s-rate-display").textContent = `${rate.toFixed(1)} RPO`;
        $("s-label").value = `${a.match_format}: ${a.batting_team} chasing ${a.target_score}`;
        switchView("simulator");
        $("sim-form").requestSubmit();
      } else {
        switchView("simulator");
        showToast("Enter target chase figures to run the simulator.");
      }
    });
  }

  function displayMatchAnalysis(res) {
    const a = res.analysis;
    state.activeMatchContext = a;

    $("res-phase-badge").textContent = `${a.match_format} • ${a.match_phase}`;
    $("res-crr").textContent = `${a.current_run_rate.toFixed(2)} RPO`;
    $("res-rrr").textContent = a.required_run_rate !== null ? `${a.required_run_rate.toFixed(2)} RPO` : "N/A";
    $("res-runs-rem").textContent = a.runs_remaining !== null ? a.runs_remaining : "—";
    $("res-balls-rem").textContent = a.balls_remaining !== null ? `${a.balls_remaining} (${a.overs_remaining})` : "Open";
    $("res-wkts-rem").textContent = a.wickets_remaining;
    $("res-pressure").textContent = a.pressure_level;

    $("res-momentum-wrap").hidden = false;
    $("res-adv-label").textContent = `Advantage Indicator: ${a.advantage_team} (estimate)`;
    $("res-mom-val").textContent = `${a.momentum_index}/100`;
    $("res-momentum-fill").style.width = `${a.momentum_index}%`;
    $("res-match-status").textContent = a.match_status;

    const badge = $("res-agent-mode-badge");
    badge.textContent = formatModeLabel(res.agent_mode);
    badge.className = "tag " + (res.agent_mode === "gemini_live" ? "" : "tag-warn");
    $("res-ai-strategy").innerHTML = renderSimpleMarkdown(res.ai_response);

    const trace = res.tool_trace || [];
    $("res-trace-count").textContent = `${trace.length} tool call${trace.length === 1 ? "" : "s"}`;
    $("res-tool-trace").innerHTML = renderToolTrace(trace);
  }

  // ── Players ────────────────────────────────────────────────────────────
  function initPlayers() {
    $("player-filter-format").addEventListener("change", loadPlayers);
    $("player-filter-team").addEventListener("input", debounce(loadPlayers, 250));
    $("compare-players-btn").addEventListener("click", runPlayerComparison);

    $("player-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const errBox = $("player-form-error");
      errBox.hidden = true;
      const payload = {
        name: $("p-name").value.trim(),
        team: $("p-team").value.trim(),
        role: $("p-role").value,
        format: $("p-format").value,
        runs: Number($("p-runs").value || 0),
        balls_faced: Number($("p-balls").value || 0),
        dismissals: Number($("p-dismissals").value || 0),
        fours: Number($("p-fours").value || 0),
        sixes: Number($("p-sixes").value || 0),
        bowling_overs: $("p-bovers").value.trim() || "0",
        runs_conceded: Number($("p-rcon").value || 0),
        wickets: Number($("p-wkts").value || 0),
        matches: 1,
        innings_batted: 1,
      };
      try {
        await api("/api/players", { method: "POST", body: JSON.stringify(payload) });
        showToast(`Saved ${payload.name} to SQLite.`);
        $("player-form").reset();
        $("p-bovers").value = "0";
        $("p-dismissals").value = "1";
        loadPlayers();
        loadStatus();
      } catch (err) {
        errBox.textContent = err.message;
        errBox.hidden = false;
      }
    });
  }

  function debounce(fn, delay) {
    let t;
    return (...args) => {
      clearTimeout(t);
      t = setTimeout(() => fn(...args), delay);
    };
  }

  async function loadPlayers() {
    const fmt = $("player-filter-format").value;
    const team = $("player-filter-team").value.trim();
    const params = new URLSearchParams();
    if (fmt) params.set("format", fmt);
    if (team) params.set("team", team);

    try {
      const data = await api(`/api/players?${params.toString()}`);
      state.players = data.players || [];
      renderPlayersTable();
    } catch (err) {
      showToast(`Could not load players: ${err.message}`, true);
    }
  }

  function renderPlayersTable() {
    const tbody = $("players-table-body");
    if (!state.players.length) {
      tbody.innerHTML = '<tr><td colspan="15" class="table-empty">No matching players found.</td></tr>';
      return;
    }
    tbody.innerHTML = state.players
      .map(
        (p) => `
        <tr>
          <td><input type="checkbox" class="pick-player-cb" data-pid="${p.id}" ${state.selectedPlayerIds.has(p.id) ? "checked" : ""} aria-label="Select ${escapeHtml(p.name)}" /></td>
          <td><strong>${escapeHtml(p.name)}</strong><div class="muted-text" style="font-size:11px">${escapeHtml(p.role)}</div></td>
          <td>${escapeHtml(p.team)}</td>
          <td><span class="tag tag-subtle">${escapeHtml(p.format)}</span></td>
          <td><span class="tag ${p.is_sample ? "tag-warn" : ""}" style="font-size:10px">${p.is_sample ? "SAMPLE" : "CUSTOM"}</span></td>
          <td class="mono">${p.runs}</td>
          <td class="mono">${p.balls_faced}</td>
          <td class="mono">${Number(p.batting_average).toFixed(1)}</td>
          <td class="mono accent">${Number(p.strike_rate).toFixed(1)}</td>
          <td class="mono">${p.fours}/${p.sixes}</td>
          <td class="mono">${escapeHtml(p.bowling_overs)}</td>
          <td class="mono">${p.wickets}</td>
          <td class="mono">${Number(p.economy_rate).toFixed(2)}</td>
          <td class="mono">${p.bowling_average !== null ? Number(p.bowling_average).toFixed(1) : "—"}</td>
          <td>${p.is_sample ? "" : `<button class="btn-danger-sm" data-del-player="${p.id}">Del</button>`}</td>
        </tr>
      `
      )
      .join("");

    tbody.querySelectorAll(".pick-player-cb").forEach((cb) => {
      cb.addEventListener("change", () => {
        const pid = Number(cb.dataset.pid);
        if (cb.checked) {
          if (state.selectedPlayerIds.size >= 4) {
            cb.checked = false;
            showToast("Select up to 4 players for comparison.", true);
            return;
          }
          state.selectedPlayerIds.add(pid);
        } else {
          state.selectedPlayerIds.delete(pid);
        }
        updateSelectedCount();
      });
    });

    tbody.querySelectorAll("[data-del-player]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = Number(btn.dataset.delPlayer);
        try {
          await api(`/api/players/${id}`, { method: "DELETE" });
          state.selectedPlayerIds.delete(id);
          updateSelectedCount();
          loadPlayers();
          loadStatus();
          showToast("Deleted player record.");
        } catch (err) {
          showToast(err.message, true);
        }
      });
    });
    updateSelectedCount();
  }

  function updateSelectedCount() {
    const n = state.selectedPlayerIds.size;
    $("selected-count").textContent = `${n} selected`;
    $("compare-players-btn").disabled = n < 2;
  }

  async function runPlayerComparison() {
    const ids = [...state.selectedPlayerIds];
    const focus = $("compare-focus").value;
    try {
      const res = await api("/api/compare-players", {
        method: "POST",
        body: JSON.stringify({ player_ids: ids, metric_focus: focus, save: true }),
      });
      const comp = res.comparison;
      $("player-compare-insights").innerHTML =
        comp.insights.map((i) => `<p style="margin:4px 0">• ${escapeHtml(i)}</p>`).join("") +
        `<p class="muted-text" style="font-size:11px;margin:6px 0 0">${escapeHtml(comp.note)}</p>`;

      destroyChart("playerCompare");
      const ctx = $("player-compare-chart").getContext("2d");
      const players = comp.players;
      state.charts.playerCompare = new Chart(ctx, {
        type: "bar",
        data: {
          labels: players.map((p) => p.name),
          datasets:
            focus === "bowling"
              ? [
                  { label: "Wickets", data: players.map((p) => p.wickets), backgroundColor: "rgba(16,185,129,0.85)", borderRadius: 5 },
                  { label: "Economy Rate", data: players.map((p) => p.economy_rate), backgroundColor: "rgba(245,158,11,0.85)", borderRadius: 5 },
                  { label: "Bowling Index", data: players.map((p) => p.bowling_index), backgroundColor: "rgba(56,189,248,0.85)", borderRadius: 5 },
                ]
              : [
                  { label: "Strike Rate", data: players.map((p) => p.strike_rate), backgroundColor: "rgba(16,185,129,0.85)", borderRadius: 5 },
                  { label: "Batting Avg", data: players.map((p) => p.batting_average), backgroundColor: "rgba(56,189,248,0.85)", borderRadius: 5 },
                  { label: "Comparative Index", data: players.map((p) => p.comparison_index), backgroundColor: "rgba(245,158,11,0.85)", borderRadius: 5 },
                ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { labels: { color: "#cbd5e1", font: { size: 11 } } } },
          scales: {
            x: { ticks: { color: "#9eb0c9" }, grid: { color: "rgba(30,49,80,0.4)" } },
            y: { beginAtZero: true, ticks: { color: "#9eb0c9" }, grid: { color: "rgba(30,49,80,0.4)" } },
          },
        },
      });
      loadStatus();
      showToast("Player comparison saved.");
    } catch (err) {
      showToast(err.message, true);
    }
  }

  // ── Scenario Simulator ─────────────────────────────────────────────────
  function initSimulator() {
    $("s-rate").addEventListener("input", () => {
      $("s-rate-display").textContent = `${Number($("s-rate").value).toFixed(1)} RPO`;
    });
    const updateBallLimit = () => {
      const format = $("s-format").value;
      const maxBalls = format === "T20" ? 120 : format === "ODI" ? 300 : 2700;
      $("s-balls").max = String(maxBalls);
      if (Number($("s-balls").value) > maxBalls) $("s-balls").value = maxBalls;
      $("s-balls-hint").textContent = format === "Test"
        ? "Maximum reference: 450 overs across five days."
        : `Maximum ${maxBalls} legal balls for ${format}.`;
    };
    $("s-format").addEventListener("change", updateBallLimit);
    updateBallLimit();

    $("sim-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const errBox = $("sim-form-error");
      errBox.hidden = true;
      const payload = {
        label: $("s-label").value.trim(),
        match_format: $("s-format").value,
        runs_required: Number($("s-runs").value),
        balls_remaining: Number($("s-balls").value),
        wickets_remaining: Number($("s-wickets").value),
        projected_scoring_rate: Number($("s-rate").value),
        save: true,
      };
      try {
        const res = await api("/api/simulate", {
          method: "POST",
          body: JSON.stringify(payload),
        });
        renderSimulation(res.simulation);
        loadStatus();
        showToast("Scenarios simulated (estimate only) & saved.");
      } catch (err) {
        errBox.textContent = err.message;
        errBox.hidden = false;
      }
    });
  }

  function renderSimulation(sim) {
    $("sim-rrr-badge").textContent = `RRR: ${sim.inputs.required_run_rate.toFixed(2)} RPO (${sim.inputs.overs_remaining} ov left)`;
    const tbody = $("sim-results-body");
    tbody.innerHTML = sim.scenarios
      .map((s) => {
        const cls = s.verdict === "Favorable" ? "tag" : s.verdict === "High Risk" ? "tag tag-warn" : "tag tag-danger";
        return `
          <tr>
            <td><strong>${escapeHtml(s.scenario_name)}</strong><div class="muted-text" style="font-size:11px">${escapeHtml(s.tactical_posture)}</div></td>
            <td class="mono">${s.run_rate.toFixed(2)}</td>
            <td class="mono">${s.projected_runs}</td>
            <td class="mono">${s.runs_margin >= 0 ? "+" : ""}${s.runs_margin}</td>
            <td class="mono">${escapeHtml(s.estimated_overs_needed)}</td>
            <td class="mono">~${s.estimated_wickets_lost} (heuristic)</td>
            <td><span class="${cls}">${escapeHtml(s.verdict)}</span></td>
          </tr>
        `;
      })
      .join("");

    destroyChart("simTrajectory");
    const ctx = $("sim-trajectory-chart").getContext("2d");
    const palette = ["#64748b", "#38bdf8", "#10b981", "#f59e0b", "#f43f5e"];
    const baseLabels = sim.scenarios[0].progression.map((pt) => `${pt.overs} ov`);

    const datasets = sim.scenarios.map((s, idx) => ({
      label: `${s.scenario_name} (${s.run_rate.toFixed(1)})`,
      data: s.progression.map((pt) => pt.runs_scored),
      borderColor: palette[idx % palette.length],
      backgroundColor: "transparent",
      borderWidth: s.scenario_name === "Baseline Projected" ? 3 : 2,
      tension: 0.25,
    }));
    datasets.push({
      label: `Target (${sim.inputs.runs_required} runs)`,
      data: baseLabels.map(() => sim.inputs.runs_required),
      borderColor: "#34d399",
      borderDash: [6, 5],
      borderWidth: 1.5,
      pointRadius: 0,
    });

    state.charts.simTrajectory = new Chart(ctx, {
      type: "line",
      data: { labels: baseLabels, datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { labels: { color: "#cbd5e1", font: { size: 11 } } } },
        scales: {
          x: { ticks: { color: "#9eb0c9" }, grid: { color: "rgba(30,49,80,0.4)" } },
          y: { beginAtZero: true, ticks: { color: "#9eb0c9" }, grid: { color: "rgba(30,49,80,0.4)" } },
        },
      },
    });
  }

  // ── Team Comparison ────────────────────────────────────────────────────
  function initTeamComparison() {
    $("tc-format").addEventListener("change", loadTeamOptions);
    $("team-compare-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const errBox = $("team-form-error");
      errBox.hidden = true;
      const fmt = $("tc-format").value;
      const teamA = $("tc-team-a").value;
      const teamB = $("tc-team-b").value;
      try {
        const res = await api("/api/compare-teams", {
          method: "POST",
          body: JSON.stringify({ match_format: fmt, team_a: teamA, team_b: teamB, save: true }),
        });
        renderTeamComparison(res.comparison);
        loadStatus();
        showToast("Team comparison saved.");
      } catch (err) {
        errBox.textContent = err.message;
        errBox.hidden = false;
      }
    });
  }

  async function loadTeamOptions() {
    const fmt = $("tc-format").value;
    try {
      const data = await api(`/api/teams?format=${encodeURIComponent(fmt)}`);
      const teams = data.teams || [];
      const opts = teams.map((t) => `<option value="${escapeHtml(t)}">${escapeHtml(t)}</option>`).join("");
      $("tc-team-a").innerHTML = opts;
      $("tc-team-b").innerHTML = opts;
      if (teams.length > 1) $("tc-team-b").selectedIndex = 1;
    } catch (err) {
      showToast(`Could not load teams: ${err.message}`, true);
    }
  }

  function renderTeamComparison(c) {
    $("team-results-area").hidden = false;
    $("tc-a-name").textContent = `${c.team_a.team_name} (${c.team_a.player_count} players)`;
    $("tc-a-score").textContent = `${c.team_a.total_runs}r / ${c.team_a.total_wickets}w`;
    const topA = c.team_a.top_bowler
      ? `${c.team_a.top_bowler.name} (${c.team_a.top_bowler.wickets}w)`
      : "Bowling: N/A";
    $("tc-a-top").textContent = `Top batter: ${c.team_a.top_batter.name} (${c.team_a.top_batter.runs}) • ${topA}`;

    $("tc-b-name").textContent = `${c.team_b.team_name} (${c.team_b.player_count} players)`;
    $("tc-b-score").textContent = `${c.team_b.total_runs}r / ${c.team_b.total_wickets}w`;
    const topB = c.team_b.top_bowler
      ? `${c.team_b.top_bowler.name} (${c.team_b.top_bowler.wickets}w)`
      : "Bowling: N/A";
    $("tc-b-top").textContent = `Top batter: ${c.team_b.top_batter.name} (${c.team_b.top_batter.runs}) • ${topB}`;

    $("tc-edge").textContent = c.overall_edge;
    const splitEntries = Object.entries(c.score_split).map(([k, v]) => `${k}: ${v}`).join(" | ");
    $("tc-split").textContent = `Category wins — ${splitEntries}`;

    $("tc-th-a").textContent = c.team_a.team_name;
    $("tc-th-b").textContent = c.team_b.team_name;
    $("team-breakdown-body").innerHTML = c.category_breakdown
      .map(
        (b) => `
        <tr>
          <td>${escapeHtml(b.metric)}</td>
          <td class="mono">${b.team_a == null ? "N/A" : escapeHtml(b.team_a)}</td>
          <td class="mono">${b.team_b == null ? "N/A" : escapeHtml(b.team_b)}</td>
          <td><span class="tag ${b.edge === "Even" ? "tag-subtle" : ""}">${escapeHtml(b.edge)}</span></td>
        </tr>
      `
      )
      .join("");

    destroyChart("teamCompare");
    const ctx = $("team-compare-chart").getContext("2d");
    // Normalize each category to a 0–100 relative index so runs do not dwarf
    // strike rate, average, boundaries, and wickets on one shared axis.
    const chartMetrics = [
      { key: "total_runs", label: "Total Runs", higher: true },
      { key: "team_strike_rate", label: "Team Strike Rate", higher: true },
      { key: "avg_batting_average", label: "Avg Player Batting Average", higher: true },
      { key: "total_boundaries", label: "Boundaries", higher: true },
      { key: "total_wickets", label: "Wickets", higher: true },
      { key: "team_economy", label: "Bowling Economy", higher: false },
    ];
    const chartLabels = [];
    const valuesA = [];
    const valuesB = [];
    const rawValues = [];
    chartMetrics.forEach((m) => {
      const a = c.team_a[m.key];
      const b = c.team_b[m.key];
      if (a == null || b == null) return;
      chartLabels.push(m.label);
      rawValues.push({ a, b, higher: m.higher });
      if (a === b) {
        valuesA.push(50);
        valuesB.push(50);
      } else {
        const high = Math.max(a, b);
        const low = Math.min(a, b);
        const highScore = high === 0 ? 50 : 100;
        const lowScore = high === 0 ? 50 : Math.round((low / high) * 100);
        const aIsBetter = m.higher ? a > b : a < b;
        valuesA.push(aIsBetter ? highScore : lowScore);
        valuesB.push(aIsBetter ? lowScore : highScore);
      }
    });
    state.charts.teamCompare = new Chart(ctx, {
      type: "bar",
      data: {
        labels: chartLabels,
        datasets: [
          { label: c.team_a.team_name, data: valuesA, backgroundColor: "rgba(16, 185, 129, 0.85)", borderRadius: 6 },
          { label: c.team_b.team_name, data: valuesB, backgroundColor: "rgba(56, 189, 248, 0.85)", borderRadius: 6 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: "#cbd5e1" } },
          tooltip: {
            callbacks: {
              label: (context) => {
                const raw = rawValues[context.dataIndex];
                const value = context.datasetIndex === 0 ? raw.a : raw.b;
                return `${context.dataset.label}: ${value} (relative index ${context.raw}/100)`;
              },
            },
          },
        },
        scales: {
          x: { ticks: { color: "#9eb0c9" }, grid: { color: "rgba(30,49,80,0.4)" } },
          y: { beginAtZero: true, max: 100, title: { display: true, text: "Relative index (higher is better)", color: "#9eb0c9" }, ticks: { color: "#9eb0c9" }, grid: { color: "rgba(30,49,80,0.4)" } },
        },
      },
    });
  }

  // ── Ask CricketIQ Chat ─────────────────────────────────────────────────
  function initChat() {
    document.querySelectorAll(".chip[data-prompt]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("chat-input").value = btn.dataset.prompt;
        $("chat-form").requestSubmit();
      });
    });

    $("clear-chat-btn").addEventListener("click", async () => {
      try {
        await api("/api/chat-history", { method: "DELETE" });
        loadChatHistory();
        showToast("Chat history cleared.");
      } catch (err) {
        showToast(err.message, true);
      }
    });

    $("chat-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const input = $("chat-input");
      const question = input.value.trim();
      if (!question) return;
      input.value = "";
      appendChatMessage({ role: "user", content: question });

      const sendBtn = $("chat-send-btn");
      sendBtn.disabled = true;
      sendBtn.textContent = "Thinking…";
      try {
        const matchContext = $("attach-context-toggle").checked ? state.activeMatchContext : null;
        const res = await api("/api/ask", {
          method: "POST",
          body: JSON.stringify({ question, match_context: matchContext }),
        });
        appendChatMessage({
          role: "assistant",
          content: res.answer,
          agent_mode: res.agent_mode,
          tool_trace: res.tool_trace,
          created_at: res.created_at,
        });
        loadStatus();
      } catch (err) {
        appendChatMessage({
          role: "assistant",
          content: `Error: ${err.message}`,
          agent_mode: "error",
          tool_trace: [],
        });
      } finally {
        sendBtn.disabled = false;
        sendBtn.textContent = "Send";
      }
    });
  }

  async function loadChatHistory() {
    try {
      const data = await api("/api/chat-history");
      const box = $("chat-messages");
      box.innerHTML = "";
      const msgs = data.messages || [];
      if (!msgs.length) {
        box.innerHTML = `
          <div class="chat-bubble assistant">
            <div class="chat-bubble-meta"><span class="tag">CricketIQ Agent</span><span>Ready</span></div>
            <div class="markdown-body">
              <p>Ask me to calculate run rates, required run rates, batting strike rates, bowling economy, compare saved players, or simulate chase scenarios. Every calculation executes a real tool in <code>cricket_tools.py</code>.</p>
            </div>
          </div>
        `;
        return;
      }
      msgs.forEach(appendChatMessage);
    } catch (err) {
      showToast(`Failed to load chat: ${err.message}`, true);
    }
  }

  function appendChatMessage(msg) {
    const box = $("chat-messages");
    const el = document.createElement("div");
    el.className = `chat-bubble ${msg.role}`;
    if (msg.role === "user") {
      el.textContent = msg.content;
    } else {
      const trace = msg.tool_trace || [];
      const modeBadge =
        msg.agent_mode === "gemini_live"
          ? '<span class="tag">Gemini Live</span>'
          : msg.agent_mode === "error"
          ? '<span class="tag tag-danger">Error</span>'
          : '<span class="tag tag-warn">Fallback Tool-Agent</span>';
      el.innerHTML = `
        <div class="chat-bubble-meta">
          ${modeBadge}
          <span>${trace.length} tool call${trace.length === 1 ? "" : "s"}</span>
          ${msg.created_at ? `<span class="mono">${escapeHtml(msg.created_at)}</span>` : ""}
        </div>
        <div class="markdown-body">${renderSimpleMarkdown(msg.content)}</div>
        ${trace.length ? `<div style="margin-top:10px" class="trace-list">${renderToolTrace(trace)}</div>` : ""}
      `;
    }
    box.appendChild(el);
    box.scrollTop = box.scrollHeight;
  }

  // ── History View ───────────────────────────────────────────────────────
  async function loadHistoryView() {
    try {
      const [hData, cData, sData] = await Promise.all([
        api("/api/history?limit=50"),
        api("/api/comparisons"),
        api("/api/simulations"),
      ]);

      const analyses = hData.history || [];
      $("hist-analyses-body").innerHTML = analyses.length
        ? analyses
            .map(
              (h) => `
              <tr>
                <td class="mono">#${h.id}</td>
                <td><span class="tag">${escapeHtml(h.match_format)}</span></td>
                <td>${escapeHtml(h.batting_team)} vs ${escapeHtml(h.bowling_team)}</td>
                <td class="mono">${h.current_score}/${h.wickets_lost}</td>
                <td class="mono">${h.overs_completed}.${h.balls_completed}</td>
                <td class="mono">${Number(h.current_run_rate).toFixed(2)} / ${h.required_run_rate !== null ? Number(h.required_run_rate).toFixed(2) : "—"}</td>
                <td>${escapeHtml(h.agent_mode === "gemini_live" ? "Gemini Live" : "Fallback")}</td>
                <td class="mono muted-text" style="font-size:11px">${escapeHtml(h.created_at)}</td>
                <td><button class="btn-danger-sm" data-del-hist="${h.id}">Delete</button></td>
              </tr>
            `
            )
            .join("")
        : '<tr><td colspan="9" class="table-empty">No saved match analyses yet.</td></tr>';

      $("hist-analyses-body").querySelectorAll("[data-del-hist]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          try {
            await api(`/api/history/${btn.dataset.delHist}`, { method: "DELETE" });
            loadHistoryView();
            loadStatus();
            showToast("Analysis deleted.");
          } catch (err) {
            showToast(err.message, true);
          }
        });
      });

      const comps = cData.comparisons || [];
      $("hist-comparisons-body").innerHTML = comps.length
        ? comps
            .map(
              (c) => `
              <tr>
                <td><span class="tag tag-info">${escapeHtml(c.comparison_type)}</span></td>
                <td>${escapeHtml(c.title)}</td>
                <td><span class="tag tag-subtle">${escapeHtml(c.match_format)}</span></td>
                <td class="mono muted-text" style="font-size:11px">${escapeHtml(c.created_at)}</td>
              </tr>
            `
            )
            .join("")
        : '<tr><td colspan="4" class="table-empty">No saved comparisons yet.</td></tr>';

      const sims = sData.simulations || [];
      $("hist-simulations-body").innerHTML = sims.length
        ? sims
            .map(
              (s) => `
              <tr>
                <td>${escapeHtml(s.label)}</td>
                <td><span class="tag tag-subtle">${escapeHtml(s.match_format)}</span></td>
                <td class="mono">${s.runs_required} off ${s.balls_remaining}b</td>
                <td class="mono">${s.wickets_remaining}</td>
                <td class="mono">${Number(s.projected_scoring_rate).toFixed(1)} RPO</td>
                <td class="mono muted-text" style="font-size:11px">${escapeHtml(s.created_at)}</td>
              </tr>
            `
            )
            .join("")
        : '<tr><td colspan="6" class="table-empty">No saved simulations yet.</td></tr>';
    } catch (err) {
      showToast(`History load error: ${err.message}`, true);
    }
  }

  // ── Bootstrap ──────────────────────────────────────────────────────────
  async function init() {
    initNavigation();
    initMatchAnalyzer();
    initPlayers();
    initSimulator();
    initTeamComparison();
    initChat();

    await Promise.all([loadStatus(), loadSampleScenarios(), loadDashboard()]);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
