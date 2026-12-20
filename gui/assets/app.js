import {
  checkApplicability,
  eventLabel,
  goalSatisfied,
  normalizeState,
  replayPlan,
  stateDiff,
  uniformCostSearch,
} from "./planner-core.js";

const POLICY_COLORS = {
  T1: "#4de0ba",
  T2: "#5cc8ee",
  T3: "#b39df3",
  T4: "#f0bf67",
  T5: "#ef8ca5",
  T6: "#8dd36f",
  T7: "#ff9f68",
  T8: "#65d6cf",
  T9: "#f08cff",
  T10: "#8ea8ff",
  T11: "#f5c96b",
};

const BASE_STATE_FIELDS = [
  "drawer",
  "white_container",
  "blue_block_location",
  "holding",
  "gripper",
  "contact_mode",
  "support_blue_block_location",
  "stack",
];

const FIELD_LABELS = {
  drawer: "drawer",
  white_container: "white container",
  blue_block_location: "blue block",
  holding: "holding",
  gripper: "gripper",
  contact_mode: "contact",
  support_blue_block_location: "support block",
  stack: "stack",
};

const STATE_VALUE_LABELS = {
  left_floor: "left_floor (왼쪽 바닥)",
  right_floor: "right_floor (오른쪽 바닥)",
};

const EVENT_TYPES_FOR_PLAYBACK = new Set(["start", "expand", "discover", "goal", "finish"]);

const app = {
  snapshot: null,
  scenario: null,
  search: null,
  uiEvents: [],
  uiEventIndex: 0,
  selectedNodeId: null,
  selectedTaskId: "T4",
  selectedSegmentId: null,
  playTimer: null,
};

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function formatNumber(value, digits = 2) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  return number.toLocaleString("ko-KR", { maximumFractionDigits: digits });
}

function policyStyle(policyId) {
  return `--policy-color:${POLICY_COLORS[policyId] ?? "#4de0ba"}`;
}

function shortOperatorName(id) {
  return String(id).split(".").slice(1).join(".") || id;
}

function stateValueLabel(value) {
  return STATE_VALUE_LABELS[value] ?? value;
}

function showToast(message) {
  const toast = $("#toast");
  toast.textContent = message;
  toast.classList.add("show");
  window.setTimeout(() => toast.classList.remove("show"), 1800);
}

async function loadSnapshot() {
  const response = await fetch("data/semantic_snapshot.json", { cache: "no-store" });
  if (!response.ok) throw new Error(`snapshot HTTP ${response.status}`);
  return response.json();
}

async function init() {
  try {
    app.snapshot = await loadSnapshot();
    bindNavigation();
    bindDialogs();
    buildScenarioSelector();
    buildStateEditors();
    buildOperatorToggles();
    bindPlannerControls();
    buildSemanticTaskSelector();
    renderEvidenceView();
    selectScenario(app.snapshot.scenarios[0].id);
    selectSemanticTask("T4");
    $("#snapshot-status").textContent = `${Object.keys(app.snapshot.tasks).length} tasks · ${app.snapshot.operators.length} ops`;
    $("#loading-screen").classList.add("hidden");
    window.setTimeout(() => runSearch(), 80);
  } catch (error) {
    $("#loading-screen").innerHTML = `
      <div class="status-pill status-fail">SNAPSHOT LOAD FAILED</div>
      <h2>GUI 자료를 불러오지 못했습니다</h2>
      <p>${escapeHtml(error.message)}</p>
      <p><code>./start_static_gui.sh</code>로 실행했는지 확인하세요.</p>`;
    console.error(error);
  }
}

function bindNavigation() {
  $$(".nav-tab").forEach((button) => {
    button.addEventListener("click", () => {
      $$(".nav-tab").forEach((item) => item.classList.toggle("active", item === button));
      $$(".view").forEach((view) => view.classList.remove("active"));
      $(`#view-${button.dataset.view}`).classList.add("active");
    });
  });
}

function bindDialogs() {
  $("#open-help").addEventListener("click", () => $("#help-dialog").showModal());
}

function buildScenarioSelector() {
  const select = $("#scenario-select");
  select.innerHTML = app.snapshot.scenarios
    .map((scenario) => `<option value="${escapeHtml(scenario.id)}">${escapeHtml(scenario.name_ko)}</option>`)
    .join("");
  select.addEventListener("change", () => selectScenario(select.value));
}

function buildStateEditors() {
  const schema = app.snapshot.world_state_schema;
  $("#initial-state-editor").innerHTML = BASE_STATE_FIELDS.map((field) => `
    <div class="state-field">
      <label for="initial-${field}" title="${field}">${escapeHtml(FIELD_LABELS[field])}</label>
      <select id="initial-${field}" data-initial-field="${field}">
        ${schema[field].map((value) => `<option value="${escapeHtml(value)}">${escapeHtml(stateValueLabel(value))}</option>`).join("")}
      </select>
    </div>`).join("");

  $("#goal-state-editor").innerHTML = BASE_STATE_FIELDS.map((field) => `
    <div class="state-field goal-field disabled" data-goal-row="${field}">
      <label for="goal-${field}" title="${field}">${escapeHtml(FIELD_LABELS[field])}</label>
      <input type="checkbox" data-goal-enabled="${field}" aria-label="${field} 목표 사용" />
      <select id="goal-${field}" data-goal-field="${field}" disabled>
        ${schema[field].map((value) => `<option value="${escapeHtml(value)}">${escapeHtml(stateValueLabel(value))}</option>`).join("")}
      </select>
    </div>`).join("");

  $$('[data-goal-enabled]').forEach((checkbox) => {
    checkbox.addEventListener("change", () => {
      const field = checkbox.dataset.goalEnabled;
      const row = $(`[data-goal-row="${field}"]`);
      const select = $(`[data-goal-field="${field}"]`);
      select.disabled = !checkbox.checked;
      row.classList.toggle("disabled", !checkbox.checked);
    });
  });
}

function buildOperatorToggles() {
  const container = $("#operator-toggle-list");
  container.innerHTML = app.snapshot.operators.map((operator) => `
    <label class="operator-toggle" style="${policyStyle(operator.policy_id)}" title="${escapeHtml(operator.id)}">
      <input type="checkbox" data-operator-enabled="${escapeHtml(operator.id)}" checked />
      <span class="task-chip">${escapeHtml(operator.policy_id)}</span>
      <span class="op-short">${escapeHtml(shortOperatorName(operator.planner_alias ?? operator.id))}</span>
    </label>`).join("");
  $$('[data-operator-enabled]').forEach((checkbox) => checkbox.addEventListener("change", updateOperatorCount));
  updateOperatorCount();
}

function updateOperatorCount() {
  const enabled = $$('[data-operator-enabled]:checked').length;
  $("#operator-count-badge").textContent = `${enabled}/${app.snapshot.operators.length}`;
}

function bindPlannerControls() {
  $("#run-search").addEventListener("click", runSearch);
  $("#reset-experiment").addEventListener("click", () => selectScenario(app.scenario.id));
  $("#enable-all-operators").addEventListener("click", () => {
    $$('[data-operator-enabled]').forEach((checkbox) => { checkbox.checked = true; });
    updateOperatorCount();
  });
  $("#disable-all-operators").addEventListener("click", () => {
    $$('[data-operator-enabled]').forEach((checkbox) => { checkbox.checked = false; });
    updateOperatorCount();
  });

  $("#event-start").addEventListener("click", () => setUiEventIndex(0));
  $("#event-prev").addEventListener("click", () => setUiEventIndex(app.uiEventIndex - 1));
  $("#event-next").addEventListener("click", () => setUiEventIndex(app.uiEventIndex + 1));
  $("#event-end").addEventListener("click", () => setUiEventIndex(app.uiEvents.length - 1));
  $("#event-play").addEventListener("click", togglePlayback);
  $("#event-slider").addEventListener("input", (event) => setUiEventIndex(Number(event.target.value)));
}

function selectScenario(scenarioId) {
  stopPlayback();
  app.scenario = app.snapshot.scenarios.find((scenario) => scenario.id === scenarioId);
  if (!app.scenario) return;
  $("#scenario-select").value = scenarioId;
  $("#scenario-description").textContent = app.scenario.description_ko;

  const initial = normalizeState(app.scenario.initial_state);
  for (const field of BASE_STATE_FIELDS) {
    $(`[data-initial-field="${field}"]`).value = initial[field];
  }
  for (const field of BASE_STATE_FIELDS) {
    const enabled = Object.hasOwn(app.scenario.goal, field);
    const checkbox = $(`[data-goal-enabled="${field}"]`);
    const select = $(`[data-goal-field="${field}"]`);
    checkbox.checked = enabled;
    select.disabled = !enabled;
    select.value = enabled ? app.scenario.goal[field] : app.snapshot.world_state_schema[field][0];
    $(`[data-goal-row="${field}"]`).classList.toggle("disabled", !enabled);
  }
  const allowed = app.scenario.enabled_operators ? new Set(app.scenario.enabled_operators) : null;
  $$('[data-operator-enabled]').forEach((checkbox) => {
    checkbox.checked = allowed ? allowed.has(checkbox.dataset.operatorEnabled) : true;
  });
  $("#switch-penalty").value = app.snapshot.default_cost.policy_switch_penalty;
  $("#continuation-penalty").value = app.snapshot.default_cost.same_policy_continuation_penalty;
  $("#forward-only").checked = true;
  $("#level2-only").checked = false;
  updateOperatorCount();
  clearSearchView();
}

function level2TransitionAdmission(previous, successor) {
  if (!previous || previous.policy_id === successor.policy_id) {
    return { admitted: true, reasons: [] };
  }
  const evidence = findBaselineEdge(previous.id, successor.id);
  if (evidence?.runtime_contract_compatible) {
    return { admitted: true, reasons: [] };
  }
  return {
    admitted: false,
    reasons: [{
      code: "level2_edge_unavailable",
      source: previous.id,
      successor: successor.id,
      text: `Level 2 registry 미등록: ${previous.id} → ${successor.id}`,
    }],
  };
}

function collectExperiment() {
  const initialState = {};
  for (const field of BASE_STATE_FIELDS) initialState[field] = $(`[data-initial-field="${field}"]`).value;
  const goal = {};
  for (const field of BASE_STATE_FIELDS) {
    if ($(`[data-goal-enabled="${field}"]`).checked) goal[field] = $(`[data-goal-field="${field}"]`).value;
  }
  const enabledIds = new Set(
    $$('[data-operator-enabled]:checked').map((checkbox) => checkbox.dataset.operatorEnabled),
  );
  const level2Only = $("#level2-only").checked;
  return {
    initialState,
    goal,
    operators: app.snapshot.operators.filter((operator) => enabledIds.has(operator.id)),
    policySwitchPenalty: Number($("#switch-penalty").value),
    samePolicyContinuationPenalty: Number($("#continuation-penalty").value),
    forwardOnly: $("#forward-only").checked,
    level2Only,
    transitionAdmission: level2Only ? level2TransitionAdmission : null,
  };
}

function runSearch() {
  stopPlayback();
  const experiment = collectExperiment();
  if (!Object.keys(experiment.goal).length) {
    showToast("Goal predicate를 하나 이상 선택하세요.");
    return;
  }
  if (!experiment.operators.length) {
    showToast("활성 operator가 없습니다.");
    return;
  }
  try {
    app.search = uniformCostSearch({
      ...experiment,
      maxExpansions: 10000,
      maxPlans: 3,
    });
    app.search.experiment = experiment;
    app.uiEvents = app.search.events
      .map((event, originalIndex) => ({ ...event, original_index: originalIndex }))
      .filter((event) => EVENT_TYPES_FOR_PLAYBACK.has(event.type));
    app.uiEventIndex = Math.max(0, app.uiEvents.length - 1);
    app.selectedNodeId = app.search.plans[0]?.goal_node_id ?? app.search.graph.initial_node_id;
    renderSearchResult();
    setUiEventIndex(app.uiEventIndex);
  } catch (error) {
    console.error(error);
    showToast(error.message);
  }
}

function clearSearchView() {
  app.search = null;
  app.uiEvents = [];
  app.selectedNodeId = null;
  $(".verdict-card").className = "verdict-card";
  $("#result-indicator").className = "result-indicator idle";
  $("#result-title").textContent = "Dijkstra 실행 대기";
  $("#result-subtitle").textContent = "조건을 바꾼 뒤 실행 버튼을 누르세요.";
  $("#result-metrics").innerHTML = "";
  $("#policy-sequence").innerHTML = "";
  $("#plan-graph").className = "plan-graph empty-state";
  $("#plan-graph").textContent = "Dijkstra를 실행하면 world state와 operator 경로가 표시됩니다.";
  $("#replay-timeline").className = "replay-timeline empty-state";
  $("#replay-timeline").textContent = "선택된 계획이 없습니다.";
  $("#edge-readiness").innerHTML = "";
  $("#state-space-graph").innerHTML = "";
  $("#state-inspector").className = "empty-state";
  $("#state-inspector").textContent = "graph node를 클릭하거나 탐색을 재생하세요.";
  $("#goal-badge").textContent = "미실행";
  $("#goal-badge").className = "status-pill";
}

function renderSearchResult() {
  const found = app.search.status === "PLAN_FOUND";
  const plan = app.search.plans[0];
  const level2Only = app.search.experiment.level2Only;
  $(".verdict-card").className = `verdict-card ${found ? "success" : "failure"}`;
  $("#result-indicator").className = `result-indicator ${found ? "success" : "failure"}`;
  $("#result-title").textContent = found
    ? level2Only ? "LEVEL 2-CONSTRAINED PLAN FOUND" : "SYMBOLIC PLAN FOUND"
    : level2Only ? "NO LEVEL 2-CONSTRAINED PLAN" : "NO SYMBOLIC PLAN";
  $("#result-subtitle").textContent = found
    ? level2Only
      ? "모든 cross-policy 전환이 FLEXIBLE verified command-free Level 2 registry에 있습니다. 물리 성공을 뜻하지는 않습니다."
      : "이 판정은 semantic precondition/effect와 비용에 대한 LEVEL 1 결과입니다."
    : level2Only
      ? "현재 Level 2 registry 전환만으로는 목표 경로가 없습니다."
      : "현재 초기 상태·목표·operator 조합에서는 경로가 없습니다.";
  $("#result-metrics").innerHTML = [
    ["cost", plan ? formatNumber(plan.total_cost) : "—"],
    ["expanded", formatNumber(app.search.diagnostics.expanded_states, 0)],
    ["generated", formatNumber(app.search.diagnostics.generated_states, 0)],
    ["plans", formatNumber(app.search.plans.length, 0)],
    ["mode", level2Only ? "L2" : "L1"],
  ].map(([label, value]) => `<div class="metric"><strong>${value}</strong><span>${label}</span></div>`).join("");

  if (plan) {
    $("#policy-sequence").innerHTML = plan.policy_sequence.map((policy, index) => `
      ${index ? '<span class="policy-arrow">→</span>' : ""}
      <span class="policy-pill" style="${policyStyle(policy)}">${escapeHtml(policy)}</span>`).join("");
    renderPlanGraph(plan);
    renderReplay(plan);
    renderEdgeReadiness(plan);
  } else {
    $("#policy-sequence").innerHTML = "";
    $("#plan-graph").className = "plan-graph empty-state";
    $("#plan-graph").textContent = "goal에 도달한 경로가 없습니다. state inspector에서 operator 거부 이유를 확인하세요.";
    $("#replay-timeline").className = "replay-timeline empty-state";
    $("#replay-timeline").textContent = "NO_PLAN";
    $("#goal-badge").textContent = "GOAL 불충족";
    $("#goal-badge").className = "status-pill status-fail";
    $("#edge-readiness").innerHTML = '<div class="empty-state">선택 경로가 없어 평가할 edge가 없습니다.</div>';
  }
  $("#event-slider").max = Math.max(0, app.uiEvents.length - 1);
}

function stateSummary(state) {
  return [
    `drawer=${state.drawer}`,
    `block=${state.blue_block_location}`,
    `holding=${state.holding}`,
    `gripper=${state.gripper}`,
  ];
}

function renderPlanGraph(plan) {
  const nodes = [plan.steps[0]?.state_before ?? app.search.experiment.initialState, ...plan.steps.map((step) => step.state_after)];
  const html = ['<div class="plan-flow">'];
  nodes.forEach((state, index) => {
    html.push(`
      <button class="plan-node" type="button" data-plan-state="${index}">
        <span class="node-index">STATE ${index}</span>
        <strong>${index === 0 ? "Initial" : index === nodes.length - 1 ? "Goal candidate" : "Intermediate"}</strong>
        ${stateSummary(state).map((line) => `<p>${escapeHtml(line)}</p>`).join("")}
      </button>`);
    if (index < plan.steps.length) {
      const step = plan.steps[index];
      html.push(`
        <div class="plan-edge">
          <button type="button" data-operator-dialog="${escapeHtml(step.operator)}">${escapeHtml(step.operator)}<br>+${formatNumber(step.cost.total)}</button>
        </div>`);
    }
  });
  html.push("</div>");
  $("#plan-graph").className = "plan-graph";
  $("#plan-graph").innerHTML = html.join("");
  $$('[data-operator-dialog]').forEach((button) => button.addEventListener("click", () => openOperatorDialog(button.dataset.operatorDialog)));
  $$('[data-plan-state]').forEach((button) => button.addEventListener("click", () => {
    const state = nodes[Number(button.dataset.planState)];
    renderStateInspectorByState(state, `선택 경로 STATE ${button.dataset.planState}`);
  }));
}

function renderReplay(plan) {
  const lookup = new Map(app.snapshot.operators.map((operator) => [operator.id, operator]));
  const states = replayPlan(app.search.experiment.initialState, plan, lookup, { forwardOnly: app.search.experiment.forwardOnly });
  $("#replay-timeline").className = "replay-timeline";
  $("#replay-timeline").innerHTML = states.map((state, index) => {
    const diffs = index ? stateDiff(states[index - 1], state).filter((diff) => !diff.field.startsWith("cursor_") && diff.field !== "last_policy") : [];
    return `
      <article class="replay-step">
        <div class="replay-dot">${index}</div>
        <strong>${index ? escapeHtml(plan.operators[index - 1]) : "START"}</strong>
        <div>${diffs.length ? diffs.map((diff) => `<span class="change-chip">${escapeHtml(diff.field)}: ${escapeHtml(diff.before)}→${escapeHtml(diff.after)}</span>`).join("") : '<span class="change-chip">initial state</span>'}</div>
      </article>`;
  }).join("");
  const satisfied = goalSatisfied(states.at(-1), app.search.experiment.goal);
  $("#goal-badge").textContent = satisfied ? "GOAL SATISFIED" : "GOAL FAILED";
  $("#goal-badge").className = `status-pill ${satisfied ? "status-safe" : "status-fail"}`;
}

function findBaselineEdge(source, successor) {
  return app.snapshot.baseline_validation.v2_edge_shadow_validation.find(
    (edge) => edge.source_operator === source && edge.successor_operator === successor,
  );
}

function renderEdgeReadiness(plan) {
  const cards = [];
  for (let index = 0; index < plan.operators.length - 1; index += 1) {
    const sourceId = plan.operators[index];
    const successorId = plan.operators[index + 1];
    const source = app.snapshot.operators.find((operator) => operator.id === sourceId);
    const successor = app.snapshot.operators.find((operator) => operator.id === successorId);
    const baseline = findBaselineEdge(sourceId, successorId);
    const samePolicy = source.policy_id === successor.policy_id;
    let steps;
    let missing;
    let type;
    if (samePolicy) {
      steps = [true, true, true, true, false];
      missing = ["동일 ACT policy 내부 forward continuation — 별도 Bridge edge가 아님", "physical success는 이 GUI에서 검증하지 않음"];
      type = "same_policy_forward_continuation";
    } else if (baseline) {
      steps = [baseline.symbolic.valid, baseline.structural_runtime_mapping, baseline.exact_episode_manifest_ready, baseline.policy_shadow_ready, baseline.physical_validation_performed];
      missing = baseline.missing_runtime_work;
      type = baseline.symbolic.transition_type;
    } else {
      steps = [true, false, false, false, false];
      missing = ["이 operator pair에 대한 V2 edge shadow 분류 자료 없음"];
      type = "unclassified_transition";
    }
    const labels = ["symbolic", "V2 구조", "exact edge", "B shadow", "physical"];
    cards.push(`
      <article class="edge-card">
        <div class="edge-title">${escapeHtml(sourceId)} → ${escapeHtml(successorId)}</div>
        <div class="field-hint">${escapeHtml(type)}</div>
        <div class="readiness-ladder">
          ${labels.map((label, stepIndex) => `<span class="readiness-step ${steps[stepIndex] ? "pass" : "fail"}">${label}</span>`).join("")}
        </div>
        <ul>${missing.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul>
      </article>`);
  }
  $("#edge-readiness").innerHTML = cards.join("") || '<div class="empty-state">단일 operator 계획입니다.</div>';
}

function togglePlayback() {
  if (app.playTimer) {
    stopPlayback();
    return;
  }
  if (!app.uiEvents.length) return;
  if (app.uiEventIndex >= app.uiEvents.length - 1) setUiEventIndex(0);
  $("#event-play").textContent = "Ⅱ";
  app.playTimer = window.setInterval(() => {
    if (app.uiEventIndex >= app.uiEvents.length - 1) {
      stopPlayback();
      return;
    }
    setUiEventIndex(app.uiEventIndex + 1);
  }, 220);
}

function stopPlayback() {
  if (app.playTimer) window.clearInterval(app.playTimer);
  app.playTimer = null;
  $("#event-play").textContent = "▶";
}

function setUiEventIndex(index) {
  if (!app.uiEvents.length) return;
  app.uiEventIndex = Math.max(0, Math.min(index, app.uiEvents.length - 1));
  const event = app.uiEvents[app.uiEventIndex];
  $("#event-slider").value = app.uiEventIndex;
  $("#event-counter").textContent = `${app.uiEventIndex + 1} / ${app.uiEvents.length}`;
  renderEventDetail(event);
  renderStateSpaceGraph(event.original_index, event);
  const eventNode = event.node_id ?? event.to_node_id ?? event.from_node_id;
  if (eventNode) {
    app.selectedNodeId = eventNode;
    renderStateInspector(eventNode, `${eventLabel(event)} · ${eventNode}`);
  }
}

function renderEventDetail(event) {
  const parts = [`<strong>${escapeHtml(eventLabel(event))}</strong>`];
  if (event.node_id) parts.push(`<span class="mono-badge">${escapeHtml(event.node_id)}</span>`);
  if (event.operator_id) parts.push(`<div>operator: <code>${escapeHtml(event.operator_id)}</code></div>`);
  if (event.type === "expand") parts.push(`<div>누적 cost ${formatNumber(event.cost)} · frontier ${event.frontier_size} · depth ${event.depth}</div>`);
  if (event.type === "discover") parts.push(`<div>${escapeHtml(event.from_node_id)} → ${escapeHtml(event.to_node_id)} · 누적 cost ${formatNumber(event.total_cost)}</div>`);
  if (event.type === "goal") parts.push(`<div>목표 predicate를 모두 만족했습니다. cost=${formatNumber(event.cost)}</div>`);
  if (event.type === "finish") parts.push(`<div>status=${escapeHtml(event.status)} · expanded=${event.expanded_states} · generated=${event.generated_states}</div>`);
  $("#search-event-detail").className = "event-detail";
  $("#search-event-detail").innerHTML = parts.join(" ");
}

function graphVisibility(originalEventIndex) {
  const discovered = new Set([app.search.graph.initial_node_id]);
  const expanded = new Set();
  for (let index = 0; index <= originalEventIndex; index += 1) {
    const event = app.search.events[index];
    if (!event) continue;
    if (event.type === "discover") discovered.add(event.to_node_id);
    if (event.type === "expand") expanded.add(event.node_id);
  }
  return { discovered, expanded };
}

function renderStateSpaceGraph(originalEventIndex, currentEvent) {
  const svg = $("#state-space-graph");
  if (!app.search) { svg.innerHTML = ""; return; }
  const { discovered, expanded } = graphVisibility(originalEventIndex);
  const pathNodes = new Set(app.search.graph.path_node_ids);
  const pathEdges = new Set(app.search.graph.path_edge_ids);
  const visibleNodes = app.search.graph.nodes
    .filter((node) => discovered.has(node.id))
    .sort((a, b) => a.depth - b.depth || a.best_cost - b.best_cost || a.id.localeCompare(b.id));
  const maxVisible = 240;
  const included = visibleNodes.length <= maxVisible
    ? visibleNodes
    : [...visibleNodes.filter((node) => pathNodes.has(node.id)), ...visibleNodes.filter((node) => !pathNodes.has(node.id)).slice(-Math.max(0, maxVisible - pathNodes.size))];
  const includedIds = new Set(included.map((node) => node.id));
  const layers = new Map();
  for (const node of included) {
    if (!layers.has(node.depth)) layers.set(node.depth, []);
    layers.get(node.depth).push(node);
  }
  const positions = new Map();
  let maxLayer = 1;
  for (const [depth, nodes] of layers) {
    nodes.sort((a, b) => a.best_cost - b.best_cost || a.id.localeCompare(b.id));
    maxLayer = Math.max(maxLayer, nodes.length);
    nodes.forEach((node, index) => positions.set(node.id, { x: 55 + depth * 145, y: 34 + index * 39 }));
  }
  const maxDepth = Math.max(0, ...included.map((node) => node.depth));
  const width = Math.max(620, 110 + maxDepth * 145);
  const height = Math.max(315, 72 + maxLayer * 39);
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("width", width);
  svg.setAttribute("height", height);

  const edgeMarkup = app.search.graph.edges
    .filter((edge) => edge.created_event <= originalEventIndex && includedIds.has(edge.from) && includedIds.has(edge.to))
    .map((edge) => {
      const from = positions.get(edge.from);
      const to = positions.get(edge.to);
      return `<line class="graph-edge visible ${pathEdges.has(edge.id) ? "path" : ""}" x1="${from.x}" y1="${from.y}" x2="${to.x}" y2="${to.y}" />`;
    }).join("");
  const currentNode = currentEvent.node_id ?? currentEvent.to_node_id ?? currentEvent.from_node_id;
  const nodeMarkup = included.map((node) => {
    const position = positions.get(node.id);
    const classes = ["graph-node"];
    if (node.id === app.search.graph.initial_node_id) classes.push("initial");
    if (expanded.has(node.id)) classes.push("expanded"); else classes.push("frontier");
    if (pathNodes.has(node.id)) classes.push("path");
    if (node.id === currentNode || node.id === app.selectedNodeId) classes.push("current");
    return `<g class="${classes.join(" ")}" data-node-id="${node.id}" transform="translate(${position.x} ${position.y})">
      <circle r="11"></circle><text y="2.6">${node.id.replace("N", "")}</text>
    </g>`;
  }).join("");
  const note = visibleNodes.length > maxVisible
    ? `<text x="10" y="${height - 10}" fill="#91a8ae" font-size="9">표시 상한 ${maxVisible}/${visibleNodes.length} nodes · 탐색 계산은 전체 상태 사용</text>`
    : "";
  svg.innerHTML = `${edgeMarkup}${nodeMarkup}${note}`;
  svg.querySelectorAll('[data-node-id]').forEach((node) => node.addEventListener("click", () => {
    app.selectedNodeId = node.dataset.nodeId;
    renderStateSpaceGraph(originalEventIndex, currentEvent);
    renderStateInspector(node.dataset.nodeId, `graph node ${node.dataset.nodeId}`);
  }));
}

function renderStateInspector(nodeId, title) {
  const node = app.search.graph.nodes.find((candidate) => candidate.id === nodeId);
  if (!node) return;
  renderStateInspectorByState(node.state, `${title} · cost ${formatNumber(node.best_cost)}`);
}

function renderStateInspectorByState(stateInput, title) {
  const state = normalizeState(stateInput);
  const activeOperators = app.search?.experiment.operators ?? app.snapshot.operators;
  const checks = activeOperators.map((operator) => ({
    operator,
    check: checkApplicability(state, operator, { forwardOnly: app.search?.experiment.forwardOnly ?? true }),
  })).sort((a, b) => Number(b.check.applicable) - Number(a.check.applicable) || a.operator.id.localeCompare(b.operator.id));
  const coreRows = [
    ...BASE_STATE_FIELDS,
    "last_policy",
    "cursor_t1",
    "cursor_t2",
    "cursor_t3",
    "cursor_t4",
    "cursor_t5",
    "cursor_t6",
    "cursor_t7",
    "cursor_t8",
  ];
  $("#state-inspector").className = "";
  $("#state-inspector").innerHTML = `
    <p class="field-hint">${escapeHtml(title)}</p>
    <table class="state-table"><tbody>
      ${coreRows.map((field) => `<tr><th>${escapeHtml(field)}</th><td>${escapeHtml(state[field])}</td></tr>`).join("")}
    </tbody></table>
    <div class="applicability-list">
      ${checks.map(({ operator, check }) => `
        <div class="applicability-item ${check.applicable ? "pass" : "fail"}" style="${policyStyle(operator.policy_id)}">
          <strong>${check.applicable ? "✓" : "×"} ${escapeHtml(operator.id)}</strong>
          <span>${check.applicable ? "적용 가능" : escapeHtml(check.reasons[0]?.text ?? "적용 불가")}</span>
        </div>`).join("")}
    </div>`;
}

function buildSemanticTaskSelector() {
  $("#task-selector").innerHTML = Object.keys(app.snapshot.tasks).map((taskId) => {
    const task = app.snapshot.tasks[taskId];
    return `<button class="task-button" type="button" data-task-id="${taskId}" style="${policyStyle(taskId)}">
      <strong>${taskId}</strong><span>${escapeHtml(task.task_description)}</span>
    </button>`;
  }).join("");
  $$('[data-task-id]').forEach((button) => button.addEventListener("click", () => selectSemanticTask(button.dataset.taskId)));
}

function selectSemanticTask(taskId) {
  app.selectedTaskId = taskId;
  const task = app.snapshot.tasks[taskId];
  app.selectedSegmentId = task.segments[0]?.segment_id ?? null;
  $$('[data-task-id]').forEach((button) => button.classList.toggle("active", button.dataset.taskId === taskId));
  $(".semantic-hero").style.setProperty("--policy-color", POLICY_COLORS[taskId]);
  $("#semantic-task-id").textContent = `${taskId} · ${task.semantic_evidence.semantic_robot_executable ? "executable artifact" : "analysis artifact"}`;
  $("#semantic-task-title").textContent = task.task_description;
  $("#semantic-task-description").textContent = `dataset ${task.dataset_repo_id ?? task.dataset_root} · component-median phase support (실제 단일 대표 episode 아님)`;
  $("#semantic-task-metrics").innerHTML = [
    ["episodes", task.episode_count],
    ["frames", formatNumber(task.total_frames, 0)],
    ["segments", task.segments.length],
    ["fps", task.fps],
  ].map(([label, value]) => `<div class="metric"><strong>${value}</strong><span>${label}</span></div>`).join("");
  renderSemanticTimeline(task);
  renderSemanticOperators(task);
  if (app.selectedSegmentId) selectSemanticSegment(taskId, app.selectedSegmentId);
}

function renderSemanticTimeline(task) {
  const maxPath = Math.max(...task.segments.map((segment) => Number(segment.path_length_mm?.median ?? 1)));
  $("#semantic-timeline").innerHTML = task.segments.map((segment) => {
    const grow = Math.max(.65, Math.sqrt(Number(segment.path_length_mm?.median ?? 1) / maxPath) * 1.7);
    return `<button class="segment-block" type="button" data-segment-id="${segment.segment_id}" style="${policyStyle(task.task_id)};flex:${grow}">
      <span class="segment-id">${escapeHtml(segment.segment_id)} · ${escapeHtml(segment.start_anchor)}→${escapeHtml(segment.end_anchor)}</span>
      <span class="confidence">${escapeHtml(segment.confidence)}</span>
      <strong>${escapeHtml(segment.label_ko || segment.semantic_label)}</strong>
      <p>${escapeHtml(segment.gripper_semantics)}</p>
      <p>median path ${formatNumber(segment.path_length_mm?.median)} mm</p>
    </button>`;
  }).join("");
  $$('[data-segment-id]').forEach((button) => button.addEventListener("click", () => selectSemanticSegment(task.task_id, button.dataset.segmentId)));

  $("#semantic-event-row").innerHTML = task.events.map((event) => `
    <button class="event-chip" type="button" data-semantic-event="${escapeHtml(event.event_id)}">
      <strong>${escapeHtml(event.event_id)}</strong>
      <span>${escapeHtml(event.label_ko || event.semantic_label)}</span>
      <span>${escapeHtml(event.gripper_change)}</span>
    </button>`).join("");
  $$('[data-semantic-event]').forEach((button) => button.addEventListener("click", () => renderSemanticEventDetail(task, button.dataset.semanticEvent)));
}

function selectSemanticSegment(taskId, segmentId) {
  const task = app.snapshot.tasks[taskId];
  const segment = task.segments.find((item) => item.segment_id === segmentId);
  if (!segment) return;
  app.selectedSegmentId = segmentId;
  $$('[data-segment-id]').forEach((button) => button.classList.toggle("active", button.dataset.segmentId === segmentId));
  $("#semantic-detail-title").textContent = `${segment.segment_id} · ${segment.label_ko || segment.semantic_label}`;
  $("#semantic-detail").className = "";
  $("#semantic-detail").innerHTML = `
    <div class="kv-grid">
      <div class="kv"><span>parent subgoal</span><strong>${escapeHtml(segment.parent_subgoal)}</strong></div>
      <div class="kv"><span>object</span><strong>${escapeHtml(segment.manipulated_object)}</strong></div>
      <div class="kv"><span>path median</span><strong>${formatNumber(segment.path_length_mm?.median)} mm</strong></div>
      <div class="kv"><span>phase residual p90 mean</span><strong>${formatNumber(segment.phase_residual_mm?.p90_mean)} mm</strong></div>
    </div>
    <div class="semantic-state-flow">
      ${renderMiniState(segment.entry_state, "ENTRY")}
      <span class="flow-arrow">→</span>
      ${renderMiniState(segment.exit_state, "EXIT")}
    </div>
    <div class="kv-grid">
      <div class="kv"><span>anchor</span><strong>${escapeHtml(segment.start_anchor)} → ${escapeHtml(segment.end_anchor)}</strong></div>
      <div class="kv"><span>gripper</span><strong>${escapeHtml(segment.gripper_semantics)}</strong></div>
      <div class="kv"><span>confidence</span><strong>${escapeHtml(segment.confidence)}</strong></div>
      <div class="kv"><span>mapped operator</span><strong>${escapeHtml(segment.operator_ids.join(", ") || "none")}</strong></div>
    </div>
    <ul class="evidence-list">${segment.evidence.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul>`;
}

function renderMiniState(state, label) {
  return `<div class="mini-state"><b>${label}</b><br>${Object.entries(state).map(([key, value]) => `${escapeHtml(key)}=${escapeHtml(value)}`).join("<br>")}</div>`;
}

function renderSemanticEventDetail(task, eventId) {
  const event = task.events.find((item) => item.event_id === eventId);
  if (!event) return;
  $("#semantic-detail-title").textContent = `${event.event_id} · ${event.label_ko || event.semantic_label}`;
  $("#semantic-detail").className = "";
  $("#semantic-detail").innerHTML = `
    <div class="kv-grid">
      <div class="kv"><span>gripper change</span><strong>${escapeHtml(event.gripper_change)}</strong></div>
      <div class="kv"><span>semantic effect</span><strong>${escapeHtml(event.semantic_effect)}</strong></div>
      <div class="kv"><span>object</span><strong>${escapeHtml(event.manipulated_object)}</strong></div>
      <div class="kv"><span>confidence</span><strong>${escapeHtml(event.confidence)}</strong></div>
    </div>
    <div class="kv" style="margin-top:10px"><span>representative TCP position (component statistic)</span><strong>[${(event.representative_position_mm ?? []).map((value) => formatNumber(value)).join(", ")}] mm</strong></div>
    <p class="field-hint">이 위치는 event 대표 통계이며 mandatory runtime waypoint가 아닙니다.</p>`;
}

function renderSemanticOperators(task) {
  const operators = app.snapshot.operators.filter((operator) => operator.policy_id === task.task_id);
  $("#semantic-operators").innerHTML = operators.map((operator) => `
    <button class="operator-card" type="button" data-semantic-operator="${escapeHtml(operator.id)}" style="${policyStyle(task.task_id)}">
      <strong>${escapeHtml(operator.planner_alias ?? operator.id)}</strong>
      <p>runtime ID ${escapeHtml(operator.id)} · ${escapeHtml(operator.semantic_segment_ids.join(" + "))} · order ${operator.entry_order}→${operator.exit_order}</p>
      <p>${escapeHtml(Object.entries(operator.effects).map(([key, value]) => `${key}=${value}`).join(" · "))}</p>
    </button>`).join("");
  $$('[data-semantic-operator]').forEach((button) => button.addEventListener("click", () => openOperatorDialog(button.dataset.semanticOperator)));
}

function openOperatorDialog(operatorId) {
  const operator = app.snapshot.operators.find((item) => item.id === operatorId);
  if (!operator) return;
  const audit = operator.audit ?? {};
  const frame = audit.frame_interval ?? {};
  $("#operator-dialog-content").innerHTML = `
    <p class="eyebrow" style="color:${POLICY_COLORS[operator.policy_id]}">${escapeHtml(operator.policy_id)} · INTERIOR POLICY OPERATOR</p>
    <h2>${escapeHtml(operator.planner_alias ?? operator.id)}</h2>
    <p class="field-hint">runtime ID ${escapeHtml(operator.id)} · semantic segments ${escapeHtml(operator.semantic_segment_ids.join(", "))} · forward order ${operator.entry_order}→${operator.exit_order} · base cost ${operator.base_cost}</p>
    <div class="contract-grid">
      <div class="contract-box"><h4>Preconditions</h4>${Object.entries(operator.preconditions).map(([key, value]) => `<code>${escapeHtml(key)} = ${escapeHtml(value)}</code>`).join("")}</div>
      <div class="contract-box"><h4>Effects</h4>${Object.entries(operator.effects).map(([key, value]) => `<code>${escapeHtml(key)} := ${escapeHtml(value)}</code>`).join("")}</div>
    </div>
    <div class="kv-grid" style="margin-top:10px">
      <div class="kv"><span>raw episode support</span><strong>${formatNumber(frame.episode_count, 0)} episodes</strong></div>
      <div class="kv"><span>frame interval median</span><strong>${formatNumber(frame.start_frame_median, 0)} → ${formatNumber(frame.end_frame_median, 0)}</strong></div>
      <div class="kv"><span>contact</span><strong>${escapeHtml(operator.entry_contact_mode)} → ${escapeHtml(operator.exit_contact_mode)}</strong></div>
      <div class="kv"><span>certified V2 source boundary</span><strong>${audit.certified_source_boundary_verified ? "yes" : "no"}</strong></div>
    </div>
    <h3>Artifact evidence</h3>
    <ul class="evidence-list">
      ${(audit.semantic_labels ?? []).map((item) => `<li>${escapeHtml(item)}</li>`).join("")}
      ${(audit.gripper_semantics ?? []).map((item) => `<li>gripper: ${escapeHtml(item)}</li>`).join("")}
    </ul>
    <h3>Evidence limitations</h3>
    <ul class="evidence-list">${(audit.evidence_limitations ?? []).map((item) => `<li>${escapeHtml(item)}</li>`).join("") || "<li>기록된 추가 제한 없음</li>"}</ul>`;
  $("#operator-dialog").showModal();
}

function renderEvidenceView() {
  const baseline = app.snapshot.baseline_validation;
  $("#baseline-classification").textContent = baseline.classification;
  $("#override-list").innerHTML = app.snapshot.physical_setup_overrides.map((override) => `
    <div class="override-item">
      <strong>${escapeHtml(override.override_id)}</strong>
      <p>${escapeHtml(override.task)} artifact의 <code>${escapeHtml(override.artifact_value)}</code>를 planner에서 <code>${escapeHtml(override.planner_value)}</code>로 해석. authority=${escapeHtml(override.authority)}, source mutation=${override.mutates_source_artifact}</p>
    </div>`).join("");

  const controlledPlan = baseline.controlled_search.plans[0];
  const fullPlan = baseline.full_catalog_search.plans[0];
  const summaries = [
    ["controlled path", controlledPlan.operators.join(" → ")],
    ["controlled cost", `${controlledPlan.total_cost} (base 4 + policy switches 0.5)`],
    ["full-catalog best", fullPlan.operators.join(" → ")],
    ["T5 alternative", baseline.T5_alternative.join(" → ")],
    ["search scale", `${baseline.full_catalog_search.diagnostics.expanded_states} expanded / ${baseline.full_catalog_search.diagnostics.generated_states} generated`],
    ["physical validation", String(baseline.physical_validation_performed)],
  ];
  $("#baseline-summary").innerHTML = summaries.map(([key, value]) => `
    <div class="baseline-item"><strong>${escapeHtml(key)}</strong><p>${escapeHtml(value)}</p></div>`).join("");

  const provenance = app.snapshot.source_of_truth.source_sha256;
  $("#provenance-list").innerHTML = Object.entries(provenance).map(([path, hash]) => `
    <div class="provenance-item"><code>${escapeHtml(path)}</code><code>sha256 ${escapeHtml(hash)}</code></div>`).join("");
}

init();
