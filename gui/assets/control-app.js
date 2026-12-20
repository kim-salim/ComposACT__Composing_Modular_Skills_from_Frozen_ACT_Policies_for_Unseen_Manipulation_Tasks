const BASE_FIELDS = [
  "drawer",
  "white_container",
  "blue_block_location",
  "holding",
  "gripper",
  "contact_mode",
  "support_blue_block_location",
  "stack",
];

const state = {
  csrf: null,
  status: null,
  plan: null,
  busy: false,
};

const $ = (selector) => document.querySelector(selector);

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function toast(message, danger = false) {
  const node = $("#toast");
  node.textContent = message;
  node.className = danger ? "show danger" : "show";
  window.setTimeout(() => { node.className = ""; }, 2800);
}

async function api(path, { method = "GET", body = null } = {}) {
  const options = { method, headers: {} };
  if (method !== "GET") {
    options.headers["Content-Type"] = "application/json";
    options.headers["X-A0509-Control-Token"] = state.csrf;
    options.body = JSON.stringify(body ?? {});
  }
  const response = await fetch(path, options);
  const value = await response.json();
  if (!response.ok) throw new Error(value.error ?? `HTTP ${response.status}`);
  return value;
}

function plannerDocument() {
  const frame = $("#planner-frame");
  const doc = frame.contentDocument;
  if (!doc || !doc.querySelector("[data-initial-field]")) {
    throw new Error("기존 Dijkstra Lab이 아직 로드되지 않았습니다.");
  }
  return doc;
}
function lockPlannerExecutionContract() {
  try {
    const doc = plannerDocument();
    for (const selector of ["#forward-only", "#level2-only"]) {
      const node = doc.querySelector(selector);
      node.checked = true;
      node.disabled = true;
      node.dispatchEvent(new doc.defaultView.Event("change", { bubbles: true }));
    }
  } catch (error) {
    // The iframe load event retries after its dynamic editors are ready.
  }
}


function collectPlannerRequest() {
  const doc = plannerDocument();
  const initialState = {};
  for (const field of BASE_FIELDS) {
    initialState[field] = doc.querySelector(`[data-initial-field="${field}"]`).value;
  }
  // The embedded planner applies its scenario asynchronously and resets this
  // visualization toggle to OFF. The physical-control backend always runs
  // authoritative Level-2-only search, so re-assert the contract on submit.
  const level2Only = doc.querySelector("#level2-only");
  level2Only.checked = true;
  level2Only.disabled = true;
  level2Only.dispatchEvent(new doc.defaultView.Event("change", { bubbles: true }));
  const goal = {};
  for (const field of BASE_FIELDS) {
    if (doc.querySelector(`[data-goal-enabled="${field}"]`).checked) {
      goal[field] = doc.querySelector(`[data-goal-field="${field}"]`).value;
    }
  }
  const enabledOperatorIds = [...doc.querySelectorAll("[data-operator-enabled]:checked")]
    .map((node) => node.dataset.operatorEnabled);
  if (!doc.querySelector("#forward-only").checked) {
    throw new Error("실기 계획은 Forward-only ACT cursor를 해제할 수 없습니다.");
  }
  return {
    initial_state: initialState,
    goal,
    enabled_operator_ids: enabledOperatorIds,
    policy_switch_penalty: Number(doc.querySelector("#switch-penalty").value),
    same_policy_continuation_penalty: Number(doc.querySelector("#continuation-penalty").value),
    final_inference_steps: 1800,
    max_plans: 3,
  };
}

function assertions() {
  return {
    plan_reviewed: $("#check-plan").checked,
    initial_state_matches_workcell: $("#check-state").checked,
    two_blue_blocks_in_required_configuration: $("#check-two-block").checked,
    workspace_clear: $("#check-clear").checked,
    emergency_stop_ready: $("#check-estop").checked,
  };
}

function planRequiresTwoBlueBlocks(plan) {
  const operators = plan?.selected_plan?.operators ?? [];
  return operators.some((operator) => (
    operator === "T6.stack_on_support_block"
    || operator === "T8.acquire_top_block_from_stack"
  ));
}

function renderPhysicalSceneRequirements() {
  const required = planRequiresTwoBlueBlocks(state.plan);
  const row = $("#check-two-block-row");
  const checkbox = $("#check-two-block");
  row.hidden = !required;
  checkbox.disabled = !required;
  if (!required) checkbox.checked = false;
  return required;
}

function renderPlan() {
  const node = $("#plan-result");
  const plan = state.plan;
  const twoBlocksRequired = renderPhysicalSceneRequirements();
  if (!plan) {
    node.className = "result-box empty";
    node.textContent = "아직 서버 검증 계획이 없습니다.";
    return;
  }
  const selected = plan.selected_plan;
  const execution = plan.execution;
  if (!selected) {
    node.className = "result-box fail";
    node.innerHTML = `<strong>LEVEL‑2 NO_PLAN</strong><p>현재 초기/목표와 등록 edge로 실행 가능한 경로가 없습니다.</p>`;
    return;
  }
  const ready = execution.runtime_compilable;
  node.className = `result-box ${ready ? "ready" : "warn"}`;
  node.innerHTML = `
    <div class="plan-id">${escapeHtml(plan.plan_id)}</div>
    <strong>${ready ? "RUNTIME PLAN READY" : "SYMBOLIC PLAN ONLY"}</strong>
    <div class="policy-flow">${selected.policy_sequence.map((item) => `<span>${escapeHtml(item)}</span>`).join("→")}</div>
    <ol>${selected.operators.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ol>
    <p>cost ${Number(selected.total_cost).toFixed(3)} · server Level‑2 · forward-only</p>
    ${twoBlocksRequired ? '<div class="blockers">실물 조건: 파란 블록 2개로 support+상단 적층 장면을 구성하고 별도 확인해야 합니다.</div>' : ""}
    ${execution.blockers.length ? `<div class="blockers">${execution.blockers.map(escapeHtml).join("<br>")}</div>` : ""}`;
}

function setPill(node, text, kind) {
  node.textContent = text;
  node.className = `pill ${kind}`;
}

function renderStatus() {
  const status = state.status;
  if (!status) return;
  setPill($("#backend-status"), `백엔드 · ${status.level2_edge_count} edges`, "safe");
  const profile = status.runtime_command_profile;
  const bridgeProfile = status.runtime.bridge_transition_profile;
  if (profile) {
    const ramp = Number(profile.linear_ramp_mm_per_tick);
    const cartesianRamp = Number(profile.cartesian_ramp_mm_per_tick || 0);
    const span = Number(profile.acknowledged_command_span_steps);
    setPill(
      $("#profile-status"),
      cartesianRamp > 0
        ? `axis ${ramp.toFixed(1)} · |XYZ| ${cartesianRamp.toFixed(1)} · ${bridgeProfile?.preview_orientation_enabled ? "v19 preview" : "v18 fixed"}`
        : `ramp ${ramp.toFixed(1)} · ${bridgeProfile?.preview_orientation_enabled ? "v19 preview" : "v18 fixed"}`,
      ramp > 7.5 ? "warn" : "safe",
    );
    $("#profile-status").title = `${profile.profile_id} · ${bridgeProfile?.profile_id || "bridge profile unknown"} · ACK×${span} · axis ${profile.axis_velocity_limit_mm_s} mm/s · Cartesian ${profile.cartesian_velocity_limit_mm_s} mm/s`;
  }
  setPill(
    $("#motion-status"),
    status.runtime.motion_enabled ? "실기 gate 활성" : "실기 비활성",
    status.runtime.motion_enabled ? "warn" : "danger",
  );
  const runtimeState = status.runtime.state;
  const preflightFresh = (
    runtimeState === "PREFLIGHT_PASSED"
    && status.runtime.preflight_age_s !== null
    && status.runtime.preflight_age_s <= status.runtime.preflight_valid_s
  );
  const displayedRuntimeState = runtimeState === "PREFLIGHT_PASSED" && !preflightFresh
    ? "PREFLIGHT_STALE"
    : runtimeState;
  const kind = displayedRuntimeState === "PREFLIGHT_STALE"
    ? "warn"
    : ["COMPLETED", "PREFLIGHT_PASSED", "PREPARED", "PLAN_READY"].includes(displayedRuntimeState)
    ? "safe"
    : ["FAILED", "EMERGENCY_STOPPED"].includes(displayedRuntimeState) ? "danger" : "neutral";
  setPill($("#runtime-status"), displayedRuntimeState, kind);
  $("#runtime-detail").textContent = displayedRuntimeState === "PREFLIGHT_STALE"
    ? "preflight 유효시간이 만료되었습니다. Live OFF preflight를 다시 실행하세요."
    : status.runtime.detail || "—";
  const motion = status.runtime.motion_enabled;
  const ready = Boolean(state.plan?.execution?.runtime_compilable);
  const currentPlanId = state.plan?.plan_id ?? null;
  const runtimeActive = Boolean(status.runtime.runtime_pid);
  const gateActive = Boolean(status.runtime.gate_pid);
  const prepared = (
    status.runtime.prepared_age_s !== null
    && status.runtime.prepared_plan_id === currentPlanId
    && status.runtime.prepared_age_s <= status.runtime.prep_valid_s
  );
  $("#prepare-robot").disabled = state.busy || !motion || !ready || runtimeActive || gateActive;
  $("#start-runtime").disabled = state.busy || !motion || !ready || !prepared || runtimeActive;
  $("#run-preflight").disabled = state.busy || !motion || !ready || !prepared || !runtimeActive;
  $("#execute-plan").disabled = state.busy || !motion || !preflightFresh;
}

async function refreshStatus() {
  try {
    const value = await api("/api/status");
    state.status = value;
    state.csrf = value.csrf_token;
    if (!$("#authorization").placeholder) {
      $("#authorization").placeholder = value.motion_authorization_phrase;
      $("#authorization").title = `준비: ${value.prep_authorization_phrase}\n실기: ${value.motion_authorization_phrase}`;
    }
    renderStatus();
  } catch (error) {
    setPill($("#backend-status"), "백엔드 연결 없음", "danger");
    $("#runtime-detail").textContent = "start_control_gui.sh로 실행해야 합니다.";
  }
}

async function refreshLogs() {
  try {
    const logs = await api("/api/logs");
    const sections = [];
    for (const key of ["runtime", "prepare", "gate", "safe"]) {
      if (logs[key]?.length) sections.push(`===== ${key.toUpperCase()} =====\n${logs[key].join("\n")}`);
    }
    $("#runtime-logs").textContent = sections.join("\n\n") || "로그 없음";
  } catch (error) {
    $("#runtime-logs").textContent = error.message;
  }
}

async function withBusy(action) {
  if (state.busy) return;
  state.busy = true;
  renderStatus();
  try {
    await action();
  } catch (error) {
    toast(error.message, true);
  } finally {
    state.busy = false;
    await refreshStatus();
    await refreshLogs();
  }
}

async function validatePlan() {
  await withBusy(async () => {
    const request = collectPlannerRequest();
    const plan = await api("/api/plan", { method: "POST", body: request });
    state.plan = plan;
    $("#check-plan").checked = false;
    $("#check-state").checked = false;
    $("#check-two-block").checked = false;
    $("#check-clear").checked = false;
    $("#check-estop").checked = false;
    $("#authorization").value = "";
    renderPlan();
    toast(plan.execution.runtime_compilable ? "실행계획 컴파일 완료" : "계획은 찾았지만 실기 blocker가 있습니다.", !plan.execution.runtime_compilable);
  });
}

function runtimePayload(extra = {}) {
  if (!state.plan) throw new Error("먼저 서버 계획을 생성하세요.");
  return { plan_id: state.plan.plan_id, ...assertions(), ...extra };
}

function bindControls() {
  $("#validate-plan").addEventListener("click", validatePlan);
  $("#start-runtime").addEventListener("click", () => withBusy(async () => {
    state.status.runtime = await api("/api/runtime/start", {
      method: "POST",
      body: runtimePayload({ duration_s: 1200 }),
    });
    toast("정책 runtime을 로드합니다. Live는 OFF입니다.");
  }));
  $("#prepare-robot").addEventListener("click", () => withBusy(async () => {
    const prep = state.status.prep_authorization_phrase;
    state.status.runtime = await api("/api/runtime/prepare", {
      method: "POST",
      body: runtimePayload({ authorization: prep }),
    });
    toast("준비자세와 gripper open이 완료되었습니다.");
  }));
  $("#run-preflight").addEventListener("click", () => withBusy(async () => {
    state.status.runtime = await api("/api/runtime/preflight", {
      method: "POST",
      body: runtimePayload(),
    });
    toast("Preflight 통과. Live는 아직 OFF입니다.");
  }));
  $("#execute-plan").addEventListener("click", () => withBusy(async () => {
    state.status.runtime = await api("/api/runtime/execute", {
      method: "POST",
      body: runtimePayload({ authorization: $("#authorization").value.trim() }),
    });
    toast("외부 gate가 전체 Multi‑V2 실행을 시작했습니다.");
  }));
  $("#safe-stop").addEventListener("click", () => withBusy(async () => {
    state.status.runtime = await api("/api/runtime/stop", { method: "POST", body: {} });
    toast("안전 중단과 Live OFF/MUX DISABLED를 요청했습니다.");
  }));
  $("#emergency-stop").addEventListener("click", () => {
    if (!window.confirm("비상 정지를 요청합니다. 계속할까요?")) return;
    withBusy(async () => {
      state.status.runtime = await api("/api/runtime/emergency-stop", { method: "POST", body: {} });
      toast("비상 정지 요청을 전송했습니다.", true);
    });
  });
  $("#refresh-logs").addEventListener("click", refreshLogs);
}

  $("#planner-frame").addEventListener("load", lockPlannerExecutionContract);
  window.setTimeout(lockPlannerExecutionContract, 0);
async function init() {
  bindControls();
  await refreshStatus();
  renderPlan();
  window.setInterval(refreshStatus, 1000);
  window.setInterval(refreshLogs, 2500);
}

init();
