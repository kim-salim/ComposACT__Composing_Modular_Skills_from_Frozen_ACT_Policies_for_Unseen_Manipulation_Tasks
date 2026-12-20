const state = {
  csrf: null,
  status: null,
  specs: [],
  busy: false,
  optionsInitialized: false,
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
  window.setTimeout(() => { node.className = ""; }, 3200);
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
  if (!response.ok) throw new Error(value.error ?? ("HTTP " + response.status));
  return value;
}

function setPill(node, label, kind) {
  node.textContent = label;
  node.className = "pill " + kind;
}

function selectedPreviewSpec() {
  const policyId = $("#policy-select").value;
  return state.specs.find((item) => item.policy_id === policyId) ?? null;
}

function populatePolicies() {
  if (state.optionsInitialized || !state.specs.length) return;
  const select = $("#policy-select");
  for (const spec of state.specs) {
    const option = document.createElement("option");
    option.value = spec.policy_id;
    option.textContent = spec.policy_id + " · " + spec.duration_s.toFixed(1) + " s";
    select.append(option);
  }
  const current = state.status?.whole_policy?.policy?.policy_id;
  select.value = current || (
    state.specs.some((item) => item.policy_id === "T2")
      ? "T2"
      : state.specs[0].policy_id
  );
  state.optionsInitialized = true;
}

function renderPolicy() {
  const spec = selectedPreviewSpec();
  const current = state.status?.whole_policy;
  const node = $("#policy-result");
  if (!spec) {
    node.className = "result-box empty";
    node.textContent = "실행 가능한 W 정책 정보가 없습니다.";
    return;
  }
  const currentPolicyId = current?.policy?.policy_id ?? null;
  const runMatches = currentPolicyId === spec.policy_id;
  let runLine = '<div class="plan-id">아직 생성된 W run 없음</div>';
  if (current?.run_id && runMatches) {
    runLine = '<div class="plan-id">current run · ' + escapeHtml(current.run_id) + "</div>";
  } else if (current?.run_id) {
    runLine = '<div class="blockers">현재 생성된 run은 ' + escapeHtml(currentPolicyId)
      + "입니다. " + escapeHtml(spec.policy_id)
      + "를 실행하려면 ‘새 W 시행 생성’을 누르세요.</div>";
  }
  const operatorItems = spec.full_operator_ids
    .map((item) => "<li>" + escapeHtml(item) + "</li>")
    .join("");
  const nominalDuration = Number(spec.nominal_duration_s ?? spec.duration_s);
  const durationExtension = Number(spec.duration_extension_s ?? 0);
  const executionWindowSteps = Number(
    spec.execution_window_steps ?? spec.full_horizon_steps,
  );
  node.className = "result-box " + (runMatches ? "ready" : "warn");
  node.innerHTML = runLine
    + "<strong>" + escapeHtml(spec.policy_id) + " · frozen whole-task ACT</strong>"
    + "<p>" + escapeHtml(spec.task_description) + "</p>"
    + "<ol>" + operatorItems + "</ol>"
    + "<p>원본 학습 horizon: " + Number(spec.full_horizon_steps)
    + " steps / " + nominalDuration.toFixed(1) + " s</p>"
    + "<p>실증 추론 실행창: " + executionWindowSteps
    + " steps / " + Number(spec.duration_s).toFixed(1) + " s"
    + (durationExtension > 0
      ? " (안정 종료 후처리용 +" + durationExtension.toFixed(1) + " s)"
      : "")
    + "</p>"
    + "<p>초기 배치: " + escapeHtml(spec.initial_setup) + "</p>"
    + '<div class="contract-row"><span>semantic cutting OFF</span>'
    + "<span>Bridge OFF</span><span>handoff OFF</span><span>crossfade OFF</span></div>"
    + '<div class="checkpoint-line">' + escapeHtml(spec.checkpoint) + "</div>";
  const row = $("#check-two-block-row");
  const checkbox = $("#check-two-block");
  row.hidden = !spec.requires_two_blue_blocks;
  checkbox.disabled = !spec.requires_two_blue_blocks;
  if (!spec.requires_two_blue_blocks) checkbox.checked = false;
  $("#record-path").textContent = current?.run_dir
    ? "run: " + current.run_dir + "\nrosbag: " + current.rosbag_path
      + "\nrecord: " + current.record_path
    : "새 시행을 선택하면 저장 경로가 표시됩니다.";
}

function renderStatus() {
  const status = state.status;
  if (!status) return;
  const whole = status.whole_policy;
  setPill(
    $("#backend-status"),
    "백엔드 · " + state.specs.length + " W policies",
    "safe",
  );
  setPill(
    $("#motion-status"),
    whole.motion_enabled ? "실기 gate 활성" : "실기 비활성",
    whole.motion_enabled ? "warn" : "danger",
  );
  const preflightFresh = (
    whole.state === "PREFLIGHT_PASSED"
    && whole.preflight_age_s !== null
    && whole.preflight_age_s <= whole.preflight_valid_s
  );
  const displayedState = whole.state === "PREFLIGHT_PASSED" && !preflightFresh
    ? "PREFLIGHT_STALE"
    : whole.state;
  const kind = ["POLICY_SELECTED", "PREPARED", "PREFLIGHT_PASSED", "COMPLETED"].includes(displayedState)
    ? "safe"
    : ["FAILED", "EMERGENCY_STOPPED"].includes(displayedState)
      ? "danger"
      : displayedState === "PREFLIGHT_STALE" ? "warn" : "neutral";
  setPill($("#whole-status"), displayedState, kind);
  $("#runtime-detail").textContent = displayedState === "PREFLIGHT_STALE"
    ? "preflight 유효시간이 만료되었습니다. Live OFF preflight를 다시 실행하세요."
    : whole.detail || "—";

  const desiredPolicy = selectedPreviewSpec()?.policy_id ?? null;
  const runMatches = Boolean(
    whole.run_id && whole.policy?.policy_id === desiredPolicy
  );
  const runtimeActive = Boolean(whole.runtime_pid);
  const gateActive = Boolean(whole.gate_pid);
  const bagActive = Boolean(whole.rosbag_pid);
  const anyActive = runtimeActive || gateActive || bagActive;
  const prepared = (
    whole.prepared_age_s !== null
    && whole.prepared_run_id === whole.run_id
    && whole.prepared_age_s <= whole.prep_valid_s
  );
  const motion = whole.motion_enabled;

  $("#policy-select").disabled = state.busy || anyActive;
  $("#select-policy").disabled = state.busy || anyActive;
  $("#prepare-robot").disabled = state.busy || !motion || !runMatches || anyActive;
  $("#start-runtime").disabled = (
    state.busy || !motion || !runMatches || !prepared || anyActive
    || whole.state !== "PREPARED"
  );
  $("#run-preflight").disabled = (
    state.busy || !motion || !runMatches || !prepared
    || !runtimeActive || !bagActive || gateActive
  );
  $("#execute-policy").disabled = (
    state.busy || !motion || !runMatches || !preflightFresh
    || !runtimeActive || !bagActive || gateActive
  );
  $("#safe-stop").disabled = state.busy || !motion || !anyActive;
  $("#emergency-stop").disabled = state.busy || !motion || !anyActive;
  renderPolicy();
}

async function refreshStatus() {
  try {
    const value = await api("/api/status");
    state.status = value;
    state.csrf = value.csrf_token;
    state.specs = value.whole_policy_specs ?? [];
    populatePolicies();
    if (!$("#authorization").placeholder) {
      $("#authorization").placeholder = value.motion_authorization_phrase;
      $("#authorization").title = "준비: " + value.prep_authorization_phrase
        + "\n실기: " + value.motion_authorization_phrase;
    }
    renderStatus();
  } catch (error) {
    setPill($("#backend-status"), "백엔드 연결 없음", "danger");
    $("#runtime-detail").textContent = "v29 launcher로 GUI 서버를 실행해야 합니다.";
  }
}

async function refreshLogs() {
  try {
    const logs = await api("/api/whole-policy/logs");
    const sections = [];
    for (const key of ["runtime", "prepare", "gate", "rosbag", "safe"]) {
      if (logs[key]?.length) {
        sections.push(
          "===== " + key.toUpperCase() + " =====\n" + logs[key].join("\n")
        );
      }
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

function assertions() {
  return {
    plan_reviewed: $("#check-policy").checked,
    initial_state_matches_workcell: $("#check-state").checked,
    two_blue_blocks_in_required_configuration: $("#check-two-block").checked,
    workspace_clear: $("#check-clear").checked,
    emergency_stop_ready: $("#check-estop").checked,
  };
}

function runtimePayload(extra = {}) {
  const runId = state.status?.whole_policy?.run_id;
  if (!runId) throw new Error("먼저 새 W 시행을 생성하세요.");
  return { run_id: runId, ...assertions(), ...extra };
}

function resetOperatorInputs() {
  for (const selector of [
    "#check-policy",
    "#check-state",
    "#check-two-block",
    "#check-clear",
    "#check-estop",
  ]) {
    $(selector).checked = false;
  }
  $("#authorization").value = "";
}

function bindControls() {
  $("#policy-select").addEventListener("change", renderStatus);
  $("#select-policy").addEventListener("click", () => withBusy(async () => {
    const policyId = $("#policy-select").value;
    const result = await api("/api/whole-policy/select", {
      method: "POST",
      body: { policy_id: policyId },
    });
    state.status.whole_policy = result;
    resetOperatorInputs();
    toast(policyId + " 새 W 시행과 저장 폴더를 생성했습니다.");
  }));
  $("#prepare-robot").addEventListener("click", () => withBusy(async () => {
    state.status.whole_policy = await api("/api/whole-policy/prepare", {
      method: "POST",
      body: runtimePayload({
        authorization: state.status.prep_authorization_phrase,
      }),
    });
    toast("준비자세와 gripper open이 완료되었습니다.");
  }));
  $("#start-runtime").addEventListener("click", () => withBusy(async () => {
    state.status.whole_policy = await api("/api/whole-policy/runtime/start", {
      method: "POST",
      body: runtimePayload(),
    });
    toast("정책 runtime과 자동 rosbag 기록을 시작했습니다. Live는 OFF입니다.");
  }));
  $("#run-preflight").addEventListener("click", () => withBusy(async () => {
    state.status.whole_policy = await api("/api/whole-policy/preflight", {
      method: "POST",
      body: runtimePayload(),
    });
    toast("Standalone Live-OFF preflight 통과. Live는 아직 OFF입니다.");
  }));
  $("#execute-policy").addEventListener("click", () => withBusy(async () => {
    state.status.whole_policy = await api("/api/whole-policy/execute", {
      method: "POST",
      body: runtimePayload({
        authorization: $("#authorization").value.trim(),
      }),
    });
    toast("원본 whole policy 전체 horizon 실행을 시작했습니다.");
  }));
  $("#safe-stop").addEventListener("click", () => withBusy(async () => {
    state.status.whole_policy = await api("/api/whole-policy/stop", {
      method: "POST",
      body: {},
    });
    toast("W 실행 중단, Live OFF/MUX DISABLED, rosbag 종료를 요청했습니다.");
  }));
  $("#emergency-stop").addEventListener("click", () => {
    if (!window.confirm("비상 정지를 요청합니다. 계속할까요?")) return;
    withBusy(async () => {
      state.status.whole_policy = await api(
        "/api/whole-policy/emergency-stop",
        { method: "POST", body: {} },
      );
      toast("비상 정지 요청을 전송했습니다.", true);
    });
  });
  $("#refresh-logs").addEventListener("click", refreshLogs);
}

async function init() {
  bindControls();
  await refreshStatus();
  renderPolicy();
  window.setInterval(refreshStatus, 1000);
  window.setInterval(refreshLogs, 2500);
}

init();
