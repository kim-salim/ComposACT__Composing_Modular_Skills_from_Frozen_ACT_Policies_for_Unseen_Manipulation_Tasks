const POLICY_IDS = ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10", "T11"];

export function normalizeState(input = {}) {
  const state = {
    drawer: "unknown",
    white_container: "unknown",
    blue_block_location: "unknown",
    holding: "unknown",
    gripper: "unknown",
    contact_mode: "unknown",
    support_blue_block_location: "unknown",
    stack: "unknown",
    ...input,
  };
  if (state.blue_block_location === "moving_source") {
    state.blue_block_location = "black_table";
  }
  for (const policy of POLICY_IDS) {
    const key = cursorKey(policy);
    state[key] = Number.isFinite(Number(state[key])) ? Number(state[key]) : 0;
  }
  state.last_policy = state.last_policy ?? null;
  return state;
}

export function cursorKey(policyId) {
  return `cursor_${String(policyId).toLowerCase()}`;
}

export function stateKey(input) {
  const state = normalizeState(input);
  const keys = Object.keys(state).sort();
  return keys.map((key) => `${key}=${JSON.stringify(state[key])}`).join("|");
}

export function goalSatisfied(state, goal) {
  return Object.entries(goal).every(([key, rawExpected]) => {
    const expected = key === "blue_block_location" && rawExpected === "moving_source"
      ? "black_table"
      : rawExpected;
    return state[key] === expected;
  });
}

export function checkApplicability(stateInput, operator, { forwardOnly = true } = {}) {
  const state = normalizeState(stateInput);
  const reasons = [];
  for (const [field, expected] of Object.entries(operator.preconditions ?? {})) {
    const actual = state[field];
    if (actual !== expected) {
      reasons.push({
        code: "precondition",
        field,
        expected,
        actual,
        text: `${field}: ${expected} 필요, 현재 ${actual}`,
      });
    }
  }
  if (forwardOnly) {
    const key = cursorKey(operator.policy_id);
    const cursor = Number(state[key] ?? 0);
    if (Number(operator.entry_order) < cursor) {
      reasons.push({
        code: "forward_only",
        field: key,
        expected: `entry_order >= ${cursor}`,
        actual: Number(operator.entry_order),
        text: `${operator.policy_id} 역방향 재진입 금지: entry ${operator.entry_order} < cursor ${cursor}`,
      });
    }
  }
  return { applicable: reasons.length === 0, reasons };
}

export function applyOperator(stateInput, operator, options = {}) {
  const state = normalizeState(stateInput);
  const check = checkApplicability(state, operator, options);
  if (!check.applicable) {
    const error = new Error(`Operator ${operator.id} is not applicable`);
    error.reasons = check.reasons;
    throw error;
  }
  const next = { ...state, ...(operator.effects ?? {}) };
  const key = cursorKey(operator.policy_id);
  next[key] = Math.max(Number(state[key] ?? 0), Number(operator.exit_order));
  next.last_policy = operator.policy_id;
  return next;
}

export function stepCost(stateInput, operator, config = {}) {
  const state = normalizeState(stateInput);
  const baseOverrides = config.operatorCosts ?? {};
  const base = Number(baseOverrides[operator.id] ?? operator.base_cost ?? 1);
  const switching = state.last_policy !== null && state.last_policy !== operator.policy_id;
  const continuing = state.last_policy !== null && state.last_policy === operator.policy_id;
  const switchPenalty = switching ? Number(config.policySwitchPenalty ?? 0) : 0;
  const continuationPenalty = continuing
    ? Number(config.samePolicyContinuationPenalty ?? 0)
    : 0;
  const transitionHook = typeof config.transitionCost === "function"
    ? Number(config.transitionCost(state, operator) ?? 0)
    : 0;
  const total = base + switchPenalty + continuationPenalty + transitionHook;
  if (![base, switchPenalty, continuationPenalty, transitionHook, total].every(Number.isFinite)) {
    throw new Error(`Non-finite cost for ${operator.id}`);
  }
  if (total < 0) {
    throw new Error(`Dijkstra requires non-negative cost: ${operator.id}=${total}`);
  }
  return {
    base_cost: base,
    policy_switch_penalty: switchPenalty,
    same_policy_continuation_penalty: continuationPenalty,
    transition_cost: transitionHook,
    total,
  };
}

class MinHeap {
  constructor(compare) {
    this.items = [];
    this.compare = compare;
  }

  get size() {
    return this.items.length;
  }

  push(value) {
    this.items.push(value);
    let index = this.items.length - 1;
    while (index > 0) {
      const parent = Math.floor((index - 1) / 2);
      if (this.compare(this.items[parent], this.items[index]) <= 0) break;
      [this.items[parent], this.items[index]] = [this.items[index], this.items[parent]];
      index = parent;
    }
  }

  pop() {
    if (this.items.length === 0) return null;
    const result = this.items[0];
    const tail = this.items.pop();
    if (this.items.length && tail) {
      this.items[0] = tail;
      let index = 0;
      while (true) {
        const left = index * 2 + 1;
        const right = left + 1;
        let smallest = index;
        if (left < this.items.length && this.compare(this.items[left], this.items[smallest]) < 0) {
          smallest = left;
        }
        if (right < this.items.length && this.compare(this.items[right], this.items[smallest]) < 0) {
          smallest = right;
        }
        if (smallest === index) break;
        [this.items[index], this.items[smallest]] = [this.items[smallest], this.items[index]];
        index = smallest;
      }
    }
    return result;
  }
}

function compareEntries(a, b) {
  if (a.cost !== b.cost) return a.cost - b.cost;
  if (a.path_key !== b.path_key) return a.path_key < b.path_key ? -1 : 1;
  if (a.state_key !== b.state_key) return a.state_key < b.state_key ? -1 : 1;
  return a.serial - b.serial;
}

function summarizeRejection(reasons) {
  return reasons.map((reason) => {
    if (reason.code === "forward_only") {
      return `forward_only:${reason.actual}<${String(reason.expected).replace("entry_order >= ", "")}`;
    }
    if (reason.code === "level2_edge_unavailable") {
      return `level2_edge_unavailable:${reason.source}->${reason.successor}`;
    }
    return `precondition:${reason.field}:expected=${reason.expected}:actual=${reason.actual}`;
  });
}

export function uniformCostSearch({
  initialState,
  goal,
  operators,
  policySwitchPenalty = 0.25,
  samePolicyContinuationPenalty = 0,
  operatorCosts = {},
  forwardOnly = true,
  transitionAdmission = null,
  maxExpansions = 10000,
  maxPlans = 1,
} = {}) {
  const initial = normalizeState(initialState);
  const orderedOperators = [...operators].sort((a, b) => a.id.localeCompare(b.id));
  const operatorById = new Map(orderedOperators.map((operator) => [operator.id, operator]));
  const heap = new MinHeap(compareEntries);
  const bestCost = new Map();
  const nodeIds = new Map();
  const nodes = [];
  const edges = [];
  const events = [];
  const rejectionCounts = {};
  const plans = [];
  let serial = 0;
  let expanded = 0;
  let generated = 1;

  const ensureNode = (state, meta = {}) => {
    const key = stateKey(state);
    if (!nodeIds.has(key)) {
      const id = `N${nodes.length}`;
      nodeIds.set(key, id);
      nodes.push({ id, key, state: normalizeState(state), ...meta });
    }
    return nodeIds.get(key);
  };

  const initialKey = stateKey(initial);
  const initialSearchKey = `${initialKey}|previous_operator=null`;
  const initialId = ensureNode(initial, { depth: 0, best_cost: 0, created_event: 0 });
  bestCost.set(initialSearchKey, 0);
  heap.push({
    state: initial,
    state_key: initialKey,
    search_key: initialSearchKey,
    node_id: initialId,
    cost: 0,
    path_key: "",
    steps: [],
    serial: serial++,
  });
  events.push({ type: "start", node_id: initialId, cost: 0, frontier_size: 1 });

  while (heap.size > 0 && expanded < maxExpansions && plans.length < maxPlans) {
    const entry = heap.pop();
    if (!entry) break;
    const recorded = bestCost.get(entry.search_key);
    if (recorded === undefined || entry.cost > recorded + 1e-9) {
      events.push({
        type: "stale",
        node_id: entry.node_id,
        cost: entry.cost,
        best_cost: recorded,
        frontier_size: heap.size,
      });
      continue;
    }

    expanded += 1;
    events.push({
      type: "expand",
      node_id: entry.node_id,
      cost: entry.cost,
      depth: entry.steps.length,
      frontier_size: heap.size,
      expanded_count: expanded,
      path_operator_ids: entry.steps.map((step) => step.operator),
    });

    if (goalSatisfied(entry.state, goal)) {
      const plan = {
        total_cost: entry.cost,
        operators: entry.steps.map((step) => step.operator),
        policy_sequence: collapsePolicySequence(entry.steps.map((step) => step.policy_id)),
        steps: entry.steps,
        final_state: entry.state,
        goal_satisfied: true,
        goal_node_id: entry.node_id,
      };
      plans.push(plan);
      events.push({
        type: "goal",
        node_id: entry.node_id,
        cost: entry.cost,
        plan_index: plans.length - 1,
        operators: plan.operators,
      });
      continue;
    }

    for (const operator of orderedOperators) {
      const check = checkApplicability(entry.state, operator, { forwardOnly });
      if (!check.applicable) {
        const codes = summarizeRejection(check.reasons);
        rejectionCounts[operator.id] ??= {};
        for (const code of codes) {
          rejectionCounts[operator.id][code] = (rejectionCounts[operator.id][code] ?? 0) + 1;
        }
        events.push({
          type: "reject",
          node_id: entry.node_id,
          operator_id: operator.id,
          reasons: check.reasons,
        });
        continue;
      }

      const previousStep = entry.steps.at(-1);
      const previousOperator = previousStep
        ? operatorById.get(previousStep.operator) ?? null
        : null;
      const admission = typeof transitionAdmission === "function"
        ? transitionAdmission(previousOperator, operator, entry.state)
        : { admitted: true, reasons: [] };
      if (!admission?.admitted) {
        const reasons = admission?.reasons?.length
          ? admission.reasons
          : [{ code: "transition_rejected", text: "transition admission rejected" }];
        const codes = summarizeRejection(reasons);
        rejectionCounts[operator.id] ??= {};
        for (const code of codes) {
          rejectionCounts[operator.id][code] = (rejectionCounts[operator.id][code] ?? 0) + 1;
        }
        events.push({
          type: "reject",
          node_id: entry.node_id,
          operator_id: operator.id,
          reasons,
        });
        continue;
      }

      const next = applyOperator(entry.state, operator, { forwardOnly });
      const nextKey = stateKey(next);
      const nextSearchKey = `${nextKey}|previous_operator=${operator.id}`;
      const costDetail = stepCost(entry.state, operator, {
        policySwitchPenalty,
        samePolicyContinuationPenalty,
        operatorCosts,
      });
      const nextCost = entry.cost + costDetail.total;
      const previousBest = bestCost.get(nextSearchKey);
      const nextId = ensureNode(next, {
        depth: entry.steps.length + 1,
        best_cost: nextCost,
        created_event: events.length,
      });

      if (previousBest !== undefined && nextCost >= previousBest - 1e-9) {
        events.push({
          type: "dominated",
          from_node_id: entry.node_id,
          to_node_id: nextId,
          operator_id: operator.id,
          candidate_cost: nextCost,
          best_cost: previousBest,
        });
        continue;
      }

      bestCost.set(nextSearchKey, nextCost);
      generated += 1;
      const step = {
        operator: operator.id,
        policy_id: operator.policy_id,
        state_before: entry.state,
        state_after: next,
        cost: costDetail,
      };
      const steps = [...entry.steps, step];
      const pathKey = steps.map((item) => item.operator).join("\u0001");
      heap.push({
        state: next,
        state_key: nextKey,
        search_key: nextSearchKey,
        node_id: nextId,
        cost: nextCost,
        path_key: pathKey,
        steps,
        serial: serial++,
      });
      const edge = {
        id: `E${edges.length}`,
        from: entry.node_id,
        to: nextId,
        operator_id: operator.id,
        step_cost: costDetail.total,
        total_cost: nextCost,
        created_event: events.length,
      };
      edges.push(edge);
      events.push({
        type: "discover",
        from_node_id: entry.node_id,
        to_node_id: nextId,
        edge_id: edge.id,
        operator_id: operator.id,
        step_cost: costDetail,
        total_cost: nextCost,
        frontier_size: heap.size,
      });
    }
  }

  const exhausted = heap.size === 0;
  const limitReached = expanded >= maxExpansions && !plans.length;
  const status = plans.length ? "PLAN_FOUND" : limitReached ? "SEARCH_LIMIT" : "NO_PLAN";
  events.push({
    type: "finish",
    status,
    expanded_states: expanded,
    generated_states: generated,
    frontier_size: heap.size,
    exhausted,
  });

  const pathEdgeIds = new Set();
  const pathNodeIds = new Set();
  if (plans[0]) {
    pathNodeIds.add(initialId);
    let cursor = initialId;
    for (const operatorId of plans[0].operators) {
      const edge = edges.find((candidate) => candidate.from === cursor && candidate.operator_id === operatorId);
      if (!edge) break;
      pathEdgeIds.add(edge.id);
      pathNodeIds.add(edge.to);
      cursor = edge.to;
    }
  }

  return {
    status,
    plans,
    graph: {
      nodes,
      edges,
      initial_node_id: initialId,
      path_node_ids: [...pathNodeIds],
      path_edge_ids: [...pathEdgeIds],
    },
    events,
    diagnostics: {
      expanded_states: expanded,
      generated_states: generated,
      rejection_counts: rejectionCounts,
      event_count: events.length,
      max_expansions: maxExpansions,
    },
  };
}

export function collapsePolicySequence(policyIds) {
  const result = [];
  for (const policy of policyIds) {
    if (result[result.length - 1] !== policy) result.push(policy);
  }
  return result;
}

export function replayPlan(initialState, plan, operatorLookup, options = {}) {
  const states = [normalizeState(initialState)];
  let current = states[0];
  for (const operatorId of plan.operators) {
    const operator = operatorLookup instanceof Map
      ? operatorLookup.get(operatorId)
      : operatorLookup[operatorId];
    if (!operator) throw new Error(`Missing operator: ${operatorId}`);
    current = applyOperator(current, operator, options);
    states.push(current);
  }
  return states;
}

export function stateDiff(before, after) {
  const keys = [...new Set([...Object.keys(before), ...Object.keys(after)])].sort();
  return keys
    .filter((key) => before[key] !== after[key])
    .map((key) => ({ field: key, before: before[key], after: after[key] }));
}

export function eventLabel(event) {
  const labels = {
    start: "초기 상태 등록",
    expand: "최저비용 상태 확장",
    reject: "operator 적용 불가",
    dominated: "더 비싼 경로 폐기",
    discover: "새 상태 frontier 등록",
    stale: "stale frontier 폐기",
    goal: "목표 상태 발견",
    finish: "탐색 종료",
  };
  return labels[event.type] ?? event.type;
}
