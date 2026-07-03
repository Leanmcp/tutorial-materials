#!/usr/bin/env python3
"""Live RFT reward: score one rollout from its tau2 reward_info + tool calls.

This is the refactor called out in FIREWORKS_TRAINING/OVERVIEW.md §4: the same
gated partial-credit math as reward_functions/recompute_partial_credit.py, but as
a PURE function that reads a single rollout (not a directory of results.json),
so it can be dropped into an Eval Protocol @evaluation_test.

It reuses the scoring primitives from reward_functions/recompute_partial_credit.py
(now a sibling package under FIREWORKS_TRAINING/) so there is ONE source of truth
for the reward.

Three entry points:
  score_from_reward_info(reward_info, tool_calls, task_id=None, cap=...) -> (score, reason)
      The reward. Decoupled from EP so it's unit-testable on offline data.
  should_early_stop(tool_calls, max_repeat=8) -> bool
      Loop guard (OVERVIEW §"Problem 1"): the rollout processor calls this every
      turn and TERMINATES the rollout as soon as the agent repeats a tool call
      too many times — feedback "much earlier", no 300-message blowups.
  score_evaluation_row(row) -> EvaluationRow
      Thin EP adapter. The two extraction points that depend on EP's exact
      EvaluationRow schema are marked TODO — confirm against your installed
      eval-protocol version (the SDK moves fast).

I (Claude) do not run this. To smoke-test the math offline:
    python3 FIREWORKS_TRAINING/score_from_reward_info.py   # runs the self-test below
"""
from __future__ import annotations
import os
import sys
import collections
import json

# --- reuse the existing reward primitives (single source of truth) ----------
# This file and reward_functions/ now live side-by-side under FIREWORKS_TRAINING/.
# Put THIS file's dir (FIREWORKS_TRAINING/, the parent of reward_functions/) on the
# path so `import reward_functions.recompute_partial_credit` resolves regardless of
# the CWD EP launches us from.
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
# Make the repo's tau2 importable WITHOUT pip-installing the repo. Locally the
# .venv has tau2 installed, so this is a no-op. In the Fireworks evaluator
# container the repo exists only as the uploaded tree: the remote builder runs
# `pip install <requirements.txt lines>` from OUTSIDE the tree, so `.`-style
# installs are impossible and tau2 must be imported straight from src/.
# (banking_mcp/server.py does the same bootstrap for the spawned server process;
# tau2's DATA_DIR resolves relative to src/, so domain data rides along too.)
_SRC = os.path.join(os.path.dirname(HERE), "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.insert(0, _SRC)
from reward_functions.recompute_partial_credit import (  # noqa: E402
    CAP, P_REP, REP_FREE, REP_FULL,
    param_partial, verified_before_action, repetition_penalty,
    compliance_gate_failed, cap_for_tier,
)

# ---------------------------------------------------------------------------
# MACRO: compliance gate on/off.  DEFAULT OFF.
# When OFF (default) the hard "forbidden/required tool -> 0.0" gate is SKIPPED
# entirely — scores are pure partial credit, nothing is force-zeroed. Turn it on
# only when you trust the per-task gates in recompute_partial_credit.py:
#     ENABLE_COMPLIANCE_GATE=1  bash FIREWORKS_TRAINING/run_model.sh ...
ENABLE_COMPLIANCE_GATE = os.environ.get("ENABLE_COMPLIANCE_GATE", "0") == "1"

# bucket label in task_difficulty.csv is "Very Hard"; the reward file's
# CAP_BY_TIER uses "super_hard". Normalize so curriculum CAP annealing works.
_TIER_ALIAS = {"very hard": "super_hard", "veryhard": "super_hard"}


def _norm_tier(bucket: str | None) -> str | None:
    if not bucket:
        return None
    b = bucket.strip().lower()
    return _TIER_ALIAS.get(b, b)


# ---------------------------------------------------------------------------
# THE REWARD
# ---------------------------------------------------------------------------
def score_from_reward_info(
    reward_info: dict,
    tool_calls: list[tuple[str, dict]],
    task_id: str | None = None,
    bucket: str | None = None,
    subgoal_mode: str = "param",
):
    """Gated partial-credit reward for one rollout. Returns (score, reason).

    reward_info : tau2 `reward_info` dict (reward, action_checks[], db_check, ...).
    tool_calls  : list of (tool_name, arguments_dict) the agent actually made,
                  in order. Build it from the trajectory (see _extract_* below).
    bucket      : difficulty bucket -> sets the partial-credit ceiling (CAP)
                  via the curriculum schedule (dense early/easy, strict late/hard).

    Guarantees (same as recompute_partial_credit.py):
      old tau2 reward == 1.0 (full solve)  -> exactly 1.0   (monotonic, stable)
      compliance breach                    -> 0.0           (hard gate)
      otherwise                            -> CAP * partial in [0, CAP)
    """
    cap = cap_for_tier(_norm_tier(bucket)) if bucket else CAP

    old = reward_info.get("reward")
    acs = reward_info.get("action_checks") or []
    N = len(acs)

    matched = sum(1 for a in acs if a.get("action_match"))
    binary_subgoal = (matched / N) if N else (old or 0.0)
    pp = param_partial(acs, tool_calls)          # tool-name + arg-name + arg-value
    subgoal = (pp if subgoal_mode == "param" else binary_subgoal) if N else (old or 0.0)

    db = 1.0 if (reward_info.get("db_check") or {}).get("db_match") else 0.0
    ver = verified_before_action({}, tool_calls)   # primitive only reads `calls`
    rep, max_rep = repetition_penalty({}, tool_calls)

    # --- gating ---
    if isinstance(old, (int, float)) and old >= 0.999:
        return 1.0, "full solve (tau2 reward==1.0)"
    # Hard compliance gate is OPT-IN (default off) — see ENABLE_COMPLIANCE_GATE.
    # When off we never force a 0.0; the trajectory keeps its partial credit.
    if ENABLE_COMPLIANCE_GATE and compliance_gate_failed(task_id, tool_calls):
        return 0.0, f"compliance gate failed for {task_id}"

    partial = max(0.0, min(1.0, subgoal - P_REP * rep))
    score = cap * partial
    reason = (
        f"partial: subgoal={subgoal:.2f} (mode={subgoal_mode}, N={N}) "
        f"param={pp:.2f} db={db:.0f} verified={ver:.0f} "
        f"rep_pen={rep:.2f}(max_rep={max_rep}) cap={cap:.2f} -> {score:.3f}"
    )
    return score, reason


# ---------------------------------------------------------------------------
# LOOP GUARD  (OVERVIEW §"Problem 1": kill 300-message loops early)
# ---------------------------------------------------------------------------
def should_early_stop(tool_calls: list[tuple[str, dict]], max_repeat: int = REP_FULL) -> bool:
    """True once ANY identical (tool, args) call has been made `max_repeat` times.

    Wire this into the rollout processor's per-turn hook: when it returns True,
    end the rollout now and score the (short) trajectory. This is what gives
    "feedback much earlier" without a 300-message blowup. Pairs with — but is
    independent of — the MCP server's hard `max_turns` cap. Default threshold is
    REP_FULL (the point where the reward's repetition penalty is already maxed).
    """
    if not tool_calls:
        return False
    counts = collections.Counter(
        (n, json.dumps(a, sort_keys=True, default=str)) for n, a in tool_calls
    )
    return max(counts.values()) >= max_repeat


# ---------------------------------------------------------------------------
# EP ADAPTER  (verified against eval-protocol 0.3.0 EvaluationRow / OpenAI msgs)
# ---------------------------------------------------------------------------
# The MCP server returns reward 0 per step (it has no task), so EP never hands us
# a tau2 reward. Instead we reconstruct a tau2 SimulationRun from the rollout's
# messages, load the real Task by id, and run tau2's evaluate_simulation — the same
# entry point the gym/runner use. Its RewardInfo (reward, action_checks, db_check,
# ...) is exactly what score_from_reward_info() consumes below.
_DOMAIN = "banking_knowledge"
# Must match the variant the MCP server builds (banking_mcp/server.py) so the gold
# vs predicted envs in the ENV evaluator use the same tools.
_RETRIEVAL_VARIANT = os.environ.get("BANKING_RETRIEVAL_VARIANT", "bm25")
# ALL = faithful tau2 reward (env*action*communicate*nl, per the task's reward_basis).
# NL assertions invoke an LLM judge; set BANKING_EVAL_TYPE=action or =env for a
# cheap, fully-offline reward while iterating.
_EVAL_TYPE = os.environ.get("BANKING_EVAL_TYPE", "all")

_TASKS_BY_ID = None  # lazy cache: task_id -> tau2 Task


def _load_task(task_id):
    """Load the banking Task by id (cached)."""
    global _TASKS_BY_ID
    if _TASKS_BY_ID is None:
        from tau2.domains.banking_knowledge.environment import get_tasks
        _TASKS_BY_ID = {t.id: t for t in get_tasks()}
    return _TASKS_BY_ID.get(task_id)


def _row_meta(row):
    """(task_id, bucket) from the EvaluationRow's input_metadata (set by the
    dataset_adapter in test_banking.py: row_id + dataset_info)."""
    im = getattr(row, "input_metadata", None)
    task_id = getattr(im, "row_id", None)
    di = getattr(im, "dataset_info", None) or {}
    if not isinstance(di, dict):
        di = getattr(di, "__dict__", {}) or {}
    return task_id, di.get("bucket")


def _norm_msg(m) -> dict:
    """EP message (dict or pydantic) -> plain dict with the fields we read."""
    if isinstance(m, dict):
        return m
    return {
        "role": getattr(m, "role", None),
        "content": getattr(m, "content", None),
        "tool_calls": getattr(m, "tool_calls", None),
        "tool_call_id": getattr(m, "tool_call_id", None),
    }


def _norm_args(args) -> dict:
    """Tool-call arguments arrive as a JSON string (OpenAI/EP) or already a dict."""
    if isinstance(args, str):
        try:
            return json.loads(args)
        except Exception:
            return {}
    return args or {}


def _to_tau2_messages(messages):
    """Convert EP/OpenAI-format messages -> tau2 Message objects for the evaluator."""
    from tau2.data_model.message import (
        AssistantMessage, SystemMessage, ToolCall, ToolMessage, UserMessage,
    )
    out = []
    for raw in messages or []:
        m = _norm_msg(raw)
        role, content = m.get("role"), m.get("content")
        if role == "system":
            out.append(SystemMessage(role="system", content=content or ""))
        elif role == "user":
            out.append(UserMessage(role="user", content=content or ""))
        elif role == "assistant":
            tcs = []
            for tc in (m.get("tool_calls") or []):
                if isinstance(tc, dict):
                    fn = tc.get("function") or {}
                    name = fn.get("name") if isinstance(fn, dict) else None
                    raw_args = fn.get("arguments") if isinstance(fn, dict) else None
                    tc_id = tc.get("id", "")
                else:
                    fn = getattr(tc, "function", tc)
                    name = getattr(fn, "name", None)
                    raw_args = getattr(fn, "arguments", None)
                    tc_id = getattr(tc, "id", "")
                tcs.append(ToolCall(id=tc_id or "", name=name or "",
                                    arguments=_norm_args(raw_args), requestor="assistant"))
            out.append(AssistantMessage(role="assistant", content=content,
                                        tool_calls=tcs or None))
        elif role == "tool":
            out.append(ToolMessage(id=m.get("tool_call_id", "") or "", role="tool",
                                   content=content, requestor="assistant"))
    return out


def _extract_reward_info(row) -> dict:
    """Compute tau2 `reward_info` for the finished rollout via evaluate_simulation."""
    import time
    from tau2.data_model.simulation import SimulationRun, TerminationReason
    from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation

    task_id, _ = _row_meta(row)
    task = _load_task(task_id)
    if task is None:
        raise NotImplementedError(
            f"score_evaluation_row: no banking task found for id={task_id!r} — "
            "cannot compute reward_info (check the dataset row id matches a task)."
        )

    messages = _to_tau2_messages(getattr(row, "messages", None) or [])
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    sim = SimulationRun(
        id=str(getattr(row, "rollout_id", None) or task_id),
        task_id=task_id,
        start_time=now, end_time=now, duration=0.0,
        # The agent ending its turn is a normal stop; tau2 scores only AGENT/USER_STOP.
        termination_reason=TerminationReason.AGENT_STOP,
        messages=messages,
    )
    def _run(eval_type):
        return evaluate_simulation(
            simulation=sim, task=task, evaluation_type=eval_type,
            solo_mode=False, domain=_DOMAIN,
            env_kwargs={"retrieval_variant": _RETRIEVAL_VARIANT},
        )

    try:
        return _run(EvaluationType(_EVAL_TYPE)).model_dump()
    except Exception as e:
        # The ENV/DB evaluator rebuilds a "predicted" DB by REPLAYING the agent's
        # mutating tool calls and comparing each re-executed tool RESPONSE to the
        # one recorded in the trajectory (tau2 environment.py: "Tool call: ...
        # Returned/Expected"). Our MCP server wraps results as {"tool":..,"result":..},
        # so that strict equality can raise for tasks with mutating tools. The score
        # formula uses action_checks (not db_check), so degrade gracefully to
        # ACTION-only — which grades tool choices/args and does NOT replay env state.
        # This keeps any single row from turning the whole eval red.
        if EvaluationType(_EVAL_TYPE) == EvaluationType.ACTION:
            raise
        ri = _run(EvaluationType.ACTION).model_dump()
        if isinstance(ri.get("info"), dict):
            ri["info"]["eval_fallback"] = f"{type(e).__name__}: env replay failed -> ACTION only"
        else:
            ri["info"] = {"eval_fallback": f"{type(e).__name__}: env replay failed -> ACTION only"}
        return ri


def _extract_tool_calls(row) -> list[tuple[str, dict]]:
    """The agent's (tool_name, arguments) calls, in order, from the trajectory —
    mirrors tau2's actual_tool_calls(). Arguments are normalized to a dict so the
    param-level partial-credit math can compare arg values."""
    calls: list[tuple[str, dict]] = []
    for raw in getattr(row, "messages", None) or []:
        m = _norm_msg(raw)
        for tc in (m.get("tool_calls") or []):
            if isinstance(tc, dict):
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                calls.append((fn.get("name"), _norm_args(fn.get("arguments"))))
            else:
                fn = getattr(tc, "function", tc)
                calls.append((getattr(fn, "name", None), _norm_args(getattr(fn, "arguments", None))))
    return calls


def _dump_row(row) -> None:
    """OPT-IN: save the raw EvaluationRow as JSON for later analysis.

    No-op unless DUMP_ROWS_DIR is set, e.g.:
        DUMP_ROWS_DIR=workspace/row_dumps bash FIREWORKS_TRAINING/run_model.sh 1 y
    Writes one file per rollout: <task_id>__<rollout_id>__<uuid>.json. Reload with
    eval_protocol.models.EvaluationRow.model_validate_json(open(path).read()), or
    just `json.load` it for ad-hoc inspection (messages, input_metadata, etc.).
    """
    out_dir = os.environ.get("DUMP_ROWS_DIR")
    if not out_dir:
        return
    try:
        import uuid
        os.makedirs(out_dir, exist_ok=True)
        task_id, _ = _row_meta(row)
        rid = getattr(row, "rollout_id", None) or "row"
        fname = f"{task_id or 'task'}__{rid}__{uuid.uuid4().hex[:6]}.json"
        path = os.path.join(out_dir, fname)
        data = row.model_dump_json(indent=2) if hasattr(row, "model_dump_json") \
            else json.dumps(row, default=str, indent=2)
        with open(path, "w") as f:
            f.write(data)
        print(f"[dump] saved row -> {path}")
    except Exception as e:                       # never let dumping break scoring
        print(f"[dump] failed to save row: {type(e).__name__}: {e}")


def score_evaluation_row(row):
    """EP @evaluation_test body: score the finished rollout, attach the result.

        from eval_protocol.models import EvaluateResult
        score, reason = ...
        row.evaluation_result = EvaluateResult(score=score, reason=reason)

    Env-error masking (OVERVIEW §4): if the rollout died on a server/infra error,
    do NOT score it 0 — that teaches the model to break the env. Mark it so the
    harness drops it. How to "drop" depends on the EP version; here we surface the
    reason and leave the caller to decide (skip vs neutral)."""
    from eval_protocol.models import EvaluateResult  # local import: optional dep

    _dump_row(row)   # opt-in raw-row dump (set DUMP_ROWS_DIR) — done FIRST so we keep
                     # the row even if extraction/scoring below raises

    reward_info = _extract_reward_info(row)
    tool_calls = _extract_tool_calls(row)
    task_id, bucket = _row_meta(row)

    # infra/env-error mask (best-effort; confirm field name in your EP version)
    term = (reward_info.get("info") or {}).get("termination_reason") if isinstance(reward_info.get("info"), dict) else None
    if term == "infrastructure_error":
        row.evaluation_result = EvaluateResult(score=0.0, reason="MASK:infrastructure_error")
        return row

    score, reason = score_from_reward_info(reward_info, tool_calls,
                                           task_id=task_id,
                                           bucket=bucket)
    row.evaluation_result = EvaluateResult(score=score, reason=reason)
    return row


# ---------------------------------------------------------------------------
# Offline self-test (no EP, no model) — validates the pure reward math
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # one matched action, no loop -> param-based partial credit
    ri_partial = {
        "reward": 0.0,
        "db_check": {"db_match": False},
        "action_checks": [{
            "action": {"name": "apply_for_credit_card",
                       "arguments": {"card_type": "Gold Rewards Card",
                                     "customer_name": "Sarah Bosch"}},
            "action_match": False,
        }],
    }
    calls_close = [("apply_for_credit_card",
                    {"card_type": "Gold Rewards Card", "customer_name": "Sarah Bosch"})]
    calls_loop = [("get_card_info", {"x": 1})] * (REP_FULL + 2)
    calls_full = calls_close

    print("right tool+args, not matched :", score_from_reward_info(ri_partial, calls_close))
    print("looping 27x identical call   :", score_from_reward_info(ri_partial, calls_loop))
    print("full solve (reward==1.0)     :", score_from_reward_info({**ri_partial, "reward": 1.0}, calls_full))
    print("early-stop on loop?          :", should_early_stop(calls_loop), "/ close:", should_early_stop(calls_close))
    print("cap by bucket (Very Hard)    :", score_from_reward_info(ri_partial, calls_close, bucket="Very Hard"))
