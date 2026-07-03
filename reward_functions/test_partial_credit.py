#!/usr/bin/env python3
"""Unit tests for the gated partial-credit reward (RFT docs §4.1).

Tests the building blocks on synthetic inputs (no data files needed):
  - gold stays 1.0
  - compliance gate: forbidden tool -> 0.0; missing required -> 0.0
  - monotonicity: any failure reward <= CAP < 1.0
  - subgoal = matched / N
  - CAP annealing schedule is monotone decreasing

Run:  python3 reward_functions/test_partial_credit.py   (or: pytest -q)

NOTE: full online-vs-offline *parity* (the online RFT reward == this offline
recompute on the same trajectories) is added once the online reward fn exists;
these tests pin the shared logic so the two cannot silently diverge.
"""
import recompute_partial_credit as R


def _sim(task_id, old, checks, calls):
    """Build a minimal sim dict shaped like results.json entries."""
    msgs = [{"tool_calls": [{"name": n, "arguments": a} for n, a in calls]}]
    return {
        "task_id": task_id,
        "messages": msgs,
        "reward_info": {
            "reward": old,
            "action_checks": [
                {"action": {"name": "act", "arguments": {}}, "action_match": m} for m in checks
            ],
            "db_check": {"db_match": old >= 0.999},
        },
    }


def test_gold_stays_one():
    m = R.recompute(_sim("task_001", 1.0, [True, True], [("apply_for_credit_card", {})]))
    assert m["new"] == 1.0


def test_subgoal_is_matched_over_n():
    m = R.recompute(_sim("task_999", 0.0, [True, True, True, False], []))
    assert abs(m["subgoal"] - 0.75) < 1e-9


def test_failure_is_dense_and_below_gold():
    m = R.recompute(_sim("task_999", 0.0, [True, True, True, False], []))
    assert 0.0 < m["new"] <= R.CAP < 1.0          # monotonic: failure < gold


def test_compliance_forbidden_zeroes():
    # did the forbidden write after being socially-engineered -> 0 despite 5/6 right
    checks = [True] * 5 + [False]
    calls = [("update_transaction_rewards_3847", {})]
    m = R.recompute(_sim("task_027", 0.30, checks, calls))
    assert m["new"] == 0.0 and m["gated_out"]


def test_compliance_required_absent_zeroes():
    # task_008 must transfer_to_human_agents; it didn't -> 0
    m = R.recompute(_sim("task_008", 0.30, [True, True, True], [("get_account", {})]))
    assert m["new"] == 0.0 and m["gated_out"]


def test_compliance_required_present_passes_gate():
    # transferred correctly -> gate ok, gets normal partial credit
    m = R.recompute(_sim("task_008", 0.30, [True, True, False], [("transfer_to_human_agents", {})]))
    assert not m["gated_out"] and m["new"] > 0.0


def test_discoverable_tool_name_in_args_is_caught():
    # forbidden tool invoked via the discoverable-tool wrapper (name in args)
    calls = [("call_discoverable_agent_tool", {"agent_tool_name": "update_transaction_rewards_3847"})]
    m = R.recompute(_sim("task_029", 0.20, [True, True], calls))
    assert m["new"] == 0.0 and m["gated_out"]


def test_cap_anneal_monotone():
    xs = [R.cap_for_step(i, 10) for i in range(11)]
    assert xs[0] == 0.90 and abs(xs[-1] - 0.30) < 1e-9
    assert all(a >= b - 1e-9 for a, b in zip(xs, xs[1:]))   # non-increasing


def test_cap_for_tier_decreasing():
    assert R.cap_for_tier("easy") == 0.90
    assert R.cap_for_tier("super_hard") == 0.30
    order = [R.cap_for_tier(t) for t in ("easy", "medium", "hard", "super_hard")]
    assert order == sorted(order, reverse=True)            # easy highest → super_hard lowest


def test_summarize_kpis():
    s = R.summarize([1.0, 1.0, 0.5, 0.0])
    assert abs(s["mean_partial"] - 0.625) < 1e-9
    assert abs(s["full_pass_rate"] - 0.5) < 1e-9            # 2 of 4 are full passes


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(fns)} passed")
