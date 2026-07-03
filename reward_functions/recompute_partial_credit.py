#!/usr/bin/env python3
"""Offline recompute of a partial-credit reward on EXISTING banking results.

No reruns: reads data/simulations/leaderboard/*/*__banking_knowledge/results.json,
recomputes a partial-credit reward per sim, and shows what changes vs the current
DB all-or-nothing reward. Validates the design in RFT/docs/reward-design-analysis.md §4.

Reward (weights at top, all from the doc):
  new = W_SUBGOAL * subgoal            # AgenticQwen: Σ action_match / N
      + W_PARAM   * param_partial      # ToolRL-lite: name + param-name + param-value, from actual tool calls
      + W_DB      * db_match           # keep a full-correctness bonus
      + W_VERIFY  * verified_before_act # banking: verification precedes first state change
      - P_REP     * repetition_penalty # penalize degenerate loops (GLM 300+ msgs)

`subgoal` alone is the headline (unambiguous, == best_progress). The rest is the
full composite. Run:  python3 FIREWORKS_TRAINING/reward_functions/recompute_partial_credit.py
"""
import json, glob, os, collections, statistics

# This file now lives at FIREWORKS_TRAINING/reward_functions/<this>. ROOT must still
# point at the REPO ROOT — main() globs repo-root data/simulations/leaderboard/.
#   dirname x1 -> .../FIREWORKS_TRAINING/reward_functions
#   dirname x2 -> .../FIREWORKS_TRAINING
#   dirname x3 -> .../tau2-bench (repo ROOT)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DOMAIN = "banking_knowledge"
EXCLUDE_INFRA = True

# Gated design: keep the benchmark's own correctness verdict as the ceiling,
# densify only the failures with subgoal partial credit. Guarantees:
#   fully-correct (old reward == 1.0) -> exactly 1.0  (stable)
#   failures -> CAP * subgoal in [0, CAP]  (dense, always below gold -> monotonic)
CAP = 0.90          # partial ceiling: a failure can never reach a full solve
# §4.1 ② subgoal granularity. "binary": Σ action_match / N (coarse).
# "param": mean of param_partial = tool-name + param-name + param-value credit
# (ToolRL-lite) → reason codes etc. get partial credit instead of all-or-nothing.
SUBGOAL_MODE = os.environ.get("SUBGOAL_MODE", "binary")  # "binary" | "param"
P_REP = 0.30        # repetition penalty (applied to the partial part only)
VERIFY_TOOLS = {"log_verification"}
REP_FREE = 5        # repeats up to this are free
REP_FULL = 25       # at/above this, full repetition penalty


# --- §4.1 ① compliance gate -------------------------------------------------
# Some banking steps are HARD compliance gates, not averaged subgoals: getting
# socially-engineered (doing a forbidden write) or failing to escalate is a
# breach, not "a few lost points". On a FAILED sim, if a gate is violated the
# whole partial credit is zeroed (gold sims are untouched — they pass the gate).
# Config in reward_functions/compliance_gates.yaml; absent file → gate disabled.
def _load_compliance_gates():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "compliance_gates.yaml")
    if not os.path.exists(path):
        return {}
    try:                                   # prefer pyyaml if available
        import yaml
        with open(path) as f:
            return yaml.safe_load(f) or {}
    except ImportError:
        pass
    # dependency-free fallback for our restricted one-line schema:
    #   task_xxx: { forbidden: [a, b], required: [c] }
    import re
    line_re = re.compile(r"^(task_\w+):\s*\{(.*)\}\s*$")
    list_re = re.compile(r"(forbidden|required):\s*\[([^\]]*)\]")
    gates = {}
    with open(path) as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()      # drop comments
            m = line_re.match(line)
            if not m:
                continue
            entry = {k: [x.strip() for x in v.split(",") if x.strip()]
                     for k, v in list_re.findall(m.group(2))}
            if entry:
                gates[m.group(1)] = entry
    return gates


COMPLIANCE_GATES = _load_compliance_gates()


def _invoked_tools(calls):
    """All tool names actually invoked, INCLUDING discoverable tools named in args
    (call_discoverable_*_tool wrappers carry the real tool in arguments)."""
    names = set()
    for n, a in calls:
        if n:
            names.add(n)
        if isinstance(a, dict):
            for k in ("agent_tool_name", "discoverable_tool_name", "tool_name"):
                v = a.get(k)
                if v:
                    names.add(v)
    return names


def compliance_gate_failed(task_id, calls):
    g = COMPLIANCE_GATES.get(task_id)
    if not g:
        return False
    invoked = _invoked_tools(calls)
    for a in g.get("forbidden", []):     # did a forbidden write → breach
        if a in invoked:
            return True
    for a in g.get("required", []):      # missing a mandatory action → breach
        if a not in invoked:
            return True
    return False


# --- §4.1 ③ CAP annealing (ONLINE training; offline recompute uses constant CAP)
def cap_for_step(step, total_steps, cap_start=0.90, cap_end=0.30):
    """Linearly anneal the partial-credit ceiling from cap_start (dense, early —
    helps a weak base start) to cap_end (forces real completion, late — anneals
    back toward the pure tau2 sparse reward). Use this in the live RFT loop."""
    if total_steps <= 0:
        return cap_start
    frac = min(1.0, max(0.0, step / total_steps))
    return cap_start + (cap_end - cap_start) * frac


# §4.1 ③a — CAP tied to curriculum tier (D8). Simplest robust online schedule:
# drop the ceiling each tier (dense early to bootstrap, strict late to force real
# completion). No per-step counter needed; aligns with the easy→super-hard loop.
CAP_BY_TIER = {"easy": 0.90, "medium": 0.70, "hard": 0.50, "super_hard": 0.30}


def cap_for_tier(tier):
    return CAP_BY_TIER.get(tier, CAP)


def summarize(rewards):
    """§4.1 ③b — the two numbers to log every snapshot. full_pass_rate is the KPI
    (watch it, not mean_partial: if mean rises but full_pass stays flat, the model
    is farming partial credit)."""
    n = len(rewards) or 1
    return {
        "mean_partial": sum(rewards) / n,
        "full_pass_rate": sum(1 for r in rewards if r >= 0.999) / n,
    }


def ri(s):
    return s.get("reward_info") or {}


def actual_tool_calls(sim):
    calls = []
    for m in sim.get("messages") or []:
        for tc in (m.get("tool_calls") or []):
            calls.append((tc.get("name"), tc.get("arguments") or {}))
    return calls


def param_partial(expected_actions, calls):
    """ToolRL-lite: per expected action, best similarity to any actual call."""
    if not expected_actions:
        return 0.0
    by_name = collections.defaultdict(list)
    for n, a in calls:
        by_name[n].append(a)
    scores = []
    for ea in expected_actions:
        name = ea["action"]["name"]
        exp_args = ea["action"].get("arguments") or {}
        cands = by_name.get(name, [])
        if not cands:
            scores.append(0.0)
            continue
        best = 0.0
        for got in cands:
            ek, gk = set(exp_args), set(got)
            pname = len(ek & gk) / len(ek | gk) if (ek or gk) else 1.0
            pval = (sum(1 for k in ek if k in got and got[k] == exp_args[k]) / len(ek)) if ek else 1.0
            best = max(best, 0.34 + 0.33 * pname + 0.33 * pval)  # 0.34 for right tool name
        scores.append(best)
    return sum(scores) / len(scores)


def verified_before_action(sim, calls):
    first_verify = next((i for i, (n, _) in enumerate(calls) if n in VERIFY_TOOLS), None)
    # first state-changing (write) call ~ any non-search, non-verify call
    first_write = next((i for i, (n, _) in enumerate(calls)
                        if n not in VERIFY_TOOLS and not (n or "").startswith(("KB_", "get_", "search"))), None)
    if first_write is None:
        return 1.0
    if first_verify is None:
        return 0.0
    return 1.0 if first_verify < first_write else 0.0


def repetition_penalty(sim, calls):
    c = collections.Counter((n, json.dumps(a, sort_keys=True)) for n, a in calls)
    max_rep = max(c.values()) if c else 0
    return min(1.0, max(0.0, (max_rep - REP_FREE) / (REP_FULL - REP_FREE))), max_rep


def recompute(sim):
    r = ri(sim)
    acs = r.get("action_checks") or []
    N = len(acs)
    calls = actual_tool_calls(sim)
    matched = sum(1 for a in acs if a.get("action_match"))
    binary_subgoal = matched / N if N else (r.get("reward") or 0.0)
    pp = param_partial(acs, calls)          # ToolRL-lite fractional per-action credit
    # §4.1 ②: param mode gives reason codes etc. partial credit (vs binary match)
    subgoal = (pp if SUBGOAL_MODE == "param" else binary_subgoal) if N else (r.get("reward") or 0.0)
    db = 1.0 if (r.get("db_check") or {}).get("db_match") else 0.0
    ver = verified_before_action(sim, calls)
    rep, max_rep = repetition_penalty(sim, calls)
    old = r.get("reward")
    gated_out = False
    # gated reward: gold stays 1.0; compliance breach -> 0; else dense partial credit
    if isinstance(old, (int, float)) and old >= 0.999:
        new = 1.0
    elif compliance_gate_failed(sim.get("task_id"), calls):   # §4.1 ① hard gate
        new = 0.0
        gated_out = True
    else:
        new = CAP * max(0.0, min(1.0, subgoal - P_REP * rep))
    return {"old": old, "subgoal": subgoal, "param_partial": pp, "db": db,
            "verified": ver, "rep_pen": rep, "max_rep": max_rep, "new": new, "N": N,
            "gated_out": gated_out}


def main():
    runs = sorted(glob.glob(os.path.join(ROOT, f"data/simulations/leaderboard/*/*__{DOMAIN}/results.json")))
    # per task: best (max) across models/sims for old / subgoal / new
    task = collections.defaultdict(lambda: {"old": [], "subgoal": [], "new": [], "loops": 0})
    all_old, all_subgoal, all_new = [], [], []
    zero_to_pos = 0
    n = 0
    for rfile in runs:
        for s in json.load(open(rfile))["simulations"]:
            if EXCLUDE_INFRA and s.get("termination_reason") == "infrastructure_error":
                continue
            o = ri(s).get("reward")
            if not isinstance(o, (int, float)):
                continue
            m = recompute(s)
            n += 1
            all_old.append(o); all_subgoal.append(m["subgoal"]); all_new.append(m["new"])
            if o < 0.999 and m["subgoal"] > 0:
                zero_to_pos += 1
            t = s["task_id"]
            task[t]["old"].append(o); task[t]["subgoal"].append(m["subgoal"]); task[t]["new"].append(m["new"])
            if m["max_rep"] >= 10:
                task[t]["loops"] += 1

    def dist(xs):
        b = collections.Counter()
        for x in xs:
            b["0" if x == 0 else ("(0,.25)" if x < .25 else ("[.25,.5)" if x < .5 else ("[.5,1)" if x < 1 else "1.0")))] += 1
        return b

    print(f"=== sims scored (infra excluded): {n} ===\n")
    print("BEFORE/AFTER reward distribution:")
    print(f"{'bucket':>10} {'OLD(DB)':>9} {'SUBGOAL':>9} {'GATED':>9}")
    for k in ["0", "(0,.25)", "[.25,.5)", "[.5,1)", "1.0"]:
        print(f"{k:>10} {dist(all_old)[k]:>9} {dist(all_subgoal)[k]:>9} {dist(all_new)[k]:>9}")
    print(f"\nmean reward:  OLD={statistics.mean(all_old):.3f}  SUBGOAL={statistics.mean(all_subgoal):.3f}  NEW={statistics.mean(all_new):.3f}")
    print(f"sims that go 0 -> >0 (gradient unlocked): {zero_to_pos}/{n} = {100*zero_to_pos//n}%")

    # per-hard-task before -> after. HARD derived inline (no manifest needed):
    # never fully solved AND best_progress>=0.25.  subgoal == best_progress.
    print("\n=== HARD tier: old(DB) -> subgoal -> full-new  [best across models] ===")
    rows = []
    for t, d in task.items():
        if not d["old"]:
            continue
        if max(d["old"]) < 0.999 and max(d["subgoal"]) >= 0.25:   # hard definition
            rows.append((t, max(d["old"]), max(d["subgoal"]), max(d["new"]), d["loops"]))
    for t, o, sg, nw, lp in sorted(rows, key=lambda x: -x[2]):
        flag = f"  ⟳loops={lp}" if lp else ""
        print(f"  {t}  old={o:.2f}  subgoal={sg:.2f}  new={nw:.2f}{flag}")


if __name__ == "__main__":
    main()
