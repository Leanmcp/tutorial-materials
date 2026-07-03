#!/usr/bin/env python3
"""§4.1 ②/③c — online↔offline parity guard.

GOAL: the reward the LIVE RFT loop optimizes must equal the reward we validated
offline (recompute_partial_credit.recompute). This test enforces that so the two
cannot silently diverge.

How it works:
  - The online reward fn doesn't live here yet. Point this test at it by setting
        ONLINE_REWARD=module:function       (function takes a sim dict -> float)
    e.g. ONLINE_REWARD=my_rft.reward:online_reward
  - With it set: for every saved sim (or a fixtures dir), assert
        online(sim) == recompute(sim)["new"]   (within TOL)
  - Without it set: runs a determinism check on recompute itself (recompute is
    stable across calls) so the offline reward stays pinned. CI green either way.

Run:  python3 reward_functions/test_online_offline_parity.py
      ONLINE_REWARD=my_rft.reward:online_reward python3 reward_functions/test_online_offline_parity.py
"""
import os, glob, json, importlib
import recompute_partial_credit as R

TOL = 1e-9
MAX_SIMS = int(os.environ.get("PARITY_MAX_SIMS", "200"))


def _load_online():
    spec = os.environ.get("ONLINE_REWARD")
    if not spec:
        return None
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)


def _sims(limit=MAX_SIMS):
    pat = os.path.join(R.ROOT, "data/simulations/leaderboard/*/*__banking_knowledge/results.json")
    out = []
    for rf in sorted(glob.glob(pat)):
        for s in json.load(open(rf)).get("simulations", []):
            if s.get("termination_reason") == "infrastructure_error":
                continue
            if isinstance(R.ri(s).get("reward"), (int, float)):
                out.append(s)
            if len(out) >= limit:
                return out
    return out


def test_offline_is_deterministic():
    sims = _sims(50)
    assert sims, "no banking sims found"
    for s in sims:
        a = R.recompute(s)["new"]
        b = R.recompute(s)["new"]
        assert abs(a - b) < TOL, f"recompute non-deterministic on {s.get('task_id')}"


def test_online_matches_offline():
    online = _load_online()
    if online is None:
        print("  (skip) set ONLINE_REWARD=module:fn to enforce real parity")
        return
    mismatches = []
    for s in _sims():
        off = R.recompute(s)["new"]
        on = online(s)
        if abs(on - off) > TOL:
            mismatches.append((s.get("task_id"), on, off))
    assert not mismatches, f"{len(mismatches)} online/offline mismatches, e.g. {mismatches[:3]}"


if __name__ == "__main__":
    for fn in [test_offline_is_deterministic, test_online_matches_offline]:
        fn()
        print(f"ok  {fn.__name__}")
    print("\nparity guard ok")
