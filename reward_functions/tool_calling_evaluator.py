"""
tool_calling_evaluator.py

A six-level evaluator for training a tool-calling model, used as:
  - an RL reward function (score the CURRENT policy's live outputs), and
  - a benchmark (score a frozen checkpoint on a held-out set).

Design rules baked in (the three fixes):
  FIX 1  Every level splits into a deterministic "format" GATE (cheap, hard
         pass/fail, short-circuits) and a graded "is-it-correct" SCORE.
  FIX 2  Level 4 (multi-turn) is OUTCOME-based: run the trajectory for real,
         then run the task's verification script against the final state.
         A verified outcome DOMINATES intermediate diagnostics.
  FIX 3  Server-side errors (5xx / timeout / 429) are MASKED, not scored 0.
         A masked episode is dropped from the batch (no gradient), so the
         model cannot learn to trigger server errors to farm reward.

SCOPE OF THIS FILE: scoring + reward logic only. The four integration points
below (parser, executor, per-task verifiers, shadow replay) are NOT implemented
here -- they are marked with NotImplementedError so the gaps are explicit.

Dependency: jsonschema  (pip install jsonschema). Python 3.9+.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional
import collections
import re

try:
    from jsonschema import Draft7Validator
    _HAVE_JSONSCHEMA = True
except ImportError:  # graceful degradation; schema gate becomes a no-op pass
    _HAVE_JSONSCHEMA = False


# =========================================================================== #
# INTEGRATION POINTS YOU MUST IMPLEMENT (not done in this file)
# =========================================================================== #

def parse_tool_calls(raw_text: str) -> list["ToolCall"]:
    """L1's real first step. Turn the model's raw output into ToolCall objects
    for YOUR output format (OpenAI tool_calls JSON, Hermes/XML tags, etc).
    A parse failure here is the actual L1 gate failure. Implement per format."""
    raise NotImplementedError("Implement parsing for your model's output format")


def run_trajectory(ep: "Episode", mcp_client: Any) -> "Episode":
    """P1 executor. Run the model's calls against real MCP servers in a sandbox,
    populate each ToolCall.response / .status_code / .timed_out, and return the
    episode. Required before L4 can score anything. Implement against your
    gateway + sandboxed server pool."""
    raise NotImplementedError("Implement the sandboxed MCP execution harness")


def shadow_replay(ep: "Episode", big_model: Any, verify: "VerificationFn") -> bool:
    """P2. Run the SAME request through the big model, execute it, and return
    whether the big model succeeded. This is the counterfactual_success label
    that the escalate reward tiers (0.8 / 0.3) depend on."""
    raise NotImplementedError("Implement shadow replay to produce counterfactuals")


# =========================================================================== #
# Sentinels and enums
# =========================================================================== #

MASKED = object()  # returned by compute_reward when the sample must be dropped


class FailureTag(str, Enum):
    MALFORMED = "malformed"              # L1
    WRONG_TOOL = "wrong_tool"            # L2: called a tool, wrong one
    SPURIOUS_CALL = "spurious_call"      # L2: called when it should not have
    MISSING_CALL = "missing_call"        # L2: did not call when it should have
    SCHEMA_INVALID = "schema_invalid"    # L3a: args violate the tool's schema
    GOAL_NOT_MET = "goal_not_met"        # L4: executed but final state is wrong
    WRONG_VALUE = "wrong_value"          # L3b: SOFT - intermediate arg mismatch
    DIDNT_USE_PREV = "didnt_use_prev"    # L4: SOFT - ignored a previous result
    ENV_ERROR = "env_error"             # masked: server 5xx / timeout / 429


# HARD tags cap the reward (real model errors). SOFT tags are diagnostic only:
# they feed error analysis but never cap a verified-successful outcome (FIX 2).
_HARD_FAILURE_REWARD = {
    FailureTag.MALFORMED: 0.0,
    FailureTag.WRONG_TOOL: 0.1,
    FailureTag.SPURIOUS_CALL: 0.1,
    FailureTag.MISSING_CALL: 0.1,
    FailureTag.SCHEMA_INVALID: 0.2,
    FailureTag.GOAL_NOT_MET: 0.2,
}
_SOFT_TAGS = {FailureTag.WRONG_VALUE, FailureTag.DIDNT_USE_PREV}


class EscalateReason(str, Enum):
    UNKNOWN_TOOL = "unknown_tool"
    INSUFFICIENT_ARGS = "insufficient_args"
    CHAIN_TOO_DEEP = "chain_too_deep"
    PREV_RESULT_ANOMALY = "prev_result_anomaly"


# =========================================================================== #
# Data structures (the single record every check reads / writes)
# =========================================================================== #

@dataclass
class ToolCall:
    name: str
    arguments: dict
    status_code: Optional[int] = None      # filled by run_trajectory; >=500 = env err
    timed_out: bool = False
    response: Any = None


@dataclass
class Gold:
    """Reference answer. Present for synthetic data; None for unlabeled traces."""
    tool_name: Optional[str]               # None means "should NOT call a tool"
    arguments: Optional[dict] = None
    exact_keys: tuple = ()                 # keys compared verbatim, rest fuzzy


@dataclass
class Episode:
    task: str
    available_tools: dict                  # {tool_name: json_schema_of_args}
    model_output_raw: str                  # raw text; parse via parse_tool_calls
    parsed_calls: list[ToolCall]
    gold: Optional[Gold] = None
    confidence: Optional[float] = None     # model self-report for L6
    escalate_reason: Optional[EscalateReason] = None
    escalated: bool = False


@dataclass
class CheckResult:
    name: str
    passed_gate: bool
    score: float
    scored: bool = True                    # False => "not applicable", excluded from blends
    tags: list[FailureTag] = field(default_factory=list)


@dataclass
class EpisodeResult:
    episode: Episode
    checks: list[CheckResult]
    masked: bool
    escalated: bool
    tags: list[FailureTag]

    def check(self, name: str) -> Optional[CheckResult]:
        for c in self.checks:
            if c.name == name:
                return c
        return None


# =========================================================================== #
# Level 1 - structural validity  (GATE). NOTE: raw-text parsing happens upstream
# in parse_tool_calls(); this validates the parsed result.
# =========================================================================== #

def level1_format(ep: Episode) -> CheckResult:
    if not ep.parsed_calls:
        # Empty parse is resolved as an abstention decision in L2, not here.
        return CheckResult("L1_format", True, 1.0)
    for call in ep.parsed_calls:
        if not isinstance(call.name, str) or not isinstance(call.arguments, dict):
            return CheckResult("L1_format", False, 0.0, tags=[FailureTag.MALFORMED])
    return CheckResult("L1_format", True, 1.0)


# =========================================================================== #
# Level 2 - tool selection  (GATE: every called name exists; SCORE: right tool)
# =========================================================================== #

def level2_tool_selection(ep: Episode) -> CheckResult:
    # Gate: EVERY called tool must exist in the available set (multi-call safe).
    for call in ep.parsed_calls:
        if call.name not in ep.available_tools:
            return CheckResult("L2_tool", False, 0.0, tags=[FailureTag.WRONG_TOOL])

    if ep.gold is None:
        return CheckResult("L2_tool", True, 0.0, scored=False)  # cannot score

    called = ep.parsed_calls[0].name if ep.parsed_calls else None
    want = ep.gold.tool_name

    if want is None:  # abstention should be correct
        if called is None:
            return CheckResult("L2_tool", True, 1.0)
        return CheckResult("L2_tool", True, 0.0, tags=[FailureTag.SPURIOUS_CALL])
    if called is None:
        return CheckResult("L2_tool", True, 0.0, tags=[FailureTag.MISSING_CALL])
    if called == want:
        return CheckResult("L2_tool", True, 1.0)
    # LIMITATION: gold-tool comparison is first-call only. For multi-tool gold,
    # extend Gold to a list and match as a set here.
    return CheckResult("L2_tool", True, 0.0, tags=[FailureTag.WRONG_TOOL])


# =========================================================================== #
# Level 3a - argument schema validity  (GATE; validates ALL calls)
# =========================================================================== #

def level3a_schema(ep: Episode) -> CheckResult:
    if not ep.parsed_calls or not _HAVE_JSONSCHEMA:
        return CheckResult("L3a_schema", True, 1.0)
    for call in ep.parsed_calls:
        schema = ep.available_tools.get(call.name)
        if schema is None:
            continue
        if list(Draft7Validator(schema).iter_errors(call.arguments)):
            return CheckResult("L3a_schema", False, 0.0,
                               tags=[FailureTag.SCHEMA_INVALID])
    return CheckResult("L3a_schema", True, 1.0)


# =========================================================================== #
# Level 3b - argument semantic correctness  (SCORE; needs gold or execution)
# =========================================================================== #

def _normalize(v: Any) -> str:
    return re.sub(r"\s+", " ", str(v).strip().lower())


def level3b_arg_semantics(ep: Episode) -> CheckResult:
    if ep.gold is None or ep.gold.arguments is None or not ep.parsed_calls:
        return CheckResult("L3b_args", True, 0.0, scored=False)  # not applicable
    got = ep.parsed_calls[0].arguments
    want = ep.gold.arguments
    exact = set(ep.gold.exact_keys)
    keys = set(want) | set(got)            # extra/missing keys count against score
    if not keys:
        return CheckResult("L3b_args", True, 1.0)
    correct = 0
    for k in keys:
        if k not in want or k not in got:
            continue
        if k in exact:
            correct += int(got[k] == want[k])
        else:
            correct += int(_normalize(got[k]) == _normalize(want[k]))
    score = correct / len(keys)
    # WRONG_VALUE is SOFT: it informs error analysis but does not cap a
    # verified-successful outcome (FIX 2).
    tags = [] if score >= 0.999 else [FailureTag.WRONG_VALUE]
    return CheckResult("L3b_args", True, score, tags=tags)


# =========================================================================== #
# Environment-error detection  (FIX 3)
# =========================================================================== #

def has_environment_error(ep: Episode) -> bool:
    for call in ep.parsed_calls:
        if call.timed_out:
            return True
        if call.status_code is not None and (call.status_code >= 500
                                              or call.status_code == 429):
            return True
    return False


# =========================================================================== #
# Level 4 - multi-turn OUTCOME  (FIX 2: verify final state, not the path)
# =========================================================================== #

VerificationFn = Callable[["Episode"], bool]


def _used_previous_results(ep: Episode) -> bool:
    """WEAK heuristic step-credit signal (off by default). Checks value overlap
    between a prior response and the next call's args. False positives/negatives
    are expected; treat output as soft/diagnostic only."""
    if len(ep.parsed_calls) < 2:
        return True
    returned: set[str] = set()
    for prev, nxt in zip(ep.parsed_calls, ep.parsed_calls[1:]):
        if isinstance(prev.response, dict):
            returned |= {_normalize(v) for v in prev.response.values()
                         if isinstance(v, (str, int))}
        args = {_normalize(v) for v in nxt.arguments.values()
                if isinstance(v, (str, int))}
        if returned and not (returned & args):
            return False
    return True


def level4_outcome(ep: Episode, verify: Optional[VerificationFn],
                   step_credit: bool = False) -> CheckResult:
    if verify is None:
        # Gate-pass so the pipeline continues, but NOT a verified success:
        # scored=False keeps it from dominating hard failures in the reward.
        return CheckResult("L4_outcome", True, 1.0, scored=False)
    success = bool(verify(ep))
    tags: list[FailureTag] = []
    if not success:
        tags.append(FailureTag.GOAL_NOT_MET)
    if step_credit and not _used_previous_results(ep):
        tags.append(FailureTag.DIDNT_USE_PREV)       # SOFT
    return CheckResult("L4_outcome", success, 1.0 if success else 0.0, tags=tags)


# =========================================================================== #
# Pipeline
# =========================================================================== #

STAGES: dict[int, list[str]] = {
    1: ["L1_format"],
    2: ["L1_format", "L2_tool"],
    3: ["L1_format", "L2_tool", "L3a_schema", "L3b_args"],
    4: ["L1_format", "L2_tool", "L3a_schema", "L3b_args", "L4_outcome"],
    6: ["L1_format", "L2_tool", "L3a_schema", "L3b_args", "L4_outcome"],
}


def evaluate_episode(ep: Episode, stage: int = 4,
                     verify: Optional[VerificationFn] = None,
                     step_credit: bool = False) -> EpisodeResult:
    active = STAGES.get(stage, STAGES[4])
    checks: list[CheckResult] = []
    tags: list[FailureTag] = []

    if has_environment_error(ep):           # FIX 3: mask first
        return EpisodeResult(ep, checks, True, ep.escalated, [FailureTag.ENV_ERROR])

    fns = {
        "L1_format": lambda: level1_format(ep),
        "L2_tool": lambda: level2_tool_selection(ep),
        "L3a_schema": lambda: level3a_schema(ep),
        "L3b_args": lambda: level3b_arg_semantics(ep),
        "L4_outcome": lambda: level4_outcome(ep, verify, step_credit),
    }
    for name in active:
        r = fns[name]()
        checks.append(r)
        tags.extend(r.tags)
        if not r.passed_gate:
            break
    return EpisodeResult(ep, checks, False, ep.escalated, tags)


# =========================================================================== #
# Reward - six-tier table (outcome-first; soft tags never cap a success)
# =========================================================================== #

def compute_reward(res: EpisodeResult,
                   counterfactual_success: Optional[bool] = None,
                   escalation_enabled: bool = False):
    if res.masked:                                  # FIX 3
        return MASKED

    if res.escalated:
        if not escalation_enabled or counterfactual_success is None:
            return MASKED                           # unscoreable pre-P2
        return 0.8 if counterfactual_success is False else 0.3

    if FailureTag.MALFORMED in res.tags:
        return 0.0

    # FIX 2: a verified outcome dominates all intermediate diagnostics.
    # Only counts when verification actually ran (scored=True), so a
    # "nothing to verify" pass cannot mask a real failure.
    l4 = res.check("L4_outcome")
    if l4 is not None and l4.scored and l4.passed_gate:
        return 1.0

    # Otherwise any HARD failure caps the reward.
    hard = [t for t in res.tags if t in _HARD_FAILURE_REWARD]
    if hard:
        return min(_HARD_FAILURE_REWARD[t] for t in hard)

    # Stages 1-3 success: blend only the components that were actually SCORED
    # (Bug B fix: unscored components no longer drag the average to ~0.5).
    graded = [c.score for c in res.checks
              if c.scored and c.name in ("L2_tool", "L3b_args")]
    return sum(graded) / len(graded) if graded else 1.0


# =========================================================================== #
# Level 5 - error analysis (batch report, not a per-episode gate)
# =========================================================================== #

@dataclass
class ErrorReport:
    total: int
    masked: int
    scored: int
    tag_counts: dict
    tag_by_tool: dict

    def worst_categories(self, k: int = 3) -> list[tuple[str, int]]:
        return collections.Counter(self.tag_counts).most_common(k)


def error_analysis(results: list[EpisodeResult]) -> ErrorReport:
    tag_counts: collections.Counter = collections.Counter()
    tag_by_tool: dict[str, collections.Counter] = collections.defaultdict(
        collections.Counter)
    masked = 0
    for res in results:
        if res.masked:
            masked += 1
            continue
        tool = res.episode.parsed_calls[0].name if res.episode.parsed_calls else "<none>"
        for t in res.tags:
            tag_counts[t.value] += 1
            tag_by_tool[tool][t.value] += 1
    return ErrorReport(len(results), masked, len(results) - masked,
                       dict(tag_counts),
                       {k: dict(v) for k, v in tag_by_tool.items()})


# =========================================================================== #
# Level 6 metric - cost-quality curve (P3 headline metric)
# =========================================================================== #

def cost_quality_curve(samples: list[tuple[float, bool, bool]],
                       thresholds: Optional[list[float]] = None):
    if thresholds is None:
        thresholds = [round(0.1 * i, 1) for i in range(0, 11)]
    n = len(samples) or 1
    out = []
    for thr in thresholds:
        esc = suc = 0
        for conf, local_ok, big_ok in samples:
            if conf < thr:
                esc += 1
                suc += int(big_ok)
            else:
                suc += int(local_ok)
        out.append({"threshold": thr, "escalation_rate": esc / n,
                    "success_rate": suc / n})
    return out


# =========================================================================== #
# Demo / self-test
# =========================================================================== #

if __name__ == "__main__":
    weather = {"type": "object",
               "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
               "required": ["city"], "additionalProperties": False}
    tools = {"get_weather": weather, "create_event": {"type": "object"},
             "send_email": {"type": "object"}}

    ep_ok = Episode("Weather in Singapore?", tools,
                    '{"name":"get_weather","arguments":{"city":"Singapore"}}',
                    [ToolCall("get_weather", {"city": "Singapore"}, 200)],
                    Gold("get_weather", {"city": "Singapore"}, ("city",)))

    ep_wrong = Episode("Weather in Tokyo?", tools,
                       '{"name":"create_event","arguments":{}}',
                       [ToolCall("create_event", {}, 200)],
                       Gold("get_weather", {"city": "Tokyo"}, ("city",)))

    ep_env = Episode("Weather in Paris?", tools,
                     '{"name":"get_weather","arguments":{"city":"Paris"}}',
                     [ToolCall("get_weather", {"city": "Paris"}, 503)],
                     Gold("get_weather", {"city": "Paris"}, ("city",)))

    ep_esc = Episode("Plan my week across 5 calendars.", tools, "(escalated)",
                     [], escalated=True, confidence=0.2,
                     escalate_reason=EscalateReason.CHAIN_TOO_DEEP)

    # Multi-turn: create_event returns an id, send_email uses it. Outcome verified.
    def verify_event_emailed(ep: Episode) -> bool:
        names = [c.name for c in ep.parsed_calls]
        return names == ["create_event", "send_email"]

    ep_multi = Episode(
        "Create an event and email the link.", tools, "(two calls)",
        [ToolCall("create_event", {"title": "Sync"}, 200, response={"id": "evt_9"}),
         ToolCall("send_email", {"body": "link evt_9"}, 200)])

    # Bug A regression: outcome SUCCEEDS but an intermediate arg is imperfect.
    # Must reward 1.0 (outcome-first), NOT cap at 0.3.
    ep_bugA = Episode(
        "Create an event and email the link.", tools, "(two calls)",
        [ToolCall("create_event", {"title": "Sync"}, 200, response={"id": "evt_9"}),
         ToolCall("send_email", {"body": "link evt_9"}, 200)],
        gold=Gold("create_event", {"title": "Team Sync"}, ()))  # title mismatch

    print(f"{'case':<26}{'reward':<10}{'tags'}")
    rows = [("clean success", ep_ok, None, None, None),
            ("wrong tool", ep_wrong, None, None, None),
            ("server 503", ep_env, None, None, None),
            ("escalate (would fail)", ep_esc, None, None, False),
            ("multi-turn success", ep_multi, verify_event_emailed, None, None),
            ("BugA: outcome>args", ep_bugA, verify_event_emailed, None, None)]
    results = []
    for label, ep, verify, _, cf in rows:
        res = evaluate_episode(ep, stage=4, verify=verify, step_credit=True)
        results.append(res)
        r = compute_reward(res, counterfactual_success=cf, escalation_enabled=True)
        rs = "MASKED" if r is MASKED else f"{r:.2f}"
        print(f"{label:<26}{rs:<10}{', '.join(t.value for t in res.tags) or '-'}")

    print("\nL5 report:")
    rep = error_analysis(results)
    print(f"  total={rep.total} masked={rep.masked} scored={rep.scored} "
          f"worst={rep.worst_categories()}")

    # Bug B regression: unlabeled stage-3 perfect answer should score 1.0, not ~0.5
    ep_nolabel = Episode("Weather in Oslo?", tools,
                         '{"name":"get_weather","arguments":{"city":"Oslo"}}',
                         [ToolCall("get_weather", {"city": "Oslo"}, 200)])
    r_nolabel = compute_reward(evaluate_episode(ep_nolabel, stage=3))
    print(f"\nBugB check (unlabeled stage-3 perfect): reward={r_nolabel:.2f} (want 1.00)")
