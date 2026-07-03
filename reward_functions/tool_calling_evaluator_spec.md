# Tool-Calling Model Evaluator: Six-Level Specification

A curriculum evaluator for training a small tool-calling model. It is used in two ways with the same code: as the **reward function** during reinforcement learning (it scores the outputs of the model currently being trained) and as a **benchmark** during evaluation (it scores a frozen checkpoint on a held-out set). Write each check once, use it for both.

This document specifies the six levels, the reward, the masking rule, the curriculum, and the build phases. It is the prose companion to `tool_calling_evaluator.py`.

## Three principles the whole design rests on

1. **Every level splits into a format gate and a correctness score.** The gate is deterministic, cheap, and decided by code (does this parse, is the tool real, do the arguments match the schema). A failed gate short-circuits the pipeline. The score is the graded part (is this the right tool, is this the right value, was the goal achieved) and lives in [0, 1]. Do not blur the two. The gate protects you from garbage; the score is the training signal.

2. **Level 4 is outcome-based, not path-based.** Multi-turn tasks have many valid paths. Comparing a trajectory step by step against a single gold path punishes correct alternatives. Instead, run the whole trajectory for real and check whether the final state achieves the goal. A verified outcome dominates every intermediate diagnostic.

3. **Separate model errors from environment errors.** When a tool returns a 5xx, a timeout, or a 429, that is not the model's fault. Those episodes are masked: no score, no gradient, dropped from the batch. If you scored them as failures, the model would learn to trigger server errors to farm reward.

## The standard episode record

Every check reads one structure and writes scores and tags into the result. Nothing else is passed around.

```
Episode
  task              natural-language task
  available_tools   { tool_name: json_schema_of_arguments }
  model_output_raw  the raw text the model emitted
  parsed_calls      [ ToolCall ]  (produced by the parser)
  gold              { tool_name, arguments, exact_keys }   present only for labeled data
  confidence        model self-report in [0, 1]            for the router (L6)
  escalate_reason   why the model wants to escalate         for the router (L6)
  escalated         did the model choose to escalate

ToolCall
  name              tool the model called
  arguments         argument dict
  status_code       filled after execution; >= 500 means environment error
  timed_out         filled after execution
  response          tool output, filled after execution
```

Each check is a pure function `check(episode) -> CheckResult`, where a result carries a gate pass/fail, a graded score, a `scored` flag (false means "not applicable here", so it is excluded from score blends), and a list of failure tags.

## How it runs during training

You train **one model through a curriculum of stages**, not six separate models. Two things change from stage to stage: which checks are switched on, and the data mix. The checks accumulate. At the stage-4 point an episode still has to clear the L1, L2, and L3a gates before it can earn the L4 outcome score. Earlier-level data is replayed into later stages so the model does not forget level 2 while learning level 4.

The evaluator is the reward function. One reinforcement-learning step looks like this:

```
for each task in the batch:
    1. the current policy generates a tool-call trajectory
    2. parse it (L1). a parse failure is the L1 gate failure
    3. check tool choice (L2) and argument schema (L3a). gates short-circuit
    4. for multi-turn (L4): execute the trajectory against real MCP servers in a
       sandbox, then run the task's verification script on the final state
    5. turn the result into a scalar with the six-tier reward table
    6. if the failure was a server 5xx, timeout, or 429: mask the sample
collect rewards, drop masked samples, compute advantages, update the policy
```

For the supervised cold start, the same evaluator is used as a filter: keep the trajectories whose score is above a threshold, train on those, then switch the evaluator into online-reward mode for reinforcement learning. Do not start with reinforcement learning alone. Cold start with filtered supervised data first.

## The six levels in detail

### Level 1: structural validity (gate)

**Purpose.** Confirm the model produced a well-formed tool call before anything else looks at it.

**Check.** The real first step is parsing: turn `model_output_raw` into `parsed_calls` for your output format (OpenAI tool-call JSON, Hermes-style tags, and so on). A parse failure is the L1 gate failure. After parsing, validate the structure: every call has a string name and a dictionary of arguments.

**Ground truth.** None needed. This is pure structure.

**Output.** Gate pass or fail. A failure tags the episode `malformed` and stops the pipeline; the reward is 0.

**Notes.** A 0.6B model already clears this at around 99 percent, so it is close to graduated. Note that an empty parse (zero calls) is not malformed here. Whether the model should have called anything at all is an L2 question, resolved there.

### Level 2: tool selection (gate plus score)

**Purpose.** Did the model pick the right tool, and did it correctly decide whether to call a tool at all.

**Check.** Three parts.
- Gate: every called tool name must exist in `available_tools`. Calling a tool that does not exist fails the gate.
- Score: the called tool equals the gold tool. Exact match against the label.
- Abstention: if the task needs no tool, the model should not call one. If the task needs a tool, the model should not stay silent.

**Ground truth.** For synthetic data you know the answer. For real traces, a large model labels them. The abstention cases need negative examples in the training data (tasks where the correct action is to call nothing), or the model will over-call. Over-calling is the most common small-model failure, and it is the problem function masking addresses in the Hammer line of work.

**Output.** Score 1 or 0. Failure tags: `wrong_tool` (called the wrong existing tool), `spurious_call` (called when it should have abstained), `missing_call` (abstained when it should have called).

**Notes.** Gold-tool comparison is currently first-call only. For tasks whose gold answer is a set of tools, extend the gold structure to a list and compare as a set.

### Level 3a: argument schema validity (gate)

**Purpose.** Are the arguments structurally legal for the chosen tool.

**Check.** Validate each call's arguments against that tool's JSON schema (types, required fields, enums, additional-property rules) with a standard JSON-schema validator. Every call is checked, not only the first.

**Ground truth.** None needed beyond the tool's own schema.

**Output.** Gate pass or fail. A failure tags the episode `schema_invalid` and stops the pipeline.

**Notes.** A schema-invalid argument set is the kind of thing a real server would reject with a 4xx, so it sits in the low reward band, not at zero.

### Level 3b: argument semantic correctness (score)

**Purpose.** Are the argument values the right values for this task, not just well-typed.

**Check.** Compare argument values to the gold arguments. For fields that must match exactly (identifiers, enums), compare verbatim. For free-text fields (a search query, a message body), normalize and compare, or fall back to execution and check the tool returned the right thing. The score is the fraction of keys that match, with extra or missing keys counting against the score.

**Ground truth.** Gold arguments for labeled data, or the executed result for the fallback path.

**Output.** Score in [0, 1]. If the score is below a perfect match the episode is tagged `wrong_value`. This tag is **soft**: it informs error analysis but never caps a verified-successful outcome. When there is no label, this check returns `scored = false` and is excluded from the reward blend rather than scored as zero.

### Environment-error masking (runs before scoring)

**Purpose.** Keep server failures out of the gradient.

**Check.** If any call timed out, returned a status of 500 or above, or returned a 429, the episode has an environment error.

**Output.** The episode is masked. It is tagged `env_error`, no levels are scored, and the reward function returns the mask sentinel so the sample is dropped from the batch.

**Notes.** A multi-call episode where any single call hits a server error is masked as a whole in this version. That is the conservative choice. If it wastes too much otherwise-trainable data, change it to mask only the affected step and keep credit for the steps before it.

### Level 4: multi-turn outcome (gate plus score)

**Purpose.** For a multi-step task, was the goal actually achieved.

**Check.** Run the full trajectory against real tools, then run the task's verification script against the final state. The verification script is per task: it knows what "done" means for that task. Example: for "create a calendar event and email the link", the script checks that an event with the right time exists and that an email with a link was sent. Both true means success. This is the model to copy from MCPMark: each task ships its own programmatic verifier that runs in a sandbox. Do not compare against a gold trajectory.

**Optional signal.** A weak data-flow check can look at whether call N+1 consumed a value that call N returned (for example, an identifier passed forward). This gives sub-step credit for multi-turn tasks. It is a heuristic with known false positives and negatives, so it is off by default and its tag is soft.

**Ground truth.** The per-task verification script plus a real execution harness. This level cannot be scored on static datasets. It needs the synthetic-task-plus-real-execution pipeline.

**Output.** Success or failure. A failure tags `goal_not_met` (a hard tag). The optional data-flow miss tags `didnt_use_prev` (a soft tag).

### Level 5: error analysis (a report, not a per-episode gate)

**Purpose.** Tell the data pipeline what to generate more of.

**Check.** This level does not score an episode. It consumes the failure tags that levels 2, 3, and 4 produced across a batch and clusters them: counts per category, and counts per category per tool. The `escalate_reason` from level 6 adds more cluster labels for free.

**Ground truth.** None. It aggregates what the other levels already produced.

**Output.** A failure-distribution report. The worst category each run tells the generator which task type to produce more of, which closes the loop. Keep this at the behavior level (which categories fail, on which tools). Do not reach for mechanistic interpretability of the model's internals; it is far more expensive and not needed here.

### Level 6: escalate and route (model output plus reward)

**Purpose.** Let the model decide when to handle a request locally and when to escalate to a larger model, and reward that decision correctly.

**Check.** The model emits two extra fields: a `confidence` in [0, 1] and an `escalate_reason` from a small set (unknown tool, insufficient arguments, chain too deep, previous result anomaly). The evaluator scores the escalate decision with the six-tier reward table below.

**Ground truth.** The two escalate tiers (reward 0.8 and 0.3) require a **counterfactual label**: would the model have succeeded if it had not escalated. That label comes from shadow replay, running the same request through both the small model and the large model and comparing. Until shadow replay exists, escalation is masked, not scored.

**Metric.** The headline metric for the router is not a single accuracy number. It is a cost-quality curve: escalation rate on one axis, success rate on the other. A good router reaches the ceiling success rate at a low escalation rate (for example, 90 percent or better quality at a 20 to 30 percent escalation rate).

## The failure tag taxonomy

| Tag | Level | Class | Meaning |
|---|---|---|---|
| `malformed` | L1 | hard | Output is not a well-formed call |
| `wrong_tool` | L2 | hard | Called the wrong existing tool |
| `spurious_call` | L2 | hard | Called a tool when it should have abstained |
| `missing_call` | L2 | hard | Abstained when it should have called |
| `schema_invalid` | L3a | hard | Arguments violate the tool's schema |
| `goal_not_met` | L4 | hard | Executed but the final state is wrong |
| `wrong_value` | L3b | soft | Intermediate argument value mismatch |
| `didnt_use_prev` | L4 | soft | Did not consume a previous tool result |
| `env_error` | masking | n/a | Server 5xx, timeout, or 429; episode masked |

Hard tags cap the reward. Soft tags are diagnostic only: they feed error analysis but never cap a verified-successful outcome.

## The six-tier reward table

| Situation | Reward |
|---|---|
| Self-execution succeeds (verified outcome, or clean labeled answer) | 1.0 |
| 4xx-class failure, by type | 0.0 to 0.4 |
| Escalated, and would have failed locally | 0.8 |
| Escalated, but would have succeeded locally | 0.3 |
| Complete failure | 0.0 |
| Server 5xx, timeout, or 429 | masked, no gradient |

Reward resolution order in code:

1. Masked episode returns the mask sentinel.
2. Escalation returns 0.8 or 0.3 if a counterfactual label exists and escalation is enabled, otherwise masked.
3. A `malformed` tag returns 0.0.
4. A **verified** L4 outcome success returns 1.0 and overrides all soft tags. A "nothing to verify" pass does not count as a verified success, so it cannot mask a real failure.
5. Any remaining hard tag caps the reward at its band value (the minimum across hard tags present).
6. On stages 1 to 3 with no outcome check, blend the scored components that ran (excluding any marked not-applicable).

The per-failure-type reward values are your cost-quality knob. Tighten or loosen them per customer budget later.

## Curriculum stages

| Stage | Active checks | What it trains |
|---|---|---|
| 1 | L1 | Valid output structure |
| 2 | L1, L2 | Tool selection and abstention |
| 3 | L1, L2, L3a, L3b | Argument schema and values |
| 4 | L1, L2, L3a, L3b, L4 | Multi-turn outcomes |
| 6 | all of the above plus router reward | Escalation decisions |

Level 5 is a reporting pass that runs across any stage's batch. It is not a stage the model passes.

## Build phases

**P0: make stages 2 and 3 trainable, no execution needed.** Implement the parser. Freeze an initial tool catalog and load public datasets (xLAM, ToolACE) into the available-tools format. Decide where gold labels come from (synthetic answers you know, plus a large-model labeler for real traces). Add abstention negatives. Once this is done you can train tool selection and argument filling on public data with no real execution.

**P1: make stage 4 trainable.** Build the sandboxed execution harness that runs trajectories against real MCP servers and fills in responses and status codes. Build the server pool. Write the per-task verification scripts. This is the real build, and the verification scripts are the bottleneck.

**P2: turn on the router.** Implement shadow replay to produce counterfactual labels. Add the confidence and escalate-reason outputs to the model and the data that teaches them. Then enable the two escalate reward tiers.

**P3: reporting and integration.** Write the reinforcement-learning glue around the reward function (sample rollouts, drop masked samples, compute advantages, step the optimizer). Wire error analysis back into the data pipeline. Adopt the cost-quality curve as the headline metric and run it against a public benchmark for an external number.

## Two disciplines that hold throughout

**Prefer programmatic verification over a model judge.** A model used as a judge can be gamed by the model being trained. Use a deterministic check wherever one can be written. Reserve a model judge for the rare case where the only question is whether a final natural-language answer satisfied the user, and even then try to find a programmatic proxy first.

**Each task ships its own verification script and runs in a sandbox.** This is the MCPMark architecture. Copy it rather than inventing one. The verifier is the single source of truth for whether a multi-turn task succeeded.

## Current status

This specification describes the full target. The accompanying code implements the scoring and reward logic (all six levels' scoring, masking, the reward table, error analysis, the cost-quality curve) and marks four integration points as not implemented: the parser, the execution harness, the per-task verification scripts, and shadow replay. Those four are the work of P0 through P2.
