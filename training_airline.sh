#!/usr/bin/env bash
# =============================================================================
# Fireworks RFT on tau2-bench AIRLINE — training launcher (airline twin of
# training_run.sh). GUARDED: by default it only prints/validates. Pass --go to
# actually launch the (paid) RFT job.
#
#   bash FIREWORKS_TRAINING/training_airline.sh            # dry-run: checks + prints command
#   bash FIREWORKS_TRAINING/training_airline.sh --localtest # also runs `ep local-test`
#   bash FIREWORKS_TRAINING/training_airline.sh --go        # actually launch the RFT job
#
# Per repo convention, Claude does NOT run this — you do.
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."   # repo root

# ----------------------------- configuration --------------------------------
ACCOUNT="${ACCOUNT:-accounts/dheerajmpaicmu-4f4056}"                  # your account
BASE_MODEL="${BASE_MODEL:-accounts/fireworks/models/qwen3p6-27b}"     # the frozen base
OUTPUT_MODEL="${OUTPUT_MODEL:-qwen3p6-27b-airline-rft-v1}"            # name of the LoRA output
DATASET="${DATASET:-FIREWORKS_TRAINING/data/airline_easy.jsonl}"
EVALUATOR="${EVALUATOR:-FIREWORKS_TRAINING/test_airline.py}"         # holds @evaluation_test
WANDB_PROJECT="${WANDB_PROJECT:-tau2-airline-rft}"

# --- knobs (mirror banking) ---
MAX_TOKENS="${MAX_TOKENS:-4096}"     # tight cap per response; small models ramble
N_ROLLOUTS="${N:-16}"                # group size: P(>=1 success | p=0.1) ~ 81% at 16
RL_LOSS="${RL_LOSS:-dapo}"           # dapo drops all-zero AND all-one groups
TEMPERATURE="${TEMPERATURE:-0.8}"    # exploration -> in-group variance -> gradient
EPOCHS="${EPOCHS:-1}"                # smoke run: prove the loop moves
LORA_RANK="${LORA_RANK:-8}"

# ----------------------------- preflight ------------------------------------
echo "== preflight =="
command -v eval-protocol >/dev/null || { echo "ERROR: eval-protocol not installed (pip install eval-protocol)"; exit 1; }
[ -n "${FIREWORKS_API_KEY:-}" ] || { echo "ERROR: FIREWORKS_API_KEY not set"; exit 1; }
[ -f "$DATASET" ] || { echo "ERROR: dataset $DATASET missing"; exit 1; }
case "$BASE_MODEL" in
  *REPLACE_ME*) echo "ERROR: BASE_MODEL still a placeholder."; exit 1;;
esac
[ -f "$EVALUATOR" ] || { echo "WARN: evaluator $EVALUATOR not found"; }
echo "  eval-protocol: $(eval-protocol --version 2>/dev/null || echo '?')"
echo "  rows in dataset: $(wc -l < "$DATASET")"
if [ "${USE_LEANMCP_GATEWAY:-0}" = "1" ]; then
  [ -n "${LEANMCP_API_KEY:-}" ] || echo "  WARN: USE_LEANMCP_GATEWAY=1 but LEANMCP_API_KEY not set"
  echo "  local-eval inference: LeanMCP gateway (https://aigateway.leanmcp.com/v1/fireworks) -> Fireworks"
else
  echo "  local-eval inference: Fireworks direct"
fi
echo

# ----------------------------- the command ----------------------------------
RFT_CMD=(eval-protocol create rft
  --base-model "$BASE_MODEL"
  --output-model "$OUTPUT_MODEL"
  --n "$N_ROLLOUTS"
  --rl-loss-method "$RL_LOSS"
  --temperature "$TEMPERATURE"
  --max-tokens "$MAX_TOKENS"
  --epochs "$EPOCHS"
  --lora-rank "$LORA_RANK"
  --wandb-project "$WANDB_PROJECT"
)

echo "== RFT command =="
printf '  %q ' "${RFT_CMD[@]}"; echo; echo

# ----------------------------- modes ----------------------------------------
case "${1:-}" in
  --localtest)
    echo "== ep local-test (offline eval, no training) — inference direct to Fireworks =="
    export USE_LEANMCP_GATEWAY="${USE_LEANMCP_GATEWAY:-0}"
    EP_BIN="eval-protocol"
    [ -x ".venv/bin/eval-protocol" ] && EP_BIN=".venv/bin/eval-protocol"
    # Force the venv onto the front of PATH so the spawned MCP server uses the same
    # interpreter that has tau2 + every dep installed.
    [ -d ".venv/bin" ] && export PATH="$PWD/.venv/bin:$PATH"
    echo "   using: $EP_BIN  (PATH python: $(command -v python))"
    "$EP_BIN" local-test --yes --entry "${EVALUATOR}::test_airline" --ignore-docker
    ;;
  --go)
    echo "== LAUNCHING RFT (this is a paid job) =="
    echo "NOTE: the trainee policy's rollouts run INSIDE Fireworks and are NOT routed"
    echo "      through the LeanMCP gateway (no client api_base to hijack during RFT)."
    "${RFT_CMD[@]}"
    echo
    echo "Track it:  eval-protocol list   (or W&B project '$WANDB_PROJECT')"
    echo "Deploy:    firectl deployment create --model $ACCOUNT/models/$OUTPUT_MODEL"
    ;;
  *)
    echo "Dry run only. Re-run with --localtest to validate the evaluator, or --go to launch."
    ;;
esac
