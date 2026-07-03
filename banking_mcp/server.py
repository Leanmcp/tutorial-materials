#!/usr/bin/env python3
"""Banking-only MCP-Gym server for tau2 `banking_knowledge`.

EP's MCPGymRolloutProcessor launches this as a subprocess:
    python FIREWORKS_TRAINING/banking_mcp/server.py --port <p> --domain banking_knowledge
It hosts our banking environment as an MCP server; the policy connects as an MCP
client and calls the banking tools. Mirrors EP's shipped airline server, but:
  * banking ONLY (no airline/retail/mock),
  * tools are AUTO-REGISTERED from env.get_tools() instead of hand-coded.

WHAT WORKS HERE (clears "Server failed to start"):
  - creates the real banking env per session,
  - registers every banking agent tool as an MCP tool,
  - each tool call executes against the env and returns the result (data plane).

WHAT IS STILL STUBBED (the reward integration — see OVERVIEW.md §4 / TRAINING_LOOP):
  - reward is 0.0 per step; full tau2 `reward_info` (action_checks + db_check vs the
    task's evaluation_criteria) is computed at episode end. That needs the per-task
    criteria injected per session — marked TODO[reward] below. Until then rollouts RUN
    but score 0 (good enough to prove the loop; not a real reward yet).
  - single-control: there is no live simulated user (EP MCP-Gym has none); the agent
    acts on the task prompt directly. Matches EP's airline pattern.
"""
import argparse
import inspect
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

REPO = Path(__file__).resolve().parents[2]

# EP launches this as `python server.py ...` using whatever `python` is on PATH
# (often conda-base, which lacks tau2's deps). Re-exec under the repo .venv python
# so tau2 + all its dependencies are importable.
_VENV_PY = REPO / ".venv" / "bin" / "python"
if _VENV_PY.exists() and Path(sys.executable).resolve() != _VENV_PY.resolve():
    os.execv(str(_VENV_PY), [str(_VENV_PY), *sys.argv])

# Make `tau2` importable even if not pip-installed in the active env.
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from loguru import logger  # noqa: E402
from mcp.server.fastmcp import Context  # noqa: E402
from eval_protocol.mcp import EnvironmentAdapter, McpGym  # noqa: E402
from tau2.domains.banking_knowledge.environment import get_environment  # noqa: E402

# Loop guard (OVERVIEW §"Problem 1"): reuse the SINGLE source of truth in
# score_from_reward_info.should_early_stop so the server can terminate a rollout
# as soon as the agent repeats a tool call too many times. score_from_reward_info
# lives one dir up (FIREWORKS_TRAINING/), next to reward_functions/.
_FW_TRAINING = REPO / "FIREWORKS_TRAINING"
if str(_FW_TRAINING) not in sys.path:
    sys.path.insert(0, str(_FW_TRAINING))
from score_from_reward_info import should_early_stop  # noqa: E402

DOMAIN = "banking_knowledge"

# Default to DEBUG so the registered tools (name + description) are visible on startup.
# Override with BANKING_MCP_LOG_LEVEL=INFO (etc.) if it gets too chatty.
_LOG_LEVEL = os.environ.get("BANKING_MCP_LOG_LEVEL", "DEBUG").upper()
logger.remove()
logger.add(sys.stderr, level=_LOG_LEVEL)


def _ser(obj: Any) -> Any:
    """Best-effort JSON-serializable view of a tool result."""
    try:
        if hasattr(obj, "model_dump"):
            return obj.model_dump()
        if isinstance(obj, (str, int, float, bool, type(None))):
            return obj
        if isinstance(obj, dict):
            return {k: _ser(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_ser(v) for v in obj]
        return str(obj)
    except Exception:
        return str(obj)


class BankingAdapter(EnvironmentAdapter):
    """Bridges tau2's `banking_knowledge` Environment to EP's gym-style adapter."""

    def __init__(self) -> None:
        super().__init__(env_class=None, default_config={"domain": DOMAIN, "max_turns": 20})

    def create_environment(self, config: Optional[Dict[str, Any]] = None) -> Any:
        # TODO[reward]: pass the per-session task so reward_info can be computed at
        # episode end (get_environment(..., task=<Task>)). For now: no task -> reward 0.
        #
        # Use the pure-Python `bm25` retrieval variant, NOT the default `alltools`.
        # `alltools` includes a shell/grep tool whose agentic-shell sandbox requires
        # the `srt` + `rg` binaries to be installed on the host. The MCP server runs
        # inside the Fireworks training container during RFT, so we keep retrieval
        # self-contained (bm25 needs only `rank_bm25`, already installed).
        return get_environment(retrieval_variant="bm25")

    def create_environment_with_seed(self, config, seed=None):
        env = self.create_environment(config)
        obs, info = self.reset_environment(env, seed=seed)
        return env, obs, info

    def reset_environment(self, env, seed=None):
        # Include user tool names so the client can filter them from agent tools
        user_tool_names = [t.name for t in env.get_user_tools()]
        obs = {"domain": DOMAIN, "policy": env.get_policy(), "user_tool_names": user_tool_names}
        return obs, {}

    def step_environment(self, env, action):
        """Execute one banking tool call against the env. Returns
        (obs, reward, terminated, truncated, info).

        The 3rd value (terminated) is honored by EP's rollout loop
        (mcp/execution/manager.py: `if env_end: trajectory.terminated = True`),
        so we use it to wire the loop guard: track this session's (tool, args)
        history on the env object and end the rollout once any identical call has
        been repeated too many times (should_early_stop). This kills the
        300-message degenerate loops (OVERVIEW §"Problem 1") at the source."""
        name = action.get("action")
        params = action.get("parameters", {}) or {}
        # Per-session call history lives on the env (one env per session, reused
        # across steps). Used only by the repetition loop guard below.
        calls = getattr(env, "_ep_calls", None)
        if calls is None:
            calls = env._ep_calls = []
        calls.append((name, params))
        try:
            # Try agent tools first, then fall back to user tools.
            # User tools are registered on MCP alongside agent tools but live
            # in a separate toolkit on the environment.
            if env.tools and env.tools.has_tool(name):
                result = env.use_tool(name, **params)
            elif env.user_tools and env.user_tools.has_tool(name):
                result = env.use_user_tool(name, **params)
            else:
                raise ValueError(f"Unknown tool: {name}")
            obs = {"tool": name, "result": _ser(result)}
            info: Dict[str, Any] = {}
        except Exception as e:  # surface tool errors to the agent (data plane)
            obs = {"tool": name, "error": f"{type(e).__name__}: {e}"}
            info = {"error": str(e)}
        # Loop guard: terminate as soon as a tool call has repeated REP_FULL times.
        terminated = should_early_stop(calls)
        if terminated:
            logger.warning(
                f"⛔ early-stop: '{name}' loop detected after {len(calls)} calls"
            )
        # TODO[reward]: compute tau2 reward_info (action_checks/db_check) at termination.
        return obs, 0.0, terminated, False, info

    def get_default_config(self) -> Dict[str, Any]:
        return self.default_config


def _make_tool_handler(server: "BankingDomainMcp", tool: Any):
    """Synthesize an MCP tool handler with the tau2 tool's signature so FastMCP can
    generate a correct per-argument schema, then route the call through the session
    env step (same path EP's airline tools use)."""
    fields = tool.params.model_fields  # pydantic field name -> FieldInfo
    required_params = []   # no default — MUST come first in a Python signature
    optional_params = []   # have a default — MUST come after the required ones
    annotations: Dict[str, Any] = {}
    for fname, finfo in fields.items():
        ann = finfo.annotation if finfo.annotation is not None else Any
        annotations[fname] = ann
        if finfo.is_required():
            required_params.append(inspect.Parameter(
                fname, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=ann))
        else:
            optional_params.append(inspect.Parameter(
                fname, inspect.Parameter.POSITIONAL_OR_KEYWORD,
                default=finfo.default, annotation=ann))
    # EP tools receive the MCP Context to resolve the session; it has no default, so
    # it belongs with the required params (a no-default param can't follow a defaulted
    # one). Order is irrelevant — the handler binds by name and the model calls by kw.
    required_params.append(inspect.Parameter(
        "ctx", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=Context))
    annotations["ctx"] = Context
    sig_params = required_params + optional_params
    annotations["return"] = Dict[str, Any]

    def handler(*args, **kwargs):
        bound = handler.__signature__.bind(*args, **kwargs)
        bound.apply_defaults()
        call_args = dict(bound.arguments)
        ctx = call_args.pop("ctx")
        session_id = server._get_session_id(ctx)
        return server._execute_session_environment_step(
            session_id, {"action": tool.name, "parameters": call_args})

    handler.__signature__ = inspect.Signature(sig_params)
    handler.__annotations__ = annotations
    handler.__name__ = tool.name
    handler.__doc__ = (getattr(tool, "description", None) or tool.name)
    return handler


class BankingDomainMcp(McpGym):
    """Banking MCP-Gym server. Auto-registers every banking agent tool."""

    def __init__(self, seed: Optional[int] = None, **kwargs):
        self.adapter = BankingAdapter()
        super().__init__(DOMAIN, self.adapter, seed, **kwargs)

    def _register_tools(self):
        tools = self.env.get_tools()
        logger.debug(f"🏦 banking_knowledge: registering {len(tools)} agent tools")
        for i, tool in enumerate(tools, start=1):
            description = getattr(tool, "description", None) or tool.name
            self.mcp.add_tool(
                _make_tool_handler(self, tool),
                name=tool.name,
                description=description,
            )
            logger.debug(f"  [{i}/{len(tools)}] {tool.name}: {description}")
        logger.info(f"🏦 banking_knowledge: registered {len(tools)} agent tools")

        # Also register user tools so they can be executed via the same MCP step path.
        # The client filters these out of the agent's tool list using user_tool_names
        # from the reset observation.
        user_tools = self.env.get_user_tools()
        logger.debug(f"🏦 banking_knowledge: registering {len(user_tools)} user tools")
        for i, tool in enumerate(user_tools, start=1):
            description = getattr(tool, "description", None) or tool.name
            self.mcp.add_tool(
                _make_tool_handler(self, tool),
                name=tool.name,
                description=description,
            )
            logger.debug(f"  [{i}/{len(user_tools)}] {tool.name}: {description}")
        logger.info(f"🏦 banking_knowledge: registered {len(user_tools)} user tools")

    def format_observation(self, obs: Any, env: Any) -> Dict[str, Any]:
        return obs if isinstance(obs, dict) else {"observation": _ser(obs)}


def main():
    parser = argparse.ArgumentParser(description="Banking τ²-Bench MCP server")
    parser.add_argument("--domain", default=DOMAIN, help="ignored; banking only")
    parser.add_argument("--transport", choices=["streamable-http", "stdio"], default="streamable-http")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-workers", type=int, default=None)
    args = parser.parse_args()

    if args.transport == "streamable-http":
        os.environ["PORT"] = str(args.port)

    server = BankingDomainMcp(seed=args.seed, max_workers=args.max_workers)
    print(f"🏦 Starting banking_knowledge MCP server on port {args.port} (seed={args.seed})")
    server.run(transport=args.transport)


if __name__ == "__main__":
    main()
