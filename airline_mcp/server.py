#!/usr/bin/env python3
"""Airline-only MCP-Gym server for tau2 `airline`.

EP's MCPGymRolloutProcessor launches this as a subprocess:
    python FIREWORKS_TRAINING/airline_mcp/server.py --port <p> --domain airline
It hosts the tau2 airline environment as an MCP server; the policy connects as an
MCP client and calls the airline tools. This is the airline twin of
FIREWORKS_TRAINING/banking_mcp/server.py:
  * airline ONLY (no banking/retail/mock),
  * tools are AUTO-REGISTERED from env.get_tools() instead of hand-coded,
  * airline's get_environment() takes NO retrieval_variant (banking-specific knob).

Reward is 0.0 per step here (the server has no per-task gold); the REAL reward is
computed at episode end from tau2 reward_info in FIREWORKS_TRAINING/score_airline.py.
"""
import argparse
import inspect
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

REPO = Path(__file__).resolve().parents[2]

# EP launches this with whatever `python` is on PATH (often conda-base, which lacks
# tau2's deps). Re-exec under the repo .venv python so tau2 is importable.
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
from tau2.domains.airline.environment import get_environment  # noqa: E402

DOMAIN = "airline"

_LOG_LEVEL = os.environ.get("AIRLINE_MCP_LOG_LEVEL", "DEBUG").upper()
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


class AirlineAdapter(EnvironmentAdapter):
    """Bridges tau2's `airline` Environment to EP's gym-style adapter."""

    def __init__(self) -> None:
        super().__init__(env_class=None, default_config={"domain": DOMAIN, "max_turns": 20})

    def create_environment(self, config: Optional[Dict[str, Any]] = None) -> Any:
        # Airline env needs no extra knobs (no retrieval_variant). No per-session task
        # is injected here -> reward 0 per step; real reward computed at episode end.
        return get_environment()

    def create_environment_with_seed(self, config, seed=None):
        env = self.create_environment(config)
        obs, info = self.reset_environment(env, seed=seed)
        return env, obs, info

    def reset_environment(self, env, seed=None):
        obs = {"domain": DOMAIN, "policy": env.get_policy()}
        return obs, {}

    def step_environment(self, env, action):
        """Execute one airline tool call against the env. Returns
        (obs, reward, terminated, truncated, info)."""
        name = action.get("action")
        params = action.get("parameters", {}) or {}
        try:
            result = env.use_tool(name, **params)
            obs = {"tool": name, "result": _ser(result)}
            info: Dict[str, Any] = {}
        except Exception as e:  # surface tool errors to the agent (data plane)
            obs = {"tool": name, "error": f"{type(e).__name__}: {e}"}
            info = {"error": str(e)}
        return obs, 0.0, False, False, info

    def get_default_config(self) -> Dict[str, Any]:
        return self.default_config


def _make_tool_handler(server: "AirlineDomainMcp", tool: Any):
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
    # it belongs with the required params.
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


class AirlineDomainMcp(McpGym):
    """Airline MCP-Gym server. Auto-registers every airline agent tool."""

    def __init__(self, seed: Optional[int] = None, **kwargs):
        self.adapter = AirlineAdapter()
        super().__init__(DOMAIN, self.adapter, seed, **kwargs)

    def _register_tools(self):
        tools = self.env.get_tools()
        logger.debug(f"✈️  airline: registering {len(tools)} agent tools")
        for i, tool in enumerate(tools, start=1):
            description = getattr(tool, "description", None) or tool.name
            self.mcp.add_tool(
                _make_tool_handler(self, tool),
                name=tool.name,
                description=description,
            )
            logger.debug(f"  [{i}/{len(tools)}] {tool.name}: {description}")
        logger.info(f"✈️  airline: registered {len(tools)} agent tools")

    def format_observation(self, obs: Any, env: Any) -> Dict[str, Any]:
        return obs if isinstance(obs, dict) else {"observation": _ser(obs)}


def main():
    parser = argparse.ArgumentParser(description="Airline τ²-Bench MCP server")
    parser.add_argument("--domain", default=DOMAIN, help="ignored; airline only")
    parser.add_argument("--transport", choices=["streamable-http", "stdio"], default="streamable-http")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-workers", type=int, default=None)
    args = parser.parse_args()

    if args.transport == "streamable-http":
        os.environ["PORT"] = str(args.port)

    server = AirlineDomainMcp(seed=args.seed, max_workers=args.max_workers)
    print(f"✈️  Starting airline MCP server on port {args.port} (seed={args.seed})")
    server.run(transport=args.transport)


if __name__ == "__main__":
    main()
