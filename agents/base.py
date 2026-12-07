"""Shared contract for every agent, plus the trace log used as report evidence."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class AgentResult:
    agent: str
    output: dict[str, Any]
    confidence: float | None = None
    notes: list[str] = field(default_factory=list)
    elapsed_ms: float = 0.0


@dataclass
class Context:
    """Passed along the chain. Each agent reads earlier results and adds its own."""
    user_id: str
    request: str
    goals: list[dict[str, Any]] = field(default_factory=list)
    limits: dict[str, float] = field(default_factory=dict)
    results: dict[str, AgentResult] = field(default_factory=dict)
    trace: list[dict[str, Any]] = field(default_factory=list)


class Agent(Protocol):
    name: str

    def run(self, ctx: Context, payload: dict[str, Any]) -> AgentResult: ...


def run_logged(agent: Agent, ctx: Context, payload: dict[str, Any]) -> AgentResult:
    """Run an agent and record input/output summary for the step-by-step evidence."""
    start = time.perf_counter()
    result = agent.run(ctx, payload)
    result.elapsed_ms = (time.perf_counter() - start) * 1000
    ctx.results[agent.name] = result
    ctx.trace.append(
        {
            "agent": agent.name,
            "input_keys": list(payload.keys()),
            "output": result.output,
            "confidence": result.confidence,
            "elapsed_ms": round(result.elapsed_ms, 1),
        }
    )
    return result
