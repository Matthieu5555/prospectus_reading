"""Cost tracking: token usage and estimated USD per agent per stage.

CostTracker accumulates usage across all agent runs in a pipeline
execution. Thread-safe for concurrent agent runs.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field


# Approximate cost per 1M tokens (USD) — updated as pricing changes
_COST_PER_1M_INPUT: dict[str, float] = {
    "gpt-4o": 2.50,
    "gpt-4o-mini": 0.15,
    "o3": 10.00,
    "o3-mini": 1.10,
}
_COST_PER_1M_OUTPUT: dict[str, float] = {
    "gpt-4o": 10.00,
    "gpt-4o-mini": 0.60,
    "o3": 40.00,
    "o3-mini": 4.40,
}

_DEFAULT_INPUT_COST = 5.00  # per 1M tokens
_DEFAULT_OUTPUT_COST = 15.00


@dataclass
class AgentUsage:
    """Accumulated usage for a single agent type."""
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


@dataclass
class CostTracker:
    """Accumulates token usage and cost across a pipeline run.

    Thread-safe — multiple agents can call add_usage concurrently.
    """
    _by_agent: dict[str, AgentUsage] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def add_usage(
        self,
        agent: str,
        prompt_tokens: int,
        completion_tokens: int,
        model: str = "",
    ) -> None:
        """Record token usage for an agent call.

        Args:
            agent: Agent name (e.g. "cartographer", "scout").
            prompt_tokens: Input tokens used.
            completion_tokens: Output tokens used.
            model: Model name for cost estimation.
        """
        input_rate = _COST_PER_1M_INPUT.get(model, _DEFAULT_INPUT_COST)
        output_rate = _COST_PER_1M_OUTPUT.get(model, _DEFAULT_OUTPUT_COST)
        cost = (
            prompt_tokens * input_rate / 1_000_000
            + completion_tokens * output_rate / 1_000_000
        )

        with self._lock:
            if agent not in self._by_agent:
                self._by_agent[agent] = AgentUsage()
            usage = self._by_agent[agent]
            usage.calls += 1
            usage.prompt_tokens += prompt_tokens
            usage.completion_tokens += completion_tokens
            usage.cost_usd += cost

    def get_summary(self) -> dict:
        """Get a summary of all usage.

        Returns:
            Dict with total_calls, total_tokens, prompt_tokens,
            completion_tokens, total_cost_usd, and by_agent breakdown.
        """
        with self._lock:
            total_calls = sum(u.calls for u in self._by_agent.values())
            prompt = sum(u.prompt_tokens for u in self._by_agent.values())
            completion = sum(u.completion_tokens for u in self._by_agent.values())
            total_cost = sum(u.cost_usd for u in self._by_agent.values())
            return {
                "total_calls": total_calls,
                "total_tokens": prompt + completion,
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_cost_usd": round(total_cost, 4),
                "by_agent": {
                    name: {
                        "calls": u.calls,
                        "prompt_tokens": u.prompt_tokens,
                        "completion_tokens": u.completion_tokens,
                        "cost_usd": round(u.cost_usd, 4),
                    }
                    for name, u in self._by_agent.items()
                },
            }
