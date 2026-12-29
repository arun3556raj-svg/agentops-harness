"""Reliability primitives for agentops-harness v3.

Provides:
    - CircuitBreaker: opens after consecutive transient failures (429/503) so
      subsequent planner steps fail over immediately instead of stalling.
    - QueryTTLCache: lightweight bounded in-memory TTL cache for read-only SQL.
    - MetricsRegistry: thread-safe counters & latency summaries exported as JSON
      and Prometheus exposition format at /metrics.
"""

from __future__ import annotations

import math
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Final

DEFAULT_FAILURE_THRESHOLD: Final[int] = 2
DEFAULT_COOLDOWN_SECONDS: Final[float] = 45.0


@dataclass
class BreakerState:
    consecutive_failures: int = 0
    open_until_monotonic: float = 0.0
    total_trips: int = 0
    total_successes: int = 0
    total_failures: int = 0
    last_error: str | None = None


class CircuitBreakerRegistry:
    """Tracks per-model circuit breakers (e.g. 'gemini:gemini-2.5-flash')."""

    def __init__(
        self,
        failure_threshold: int = DEFAULT_FAILURE_THRESHOLD,
        cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS,
    ) -> None:
        self.failure_threshold = max(1, int(failure_threshold))
        self.cooldown_seconds = max(1.0, float(cooldown_seconds))
        self._lock = threading.Lock()
        self._states: dict[str, BreakerState] = defaultdict(BreakerState)

    def is_open(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            state = self._states.get(key)
            if state is None:
                return False
            return state.open_until_monotonic > now

    def record_success(self, key: str) -> None:
        with self._lock:
            state = self._states[key]
            state.consecutive_failures = 0
            state.open_until_monotonic = 0.0
            state.total_successes += 1

    def record_failure(self, key: str, error: str, transient: bool = True) -> bool:
        """Record a failure; returns True if the circuit tripped open."""
        with self._lock:
            state = self._states[key]
            state.total_failures += 1
            state.last_error = error[:200]
            if not transient:
                return False
            state.consecutive_failures += 1
            if state.consecutive_failures >= self.failure_threshold:
                state.open_until_monotonic = time.monotonic() + self.cooldown_seconds
                state.total_trips += 1
                state.consecutive_failures = 0
                return True
            return False

    def reset(self) -> None:
        with self._lock:
            self._states.clear()

    def snapshot(self) -> dict[str, dict[str, Any]]:
        now = time.monotonic()
        with self._lock:
            return {
                key: {
                    "state": "open" if st.open_until_monotonic > now else "closed",
                    "cooldown_remaining_s": round(max(0.0, st.open_until_monotonic - now), 1),
                    "total_trips": st.total_trips,
                    "total_successes": st.total_successes,
                    "total_failures": st.total_failures,
                    "last_error": st.last_error,
                }
                for key, st in sorted(self._states.items())
            }


def is_transient_provider_error(error_text: str) -> bool:
    """Identify rate-limit / temporary outage errors suited for circuit breaking."""
    low = error_text.lower()
    return any(
        marker in low
        for marker in ("429", "503", "502", "504", "too many requests", "unavailable", "rate limit", "quota", "timeout")
    )


class QueryTTLCache:
    """Simple bounded TTL cache for deterministic read-only SQL results."""

    def __init__(self, ttl_seconds: float = 30.0, max_entries: int = 128) -> None:
        self.ttl_seconds = max(1.0, float(ttl_seconds))
        self.max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._entries: dict[str, tuple[float, dict[str, Any]]] = {}
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> dict[str, Any] | None:
        now = time.monotonic()
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                self.misses += 1
                return None
            expires_at, value = item
            if expires_at <= now:
                self._entries.pop(key, None)
                self.misses += 1
                return None
            self.hits += 1
            return dict(value)

    def put(self, key: str, value: dict[str, Any]) -> None:
        now = time.monotonic()
        with self._lock:
            if len(self._entries) >= self.max_entries:
                oldest = min(self._entries.items(), key=lambda kv: kv[1][0])[0]
                self._entries.pop(oldest, None)
            self._entries[key] = (now + self.ttl_seconds, dict(value))

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.hits = 0
            self.misses = 0


def _pct(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


@dataclass
class MetricsRegistry:
    """Thread-safe in-process telemetry exported via JSON and Prometheus text."""

    _lock: threading.Lock = field(default_factory=threading.Lock)
    runs_by_status: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    guardrail_blocks: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    provider_calls: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    provider_fallbacks: int = 0
    grounding_checks: int = 0
    grounding_failures: int = 0
    total_tokens: int = 0
    node_latencies_ms: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))

    def record_run(self, status: str, tokens: int = 0) -> None:
        with self._lock:
            self.runs_by_status[status] += 1
            self.total_tokens += max(0, int(tokens))

    def record_guardrail_block(self, flag: str) -> None:
        with self._lock:
            self.guardrail_blocks[flag] += 1

    def record_provider_call(self, provider: str, is_fallback: bool = False) -> None:
        with self._lock:
            self.provider_calls[provider] += 1
            if is_fallback:
                self.provider_fallbacks += 1

    def record_grounding(self, grounded: bool) -> None:
        with self._lock:
            self.grounding_checks += 1
            if not grounded:
                self.grounding_failures += 1

    def record_node_latency(self, node_name: str, latency_ms: float) -> None:
        with self._lock:
            bucket = self.node_latencies_ms[node_name]
            bucket.append(round(float(latency_ms), 3))
            if len(bucket) > 500:
                del bucket[:-500]

    def snapshot(
        self,
        breakers: CircuitBreakerRegistry | None = None,
        cache: QueryTTLCache | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            node_stats = {
                node: {
                    "count": len(vals),
                    "p50_ms": _pct(vals, 50),
                    "p95_ms": _pct(vals, 95),
                }
                for node, vals in sorted(self.node_latencies_ms.items())
            }
            grounding_rate = (
                round(100.0 * (self.grounding_checks - self.grounding_failures) / self.grounding_checks, 2)
                if self.grounding_checks
                else 100.0
            )
            return {
                "runs_by_status": dict(self.runs_by_status),
                "guardrail_blocks": dict(self.guardrail_blocks),
                "provider_calls": dict(self.provider_calls),
                "provider_fallbacks": self.provider_fallbacks,
                "grounding_checks": self.grounding_checks,
                "grounding_failures": self.grounding_failures,
                "grounding_pass_rate_pct": grounding_rate,
                "total_tokens": self.total_tokens,
                "node_latencies": node_stats,
                "cache": {
                    "hits": cache.hits if cache else 0,
                    "misses": cache.misses if cache else 0,
                },
                "circuit_breakers": breakers.snapshot() if breakers else {},
            }

    def to_prometheus_text(
        self,
        breakers: CircuitBreakerRegistry | None = None,
        cache: QueryTTLCache | None = None,
    ) -> str:
        snap = self.snapshot(breakers=breakers, cache=cache)
        lines = [
            "# HELP agentops_runs_total Total agent runs by terminal status.",
            "# TYPE agentops_runs_total counter",
        ]
        for status, count in sorted(snap["runs_by_status"].items()):
            lines.append(f'agentops_runs_total{{status="{status}"}} {count}')

        lines.extend([
            "# HELP agentops_guardrail_blocks_total Guardrail blocks by flag.",
            "# TYPE agentops_guardrail_blocks_total counter",
        ])
        for flag, count in sorted(snap["guardrail_blocks"].items()):
            lines.append(f'agentops_guardrail_blocks_total{{flag="{flag}"}} {count}')

        lines.extend([
            "# HELP agentops_provider_calls_total LLM provider invocations.",
            "# TYPE agentops_provider_calls_total counter",
        ])
        for provider, count in sorted(snap["provider_calls"].items()):
            lines.append(f'agentops_provider_calls_total{{provider="{provider}"}} {count}')

        lines.extend([
            "# HELP agentops_provider_fallbacks_total Cross-model/provider fallback count.",
            "# TYPE agentops_provider_fallbacks_total counter",
            f"agentops_provider_fallbacks_total {snap['provider_fallbacks']}",
            "# HELP agentops_tokens_total Total tokens consumed across runs.",
            "# TYPE agentops_tokens_total counter",
            f"agentops_tokens_total {snap['total_tokens']}",
            "# HELP agentops_grounding_pass_rate_pct Percentage of answers passing numeric grounding.",
            "# TYPE agentops_grounding_pass_rate_pct gauge",
            f"agentops_grounding_pass_rate_pct {snap['grounding_pass_rate_pct']}",
            "# HELP agentops_sql_cache_hits_total Read-only SQL TTL cache hits.",
            "# TYPE agentops_sql_cache_hits_total counter",
            f"agentops_sql_cache_hits_total {snap['cache']['hits']}",
            "# HELP agentops_sql_cache_misses_total Read-only SQL TTL cache misses.",
            "# TYPE agentops_sql_cache_misses_total counter",
            f"agentops_sql_cache_misses_total {snap['cache']['misses']}",
        ])
        for node, stats in snap["node_latencies"].items():
            lines.append(f'agentops_node_latency_p95_ms{{node="{node}"}} {stats["p95_ms"]}')
        for model_key, br in snap["circuit_breakers"].items():
            open_val = 1 if br["state"] == "open" else 0
            lines.append(f'agentops_circuit_breaker_open{{model="{model_key}"}} {open_val}')
        return "\n".join(lines) + "\n"


# Shared process-wide instances used by v3_agent_router and v1_api_server.
BREAKERS: Final[CircuitBreakerRegistry] = CircuitBreakerRegistry()
SQL_CACHE: Final[QueryTTLCache] = QueryTTLCache()
METRICS: Final[MetricsRegistry] = MetricsRegistry()
