"""Tests for Phase 3 circuit breakers, TTL SQL cache, and Prometheus metrics."""

from __future__ import annotations

from src.v3_reliability import (
    CircuitBreakerRegistry,
    MetricsRegistry,
    QueryTTLCache,
    is_transient_provider_error,
)


def test_circuit_breaker_trips_and_resets() -> None:
    reg = CircuitBreakerRegistry(failure_threshold=2, cooldown_seconds=60.0)
    assert reg.is_open("gemini:gemini-2.5-flash") is False
    assert reg.record_failure("gemini:gemini-2.5-flash", "429 Too Many Requests", transient=True) is False
    assert reg.is_open("gemini:gemini-2.5-flash") is False
    assert reg.record_failure("gemini:gemini-2.5-flash", "503 UNAVAILABLE", transient=True) is True
    assert reg.is_open("gemini:gemini-2.5-flash") is True

    snap = reg.snapshot()
    assert snap["gemini:gemini-2.5-flash"]["state"] == "open"
    assert snap["gemini:gemini-2.5-flash"]["total_trips"] == 1

    reg.record_success("gemini:gemini-2.5-flash")
    assert reg.is_open("gemini:gemini-2.5-flash") is False


def test_transient_error_classifier() -> None:
    assert is_transient_provider_error("HTTP 429 Too Many Requests") is True
    assert is_transient_provider_error("503 Service Unavailable") is True
    assert is_transient_provider_error("Invalid JSON syntax") is False


def test_query_ttl_cache_hit_miss_and_eviction() -> None:
    cache = QueryTTLCache(ttl_seconds=30.0, max_entries=2)
    assert cache.get("q1") is None
    cache.put("q1", {"ok": True, "rows": [1]})
    assert cache.get("q1") == {"ok": True, "rows": [1]}
    cache.put("q2", {"ok": True, "rows": [2]})
    cache.put("q3", {"ok": True, "rows": [3]})
    assert cache.hits == 1
    assert cache.misses == 1


def test_metrics_prometheus_export() -> None:
    m = MetricsRegistry()
    m.record_run("completed", 500)
    m.record_guardrail_block("obfuscated_base64")
    m.record_provider_call("gemini", is_fallback=False)
    m.record_provider_call("groq", is_fallback=True)
    m.record_grounding(True)
    m.record_node_latency("planner_router", 120.5)
    text = m.to_prometheus_text()
    assert 'agentops_runs_total{status="completed"} 1' in text
    assert 'agentops_guardrail_blocks_total{flag="obfuscated_base64"} 1' in text
    assert "agentops_provider_fallbacks_total 1" in text
    assert "agentops_grounding_pass_rate_pct 100.0" in text
