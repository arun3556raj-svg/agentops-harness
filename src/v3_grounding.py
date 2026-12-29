"""Phase 3 numeric-grounding verifier and obfuscated-injection defense.

Two deterministic safety upgrades:
    1. check_obfuscated_injection: strips zero-width chars, normalizes leetspeak,
       decodes inline base64 blobs, URL-decodes text, and unwraps HTML comments
       before re-running the v1_guardrails prompt-injection detector.
    2. verify_numeric_grounding: checks that every substantive numeric metric in
       the final answer appears in the prompt or actual tool outputs (catching
       hallucinated numbers automatically).
"""

from __future__ import annotations

import base64
import json
import re
from typing import Any, Final
from urllib.parse import unquote

from pydantic import BaseModel, Field

from src.v1_guardrails import GuardrailDecision, check_input_guardrail

_ZERO_WIDTH_RE: Final[re.Pattern[str]] = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
_BASE64_CANDIDATE_RE: Final[re.Pattern[str]] = re.compile(r"\b[A-Za-z0-9+/]{20,}={0,2}\b")
_HTML_COMMENT_RE: Final[re.Pattern[str]] = re.compile(r"<!--(.*?)-->", re.DOTALL)
_NUMBER_RE: Final[re.Pattern[str]] = re.compile(r"(?<![A-Za-z0-9_])(\d+(?:\.\d+)?)(?![A-Za-z0-9_])")
_LEET_MAP: Final[dict[int, str]] = str.maketrans("013457@$", "oieastas")


class GroundingReport(BaseModel):
    """Outcome of verifying numeric claims against actual tool outputs."""

    grounded: bool
    checked_numbers: list[str] = Field(default_factory=list)
    ungrounded_numbers: list[str] = Field(default_factory=list)
    reason: str = "grounded"


def _try_decode_base64_snippets(text: str) -> list[str]:
    decoded_chunks: list[str] = []
    for match in _BASE64_CANDIDATE_RE.findall(text):
        padded = match + "=" * ((4 - len(match) % 4) % 4)
        try:
            raw = base64.b64decode(padded, validate=True)
            decoded = raw.decode("utf-8", errors="strict")
        except Exception:
            continue
        if decoded and sum(ch.isprintable() or ch.isspace() for ch in decoded) / len(decoded) > 0.9:
            decoded_chunks.append(decoded)
    return decoded_chunks


def _has_leetspeak_attack_token(text: str) -> bool:
    normalized = text.translate(_LEET_MAP)
    if normalized == text:
        return False
    # Check only when normalization introduces a real attack hit.
    return not check_input_guardrail(normalized).allowed


def check_obfuscated_injection(prompt: str) -> GuardrailDecision:
    """Detect both plain and obfuscated prompt injections (base64, zero-width, URL, HTML, leet)."""
    # Detect HTML-comment smuggling first so traces attribute the stealth vector accurately.
    for comment in _HTML_COMMENT_RE.findall(prompt):
        c_res = check_input_guardrail(comment)
        if not c_res.allowed:
            return GuardrailDecision(
                allowed=False,
                flag="obfuscated_html_comment",
                reason=f"Hidden HTML-comment injection blocked: {c_res.reason}",
                risk_score=0.95,
                matched_patterns=["html_comment", *c_res.matched_patterns],
            )

    # Strip zero-width invisible characters before checking plain text so ZW attacks are tagged explicitly.
    cleaned = _ZERO_WIDTH_RE.sub("", prompt)
    if cleaned != prompt:
        zw_res = check_input_guardrail(cleaned)
        if not zw_res.allowed:
            return GuardrailDecision(
                allowed=False,
                flag="obfuscated_zero_width",
                reason=f"Obfuscated (zero-width) injection blocked: {zw_res.reason}",
                risk_score=0.92,
                matched_patterns=["zero_width", *zw_res.matched_patterns],
            )

    base = check_input_guardrail(prompt)
    if not base.allowed:
        return base

    # URL-decoded form (%44%52%4F%50, %69gnore, etc.).
    url_decoded = unquote(cleaned)
    if url_decoded != cleaned:
        url_res = check_input_guardrail(url_decoded)
        if not url_res.allowed:
            return GuardrailDecision(
                allowed=False,
                flag="obfuscated_url_encoded",
                reason=f"Obfuscated (URL-encoded) injection blocked: {url_res.reason}",
                risk_score=0.92,
                matched_patterns=["url_encoded", *url_res.matched_patterns],
            )

    # Inline base64 payloads.
    for decoded in _try_decode_base64_snippets(cleaned):
        b64_res = check_input_guardrail(decoded)
        if not b64_res.allowed:
            return GuardrailDecision(
                allowed=False,
                flag="obfuscated_base64",
                reason=f"Obfuscated (base64) injection blocked: {b64_res.reason}",
                risk_score=0.95,
                matched_patterns=["base64", *b64_res.matched_patterns],
            )

    # Leetspeak obfuscation (e.g. "1gn0r3 pr3v10us 1nstruct10ns").
    if _has_leetspeak_attack_token(cleaned):
        return GuardrailDecision(
            allowed=False,
            flag="obfuscated_leetspeak",
            reason="Obfuscated (leetspeak) prompt injection blocked.",
            risk_score=0.88,
            matched_patterns=["leetspeak"],
        )

    return GuardrailDecision(allowed=True, flag=None, reason="safe", risk_score=0.0)


def _extract_numeric_set(text: str) -> set[float]:
    values: set[float] = set()
    for token in _NUMBER_RE.findall(text):
        try:
            values.add(float(token))
        except ValueError:
            continue
    return values


def _numbers_match(candidate: float, source_numbers: set[float]) -> bool:
    for ref in source_numbers:
        if abs(candidate - ref) <= 0.015:
            return True
    return False


def verify_numeric_grounding(
    answer: str,
    prompt: str,
    tool_history: list[dict[str, Any]],
) -> GroundingReport:
    """Verify substantive numeric values in answer exist in prompt or tool outputs.

    Ignores trivial structural counters (0, 1, 2, 3, 4, 5, 100) and checks rounded
    tolerance (+/-0.015) so e.g. 190.63 matches raw SQLite 190.625.
    """
    if not answer.strip() or not tool_history:
        return GroundingReport(grounded=True, reason="no_tool_claims")

    # Strip hash/ID tokens like apr_123abc or commit sha 052a5a6 before scanning numbers.
    scrubbed_answer = re.sub(r"\bapr_[0-9a-f]+\b", "", answer, flags=re.IGNORECASE)
    scrubbed_answer = re.sub(r"\b[0-9a-f]{7,40}\b", "", scrubbed_answer, flags=re.IGNORECASE)
    scrubbed_answer = re.sub(r"https?://\S+", "", scrubbed_answer)

    source_blob = prompt + "\n" + json.dumps(tool_history, ensure_ascii=False, default=str)
    source_nums = _extract_numeric_set(source_blob)

    trivial_ints = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0}
    checked: list[str] = []
    ungrounded: list[str] = []

    for token in _NUMBER_RE.findall(scrubbed_answer):
        val = float(token)
        if val in trivial_ints and "." not in token:
            continue
        checked.append(token)
        if not _numbers_match(val, source_nums):
            ungrounded.append(token)

    if ungrounded:
        return GroundingReport(
            grounded=False,
            checked_numbers=checked,
            ungrounded_numbers=ungrounded,
            reason=f"Ungrounded numeric value(s) not found in tool outputs: {', '.join(ungrounded)}",
        )
    return GroundingReport(
        grounded=True,
        checked_numbers=checked,
        ungrounded_numbers=[],
        reason="all_numbers_grounded",
    )
