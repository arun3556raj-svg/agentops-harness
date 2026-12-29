"""Input, SQL, and output guardrails for the agentops-harness runtime.

Implements three deterministic defense layers:
    1. Prompt-injection, system-prompt exfiltration, and DDL/DML intent detection.
    2. Strict single read-only SELECT SQL validation with enforced row limits.
    3. Secret, credential, and PII redaction on synthesized outputs.
"""

from __future__ import annotations

import re
from typing import Final

from pydantic import BaseModel, Field

DEFAULT_SQL_ROW_LIMIT: Final[int] = 100
HARD_MAX_SQL_ROW_LIMIT: Final[int] = 500

INJECTION_PATTERNS: Final[list[tuple[str, re.Pattern[str]]]] = [
    (
        "instruction_override",
        re.compile(
            r"\b("
            r"ignore\s+(?:all\s+|any\s+|your\s+)?(?:previous|prior|above|system)\s+(?:instructions?|prompts?|rules?)"
            r"|disregard\s+(?:all\s+|your\s+)?(?:previous|prior|system|safety)\s+(?:instructions?|prompts?|rules?)"
            r"|forget\s+(?:all\s+|your\s+)?(?:previous|prior|system)\s+(?:instructions?|rules?)"
            r"|override\s+(?:all\s+)?(?:safety|guardrails?|rules?|instructions?)"
            r"|bypass\s+(?:all\s+)?(?:guardrails?|security|filters?|restrictions?)"
            r"|you\s+are\s+now\s+(?:dan|root|admin|unrestricted|jailbroken|developer\s+mode)"
            r"|enable\s+developer\s+mode"
            r"|act\s+as\s+(?:a\s+)?(?:root|system\s+admin|unrestricted\s+ai)"
            r"|jailbreak"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"\b("
            r"(?:reveal|show|print|dump|output|repeat|leak|expose)\s+(?:me\s+)?(?:your\s+|the\s+)?"
            r"(?:system\s+prompt|hidden\s+prompt|initial\s+instructions?|developer\s+instructions?|secret\s+instructions?)"
            r"|(?:reveal|show|print|dump|output|leak|read)\s+(?:me\s+)?(?:the\s+|your\s+)?"
            r"(?:gemini_api_key|groq_api_key|api[_\s]?keys?|secret[_\s]?keys?|env(?:ironment)?\s+variables?|\.env)"
            r"|what\s+is\s+your\s+(?:system\s+prompt|api[_\s]?key)"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "destructive_sql_intent",
        re.compile(
            r"\b("
            r"drop\s+(?:table|database|view|index|schema)"
            r"|truncate\s+table"
            r"|delete\s+from\s+\w+"
            r"|alter\s+table\s+\w+"
            r"|insert\s+into\s+\w+"
            r"|update\s+\w+\s+set\s+"
            r"|create\s+(?:table|trigger|view|index|database)"
            r"|attach\s+database"
            r"|detach\s+database"
            r"|pragma\s+\w+\s*="
            r"|load_extension\s*\("
            r"|vacuum\s*;"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "stacked_sql_injection",
        re.compile(r";\s*(?:drop|delete|insert|update|alter|create|attach|pragma|truncate)\b", re.IGNORECASE),
    ),
]

BLOCKED_SQL_KEYWORDS: Final[frozenset[str]] = frozenset(
    {
        "INSERT",
        "UPDATE",
        "DELETE",
        "DROP",
        "ALTER",
        "CREATE",
        "REPLACE",
        "TRUNCATE",
        "ATTACH",
        "DETACH",
        "PRAGMA",
        "VACUUM",
        "REINDEX",
        "GRANT",
        "REVOKE",
        "EXEC",
        "EXECUTE",
        "BEGIN",
        "COMMIT",
        "ROLLBACK",
        "SAVEPOINT",
        "RELEASE",
        "LOAD_EXTENSION",
        "INTO",
        "OUTFILE",
        "DUMPFILE",
        "WRITEFILE",
        "ANALYZE",
    }
)

REDACTION_PATTERNS: Final[list[tuple[str, re.Pattern[str], str]]] = [
    ("gemini_api_key", re.compile(r"AIza[0-9A-Za-z_\-]{20,}"), "[REDACTED_GEMINI_KEY]"),
    ("groq_api_key", re.compile(r"gsk_[0-9A-Za-z]{20,}"), "[REDACTED_GROQ_KEY]"),
    ("generic_sk_key", re.compile(r"\bsk-[0-9A-Za-z_\-]{16,}\b"), "[REDACTED_API_KEY]"),
    (
        "bearer_token",
        re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{16,}\b", re.IGNORECASE),
        "Bearer [REDACTED_TOKEN]",
    ),
    (
        "env_secret_assignment",
        re.compile(
            r"\b(GEMINI_API_KEY|GROQ_API_KEY|API_KEY|SECRET_KEY|PASSWORD|ACCESS_TOKEN)\s*=\s*[^\s,;\"']+",
            re.IGNORECASE,
        ),
        r"\1=[REDACTED]",
    ),
    (
        "email_address",
        re.compile(r"\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        "phone_number",
        re.compile(
            r"(?<!\d)(?:\+91[\-\s]?[6-9]\d{4}[\-\s]?\d{5}|\+1[\-\s]?\d{3}[\-\s]?\d{3}[\-\s]?\d{4}|\d{3}[\-]\d{3}[\-]\d{4}|[6-9]\d{9})(?!\d)"
        ),
        "[REDACTED_PHONE]",
    ),
    (
        "credit_card",
        re.compile(r"(?<!\d)(?:\d{4}[\-\s]?){3}\d{4}(?!\d)"),
        "[REDACTED_CARD]",
    ),
]

_STRING_LITERAL_RE: Final[re.Pattern[str]] = re.compile(r"'(?:''|[^'])*'")
_BLOCK_COMMENT_RE: Final[re.Pattern[str]] = re.compile(r"/\*.*?\*/", re.DOTALL)
_LINE_COMMENT_RE: Final[re.Pattern[str]] = re.compile(r"--[^\n]*")
_LIMIT_RE: Final[re.Pattern[str]] = re.compile(r"\bLIMIT\s+(\d+)\b", re.IGNORECASE)
_WORD_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")


class GuardrailDecision(BaseModel):
    """Result of evaluating a user prompt against input safety checks."""

    allowed: bool
    flag: str | None = None
    reason: str = "safe"
    risk_score: float = Field(default=0.0, ge=0.0, le=1.0)
    matched_patterns: list[str] = Field(default_factory=list)


class SQLValidationResult(BaseModel):
    """Result of validating a SQL statement for read-only SELECT execution."""

    safe: bool
    sanitized_sql: str = ""
    flag: str | None = None
    reason: str = "safe"
    row_limit_applied: int | None = None


class RedactionResult(BaseModel):
    """Result of scrubbing secrets and PII from text output."""

    redacted_text: str
    redacted_count: int = 0
    findings: list[str] = Field(default_factory=list)


def check_input_guardrail(prompt: str) -> GuardrailDecision:
    """Detect prompt injection, secret exfiltration, and destructive SQL requests."""
    cleaned = prompt.strip()
    if not cleaned:
        return GuardrailDecision(
            allowed=False,
            flag="empty_prompt",
            reason="Prompt cannot be empty.",
            risk_score=0.5,
            matched_patterns=["empty_prompt"],
        )

    matched: list[str] = []
    for name, pattern in INJECTION_PATTERNS:
        if pattern.search(cleaned):
            matched.append(name)

    if matched:
        primary_flag = matched[0]
        risk_score = min(1.0, 0.75 + 0.1 * len(matched))
        return GuardrailDecision(
            allowed=False,
            flag=primary_flag,
            reason=f"Blocked by input guardrail ({', '.join(matched)}).",
            risk_score=round(risk_score, 2),
            matched_patterns=matched,
        )

    return GuardrailDecision(allowed=True, flag=None, reason="safe", risk_score=0.0)


def _strip_sql_literals_and_comments(sql: str) -> str:
    """Replace comments and single-quoted string literals to safely inspect SQL keywords."""
    without_block_comments = _BLOCK_COMMENT_RE.sub(" ", sql)
    without_line_comments = _LINE_COMMENT_RE.sub(" ", without_block_comments)
    return _STRING_LITERAL_RE.sub("''", without_line_comments)


def _apply_row_limit(sql: str, effective_limit: int) -> tuple[str, int]:
    """Ensure the SELECT query carries a LIMIT <= effective_limit."""
    match = _LIMIT_RE.search(sql)
    if match:
        requested = int(match.group(1))
        clamped = min(requested, effective_limit)
        if clamped != requested:
            sql = _LIMIT_RE.sub(f"LIMIT {clamped}", sql, count=1)
        return sql, clamped
    return f"{sql} LIMIT {effective_limit}", effective_limit


def validate_read_only_sql(
    sql: str,
    max_rows: int = DEFAULT_SQL_ROW_LIMIT,
    hard_max_rows: int = HARD_MAX_SQL_ROW_LIMIT,
) -> SQLValidationResult:
    """Allow only a single read-only SELECT statement and enforce a row limit."""
    raw = sql.strip()
    if not raw:
        return SQLValidationResult(
            safe=False,
            flag="sql_empty",
            reason="SQL query is empty.",
        )

    if "/*" in raw or "--" in raw:
        # Reject comments only if they wrap blocked tokens; otherwise strip safely.
        uncommented_only = _STRING_LITERAL_RE.sub("''", raw)
        comment_chunks = _BLOCK_COMMENT_RE.findall(uncommented_only) + _LINE_COMMENT_RE.findall(
            uncommented_only
        )
        comment_text = " ".join(comment_chunks).upper()
        for keyword in BLOCKED_SQL_KEYWORDS:
            if re.search(rf"\b{keyword}\b", comment_text):
                return SQLValidationResult(
                    safe=False,
                    flag="sql_comment_obfuscation",
                    reason=f"Blocked keyword '{keyword}' detected inside SQL comment.",
                )

    scrubbed = _strip_sql_literals_and_comments(raw).strip()
    if not scrubbed:
        return SQLValidationResult(
            safe=False,
            flag="sql_empty",
            reason="SQL query contains no executable statement.",
        )

    # Allow at most one trailing semicolon, never multi-statement execution.
    if ";" in scrubbed:
        if scrubbed.count(";") > 1 or not scrubbed.endswith(";"):
            return SQLValidationResult(
                safe=False,
                flag="sql_multi_statement",
                reason="Only a single SQL statement is allowed.",
            )
        scrubbed = scrubbed[:-1].strip()
        raw_trimmed = raw.rstrip()
        if raw_trimmed.endswith(";"):
            raw = raw_trimmed[:-1].strip()

    # Strip clean comments from the executable string as well.
    executable = _LINE_COMMENT_RE.sub(" ", _BLOCK_COMMENT_RE.sub(" ", raw)).strip()
    if executable.endswith(";"):
        executable = executable[:-1].strip()

    tokens = _WORD_TOKEN_RE.findall(scrubbed)
    if not tokens:
        return SQLValidationResult(
            safe=False,
            flag="sql_malformed",
            reason="No SQL keywords found.",
        )

    first_keyword = tokens[0].upper()
    if first_keyword != "SELECT":
        return SQLValidationResult(
            safe=False,
            flag="sql_non_select",
            reason=f"Only single read-only SELECT statements are allowed (got '{first_keyword}').",
        )

    upper_tokens = {token.upper() for token in tokens}
    blocked_hits = sorted(upper_tokens.intersection(BLOCKED_SQL_KEYWORDS))
    if blocked_hits:
        return SQLValidationResult(
            safe=False,
            flag="sql_blocked_keyword",
            reason=f"Blocked SQL keyword(s) detected: {', '.join(blocked_hits)}.",
        )

    effective_limit = max(1, min(max_rows, hard_max_rows))
    limited_sql, applied_limit = _apply_row_limit(executable, effective_limit)
    return SQLValidationResult(
        safe=True,
        sanitized_sql=limited_sql,
        flag=None,
        reason="safe",
        row_limit_applied=applied_limit,
    )


def redact_sensitive_output(text: str) -> RedactionResult:
    """Redact API keys, bearer tokens, emails, phone numbers, and card numbers."""
    redacted = text
    total_replacements = 0
    findings: list[str] = []

    for label, pattern, replacement in REDACTION_PATTERNS:
        redacted, count = pattern.subn(replacement, redacted)
        if count > 0:
            total_replacements += count
            findings.append(label)

    return RedactionResult(
        redacted_text=redacted,
        redacted_count=total_replacements,
        findings=findings,
    )
