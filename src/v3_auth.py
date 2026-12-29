"""Optional token-based protection for approval write endpoints.

When APPROVAL_TOKEN is set in .env (recommended for public Render deployments),
every POST to /api/approvals/*/approve or /deny must supply a matching token via
`Authorization: Bearer <token>` or `X-Approval-Token: <token>`.
When unset in local development, endpoints stay open for smooth offline testing.
"""

from __future__ import annotations

import hmac
import os

from fastapi import HTTPException, Request


def is_approval_auth_enabled() -> bool:
    configured = os.getenv("APPROVAL_TOKEN", "").strip()
    return bool(configured) and configured != "your_approval_token_here"


def verify_approval_token(request: Request) -> None:
    """Validate approval token when APPROVAL_TOKEN is configured; no-op otherwise."""
    expected = os.getenv("APPROVAL_TOKEN", "").strip()
    if not expected or expected == "your_approval_token_here":
        return

    header_token = request.headers.get("X-Approval-Token", "").strip()
    if not header_token:
        auth_header = request.headers.get("Authorization", "").strip()
        if auth_header.lower().startswith("bearer "):
            header_token = auth_header[7:].strip()

    if not header_token or not hmac.compare_digest(header_token, expected):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing APPROVAL_TOKEN. Provide X-Approval-Token or Bearer token.",
        )
