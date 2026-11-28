
"""Step 6: append every request to a JSON-lines log file.
personal data (email addresses, phone numbers) is masked before it is
written, so the log file never stores it."""



import os
import json
import re
from datetime import datetime, timezone
from src.config import LOG_FILE

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
PHONE = re.compile(r"\+?\d[\d\s().-]{8,}\d")      # 10 or more digits with spaces / dashes / brackets


def redact(text: str) -> str:
    """Replace e-mail addresses and phone numbers with placeholders."""
    text = EMAIL.sub("[EMAIL]", text)
    return PHONE.sub("[PHONE]", text)
 
def log_event(query: str, answer: str, blocked: bool, chunks_used: int = 0, latency_ms: float = None,warnings: list = None):
    """Logs every request as a JSON line (a simple form of observability)."""
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "query": redact(query),
        "answer_preview": answer[:150],
        "blocked_by_guardrail": blocked,
        "chunks_used": chunks_used,
        "latency_ms": latency_ms,
        "warnings": warnings or [],
    }
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")
 