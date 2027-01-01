"""API keys: where they come from, and how they are kept out of everything else.

Lookup order for a key named e.g. OPENAI_API_KEY:

    1. the environment variable OPENAI_API_KEY
    2. a file named by OPENAI_API_KEY_FILE (Docker/Kubernetes secrets style)
    3. /run/secrets/openai_api_key (the default Docker secrets mount)
    4. a .env file in the working directory (only if load_dotenv() was called;
       the CLI calls it once at start-up and never overrides real env vars)

Rules this module enforces:

* A key is never written to SQLite, reports, JSON or traces. Every value that
  get_key() returns is registered, and redact() replaces it (and anything that
  looks like a bearer token or a well-known key format) with '[REDACTED]'.
* Provider error messages go through redact() before they are raised.
* Nothing here prints or logs a key. describe() shows only where a key came from
  and its last 4 characters, for `pgauge keys`.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

SECRETS_DIR = Path(os.environ.get("PG_SECRETS_DIR", "/run/secrets"))

# Values handed out by get_key(); redact() scrubs every one of them.
_KNOWN: set[str] = set()

# Well-known key shapes, scrubbed even if they never passed through get_key().
_PATTERNS = [
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{8,}"),          # Anthropic
    re.compile(r"sk-[A-Za-z0-9_\-]{16,}"),              # OpenAI (incl. sk-proj-...)
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),              # Google API keys
    re.compile(r"hf_[A-Za-z0-9]{20,}"),                  # Hugging Face
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/\-]+=*"),  # Authorization: Bearer ...
    re.compile(r"(?i)((?:x-api-key|x-goog-api-key|api[_-]?key)[\"']?\s*[:=]\s*[\"']?)[^\s\"',}]+"),
    re.compile(r"eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"),  # JWTs
]


def register_secret(value: str | None) -> None:
    """Remember a secret so redact() scrubs it. Short values are ignored (too many false hits)."""
    if value and len(value) >= 8:
        _KNOWN.add(value)


def redact(text: str) -> str:
    """Replace every known secret and every key-shaped string with [REDACTED]."""
    if not text:
        return text
    out = str(text)
    for v in sorted(_KNOWN, key=len, reverse=True):
        out = out.replace(v, "[REDACTED]")
    for pat in _PATTERNS:
        if pat.groups:
            out = pat.sub(lambda m: m.group(1) + "[REDACTED]", out)
        else:
            out = pat.sub("[REDACTED]", out)
    return out


def _read_file(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def find_key(name: str) -> tuple[str | None, str]:
    """(value, source) for a key; source is 'env', 'file:<path>', 'docker-secret', or 'missing'."""
    v = os.environ.get(name)
    if v:
        return v.strip(), "env"
    fpath = os.environ.get(name + "_FILE")
    if fpath:
        v = _read_file(Path(fpath))
        if v:
            return v, f"file:{fpath}"
    v = _read_file(SECRETS_DIR / name.lower())
    if v:
        return v, "docker-secret"
    return None, "missing"


def get_key(name: str, required: bool = False, purpose: str = "") -> str:
    """The key's value ('' if absent and not required). Registered for redaction."""
    v, _ = find_key(name)
    if not v:
        if required:
            raise MissingKeyError(
                f"{name} is not set{(' (needed for ' + purpose + ')') if purpose else ''}. "
                f"Set it in the environment, in a .env file, or point {name}_FILE at a file "
                f"(Docker: mount a secret at {SECRETS_DIR / name.lower()}).")
        return ""
    register_secret(v)
    return v


def describe(name: str) -> str:
    """Where a key comes from, with only its last 4 characters. Safe to print."""
    v, src = find_key(name)
    if not v:
        return f"{name:<22} missing"
    register_secret(v)
    tail = v[-4:] if len(v) >= 12 else ""
    return f"{name:<22} set ({src}){', ends ...' + tail if tail else ''}"


class MissingKeyError(RuntimeError):
    pass


_DOTENV_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")


def load_dotenv(path: str | os.PathLike = ".env", override: bool = False) -> list[str]:
    """Read KEY=value lines into os.environ. Returns the names set (never the values).
    Real environment variables win unless override=True. Quotes are stripped;
    '#' starts a comment only at the start of a line or after whitespace in an
    unquoted value."""
    p = Path(path)
    if not p.is_file():
        return []
    names = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = _DOTENV_LINE.match(line)
        if not m:
            continue
        k, v = m.group(1), m.group(2)
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        else:
            v = re.split(r"\s+#", v, maxsplit=1)[0]
        if override or k not in os.environ:
            os.environ[k] = v
            names.append(k)
        if k.endswith(("_KEY", "_TOKEN", "_SECRET")):
            register_secret(os.environ.get(k))
    return names


# Every key name promptgauge knows about, for `pgauge keys`.
KNOWN_KEYS = ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "HF_TOKEN", "PG_MCP_TOKENS"]
