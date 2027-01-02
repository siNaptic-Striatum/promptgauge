"""API keys: lookup order, redaction, and that no key ever reaches the database."""

import sqlite3
from contextlib import closing

import pytest

from promptgauge import keys

FAKE = "sk-test-" + "x" * 40


def test_env_wins_then_file_then_secret(tmp_path, monkeypatch):
    monkeypatch.setattr(keys, "SECRETS_DIR", tmp_path / "secrets")
    (tmp_path / "secrets").mkdir()
    (tmp_path / "secrets" / "openai_api_key").write_text("from-docker-secret-123\n")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY_FILE", raising=False)
    assert keys.find_key("OPENAI_API_KEY") == ("from-docker-secret-123", "docker-secret")
    f = tmp_path / "k.txt"
    f.write_text("from-file-4567890\n")
    monkeypatch.setenv("OPENAI_API_KEY_FILE", str(f))
    assert keys.find_key("OPENAI_API_KEY") == ("from-file-4567890", f"file:{f}")
    monkeypatch.setenv("OPENAI_API_KEY", "from-env-abcdefgh")
    assert keys.find_key("OPENAI_API_KEY") == ("from-env-abcdefgh", "env")


def test_missing_required_key_message_has_no_value(monkeypatch, tmp_path):
    monkeypatch.setattr(keys, "SECRETS_DIR", tmp_path)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY_FILE", raising=False)
    with pytest.raises(keys.MissingKeyError, match="ANTHROPIC_API_KEY is not set"):
        keys.get_key("ANTHROPIC_API_KEY", required=True)


def test_dotenv_does_not_override_real_env(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# comment\nGEMINI_API_KEY="AIza' + "b" * 30 + '"\nexport PG_X=1 # trailing\nOPENAI_API_KEY=dotenv\n')
    monkeypatch.setenv("OPENAI_API_KEY", "real-env-value-1")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("PG_X", raising=False)
    names = keys.load_dotenv(env)
    import os
    assert os.environ["OPENAI_API_KEY"] == "real-env-value-1"
    assert os.environ["GEMINI_API_KEY"] == "AIza" + "b" * 30
    assert os.environ["PG_X"] == "1"
    assert "OPENAI_API_KEY" not in names and "GEMINI_API_KEY" in names


@pytest.mark.parametrize("text", [
    "Authorization: Bearer abc.def.ghijklmnop",
    "error for key sk-proj-" + "A" * 30,
    "x-api-key: sk-ant-api03-" + "z" * 20,
    '{"api_key": "whatever-secret-value"}',
    "google said AIza" + "Q" * 35 + " is invalid",
    "token hf_" + "k" * 30,
])
def test_redact_patterns(text):
    out = keys.redact(text)
    assert "[REDACTED]" in out
    for secret in ("abc.def.ghijklmnop", "A" * 30, "z" * 20, "whatever-secret-value", "Q" * 35, "k" * 30):
        assert secret not in out


def test_registered_secret_is_redacted_anywhere():
    keys.register_secret("plain-looking-secret-42")
    assert keys.redact("oops plain-looking-secret-42 leaked") == "oops [REDACTED] leaked"


def test_describe_shows_only_last_four(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", FAKE)
    d = keys.describe("OPENAI_API_KEY")
    assert FAKE not in d and d.endswith("...xxxx") and "(env)" in d


def test_key_never_stored_in_sqlite(tmp_path, monkeypatch):
    """Run a full comparison through a real provider class (HTTP mocked) and grep the DB bytes."""
    from promptgauge import db, runner
    from promptgauge.providers import OpenAICompatibleProvider
    from promptgauge.suite import Case, Prompt, Suite

    monkeypatch.setenv("OPENAI_API_KEY", FAKE)
    prov = OpenAICompatibleProvider(model="m", base_url="https://api.example.test/v1")
    monkeypatch.setattr("promptgauge.providers.post_json", lambda *a, **k: {
        "choices": [{"message": {"content": "Paris"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 1}, "model": "m"})
    suite = Suite(name="s", cases=[Case(id="c1", input="Capital of France?", expected=["Paris"])])
    conn = db.connect(str(tmp_path / "pg.db"))
    runner.run_prompt(conn, suite, Prompt("p", "Answer: {input}"), prov, repeats=2)
    conn.close()
    raw = (tmp_path / "pg.db").read_bytes()
    assert FAKE.encode() not in raw
    assert b"sk-test-" not in raw
    with closing(sqlite3.connect(str(tmp_path / "pg.db"))) as c:
        cols = [r[1] for r in c.execute("PRAGMA table_info(models)")]
    assert not any("key" in col.lower() for col in cols)
