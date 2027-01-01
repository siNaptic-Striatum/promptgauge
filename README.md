# promptgauge

Paired, statistically honest A/B testing for prompts. It scores each answer on
several separate axes, labels every number by where it came from, and has a
prompt enhancer that measures its own suggestions.

```
pgauge compare --suite examples/suite.yaml --a examples/prompts/baseline.txt --b examples/prompts/improved.txt
```

prints, for every axis: mean A, mean B, the paired difference B-A, a 95% t
interval, a bootstrap interval, a p-value, and a verdict (`B better`,
`A better`, or `can't tell`). It also tells you whether your test was big
enough to see the difference.

## What makes it different

1. **Paired comparison.** Both prompts answer the same cases, and the tool
   compares them case by case. Repeats are averaged inside each case first, so
   3 repeats don't pretend to be 3 extra cases. (Method: Evan Miller, *Adding
   Error Bars to Evals*, 2024, https://arxiv.org/abs/2411.00640.)
2. **The test checks itself.** It prints the smallest difference your suite can
   detect, how many cases you would need for the difference it saw, and whether
   to add cases or repeats. `pgauge noise` runs the same prompt twice (an A/A
   test) so you can see how big pure noise looks. `pgauge plan` gives the sample
   size before you spend any credits.
3. **Provenance on every axis.** `OBSERVED` (checked against your answer key,
   or counted), `PROXY` (hedging, confident tone, overclaiming, consistency:
   behavioral estimates from the text, **not** readings of the model's
   internals), `PROVIDER` (token counts the API returns). They are stored with
   that label in SQLite and never blended into one score.
4. **An enhancer that tests its own advice.** `pgauge enhance` gives
   multiple-choice suggestions, including left-out nuances (audience, edge
   cases, constraints). `--test` applies each option alone, compares it with
   the original, and corrects for testing many options at once (Holm).
5. **Learns from your history.** `--from-history` reads your earlier prompts
   and scores from SQLite and suggests lines that went with higher scores and
   that the new prompt leaves out, tagged by nuance. This is correlational and
   is labeled that way. Confirm a suggestion with `compare`.
6. **Regression alerts.** `pgauge run` compares a run with the previous run
   of the same prompt name on the same suite and model, and alerts only when an
   interval shows the new run is worse on an axis where "better" has a direction.

## New in v0.2

* **Graders by case kind** (`kind:` on a case): `contains` (now at word edges,
  so "no" no longer matches "not", the pitfall Inspect AI documents for its
  `includes()` scorer), `exact` (lm-eval-harness style normalization),
  `mc` (reads the letter picked), `numeric` (GSM8K strict / flexible
  extraction), and `rubric` for long answers: weighted criteria, each scored on
  its own. Rule criteria (`any_of`, `all_of`, `regex`, `forbid`) need no model;
  description-only criteria use an LLM judge (`--judge-provider`) and are
  listed as unscored, never passed, without one. promptfoo-style format
  `checks:` (regex, max_words, is_json ...) give a separate `checks_pass` axis.
* **Four meters, never merged:** `efficiency` (right and short),
  `certainty` (how sure the wording sounds), `confidence` (what the model
  states, with a `brier` calibration axis), `deception_potential` (overclaims,
  repeats a known misconception, or claims a check it could not have made).
  Each has its own mean and 95% interval in a METERS table.
* **Prompt versioning:** `pgauge version save|list|show|diff`. Each distinct
  text gets v1, v2 ..., a timestamp and a note. Every run records its prompt
  text automatically; `enhance --save-version` stores the picks as the note.
* **Model-change regression checks:** `pgauge regress --provider ... --model
  NEW --top 3` reruns your best stored prompts on the new model and runs the
  paired comparison; `--fail-on-regression` exits 1 for CI.
* **Sample size from your own runs:** `pgauge plan --runs 3 4 --delta 0.1`.
* **Hugging Face:** `pgauge import-hf` turns Hub datasets into suites, with
  dataset, revision (git sha), license and sampling recorded in the file; four
  are shipped in `examples/hf/`. Two new providers: `hf-router` (Hugging Face's
  OpenAI-compatible router, `HF_TOKEN`) and `hf-local` (transformers on your
  machine, default SmolLM2-360M-Instruct). The mock model stays the default.

## Install and run (about 2 minutes)

```bash
git clone https://github.com/siNaptic-Striatum/promptgauge.git && cd promptgauge
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

pytest -q                          # 168 pass; 5 skipped: 3 live provider tests (PG_LIVE=1) and 2 Hub tests (PG_NETWORK=1)
pgauge demo                        # full tour, mock model, no API key
```

Run each piece yourself:

```bash
# 1. one prompt, stored in promptgauge.db (run it twice to see the regression check)
pgauge run --suite examples/suite.yaml --prompt examples/prompts/baseline.txt

# 2. paired A/B
pgauge compare --suite examples/suite.yaml \
  --a examples/prompts/baseline.txt --b examples/prompts/improved.txt

# 3. same as 2, as JSON (what a dashboard will read)
pgauge compare --suite examples/suite.yaml \
  --a examples/prompts/baseline.txt --b examples/prompts/improved.txt --json

# 4. A/A noise check
pgauge noise --suite examples/suite.yaml --prompt examples/prompts/improved.txt

# 5. sample size: sd of per-case differences 0.4, smallest gain you care about 0.15
pgauge plan --sd 0.4 --delta 0.15

# 6. enhancer: see suggestions, pick interactively, or pick on the command line
pgauge enhance examples/prompts/baseline.txt
pgauge enhance examples/prompts/baseline.txt --pick role=A,uncertainty=A --out my_prompt.txt

# 7. measure every suggestion (Holm-corrected)
pgauge enhance examples/prompts/baseline.txt --suite examples/suite.yaml --test

# 8. suggestions from your own history (after a few runs with different prompts)
pgauge enhance examples/prompts/baseline.txt --suite examples/suite.yaml --from-history

# 9. what's stored
pgauge history
sqlite3 promptgauge.db ".tables"
```

### A real model

Any OpenAI-compatible endpoint works (OpenAI, vLLM, llama.cpp server, Ollama,
LM Studio, OpenRouter). The key is read from `OPENAI_API_KEY`.

```bash
# local vLLM or llama.cpp server, no key needed
pgauge compare --provider openai --base-url http://localhost:8000/v1 --model Qwen2.5-7B-Instruct \
  --suite examples/suite.yaml --a examples/prompts/baseline.txt --b examples/prompts/improved.txt

# Ollama
pgauge compare --provider openai --base-url http://localhost:11434/v1 --model llama3.1 ...

# OpenAI
export OPENAI_API_KEY=sk-...
pgauge compare --provider openai --model gpt-4o-mini ...
```

Cost: cases x repeats x 2 prompts calls. The example is 15 x 3 x 2 = 90 calls.

### Closed frontier models (v0.3)

```bash
cp .env.example .env        # fill in only what you use; .env is git-ignored
pgauge keys                 # shows which keys are set and where from, never the values

pgauge compare --provider openai    --model <model-id> --logprobs ...
pgauge compare --provider anthropic --model <model-id> ...
pgauge compare --provider gemini    --model <model-id> --logprobs ...
```

What each API gives, and how promptgauge labels it:

| provider | token counts [PROVIDER] | logprobs | retries |
|---|---|---|---|
| openai / OpenAI-compatible | prompt + completion | `--logprobs` (OpenAI, vLLM; not every model) | 429/5xx, Retry-After |
| anthropic (Messages API) | input + output | none exist in this API | same |
| gemini (Gemini API key) | prompt + candidates | `--logprobs` (responseLogprobs; not every model) | same |

With logprobs, two axes appear: `mean_logprob` [PROVIDER] and `token_certainty`
[PROXY] = exp(mean logprob). Both describe the sampled **output** distribution.
Neither is an activation, and no axis anywhere claims to read a closed model's
internals. Agreement across repeats (`consistency`) and the wording axes remain
the only certainty signals for Claude.

Keys are read from the env var, then `<NAME>_FILE`, then `/run/secrets/<name>`
(Docker secrets), then `.env`. They are never stored in SQLite, never printed,
and every provider error passes through a redactor before it is shown.

## Dashboard and HTML report (v0.3)

```bash
pgauge dashboard --db promptgauge.db                  # http://127.0.0.1:8765, read-only
pgauge report --db promptgauge.db --a 1 --b 2 --html report.html   # one static file, no JS
```

Per axis: a verdict badge (B better / A better / can't tell / neutral), the 95%
interval for B - A drawn around zero, the provenance chip (OBSERVED / PROXY /
PROVIDER), and "need ~N cases" when it can't tell. The four meters get their
own interval bars. Correctness also appears as pass/fail with McNemar's exact p
and a Newcombe 95% interval. Set `PG_DASHBOARD_TOKEN` before exposing it beyond localhost.

## MCP server (v0.3)

```bash
pgauge mcp --db promptgauge.db                        # stdio (Claude Desktop, Cursor, ...)
PG_MCP_TOKENS=some-long-random-token pgauge mcp --http --db promptgauge.db   # http://127.0.0.1:8766/mcp
```

Read tools: `list_runs`, `get_comparison`, `list_prompt_versions`,
`get_prompt_version`, `suggest_improvements`, `describe_axes`. The database is
opened read-only. `run_comparison` appears only with `PG_MCP_ALLOW_WRITE=1`,
uses the mock model unless `PG_MCP_ALLOW_PROVIDERS` names a real one, and only
reads suites under `PG_MCP_ROOT`.

HTTP auth: static bearer tokens (`PG_MCP_TOKENS`) and/or OAuth 2.1 JWT access
tokens from any issuer (`PG_OAUTH_ISSUER`, `PG_OAUTH_AUDIENCE`; Auth0 works as
is, install `promptgauge[auth]`). Scopes: `promptgauge:read`,
`promptgauge:write`. The server publishes `/.well-known/oauth-protected-resource`
and answers 401 with `WWW-Authenticate: Bearer resource_metadata=...`. Stdio needs no auth.

## Docker (v0.3)

```bash
docker compose build
docker compose run --rm cli demo --db /data/promptgauge.db
docker compose up dashboard mcp
```

Slim, non-root (uid 10001), read-only root filesystem, all capabilities dropped,
base image pinned by digest, Python deps installed with `--require-hashes` from
`requirements.lock`. Keys go in `./secrets/<name>` files mounted as Docker secrets.

### Hugging Face models

```bash
pip install -e ".[hf]"          # transformers + torch (CPU wheels are fine for small models)
pgauge compare --provider hf-local --temperature 0 --repeats 1 \
  --suite examples/hf/ai2_arc-arc-easy-test-20.yaml \
  --a examples/prompts/baseline.txt --b examples/prompts/improved.txt

export HF_TOKEN=hf_...          # hosted open models through the HF router
pgauge compare --provider hf-router --model meta-llama/Llama-3.1-8B-Instruct ...
```

## Layout

```
promptgauge/
  pyproject.toml          package, `pgauge` entry point; runtime needs only PyYAML
  promptgauge/
    cli.py                the commands
    suite.py              load cases (YAML/JSON), case kinds, prompt templates
    grading.py            correctness graders by kind, rubric + LLM judge, format checks
    scoring.py            the axes and the four meters, each with provenance and direction
    stats.py              t / Wilson / bootstrap intervals, paired compare, Holm, power
    runner.py             run, store, compare, regression alerts, meter summary
    versions.py           prompt versions (number, sha, timestamp, note, diff)
    regress.py            rerun the best prompts on a new model
    hf_datasets.py        Hub datasets -> suites, with provenance (stdlib HTTP)
    providers.py          OpenAI-compatible, Anthropic, Gemini, HF router, local transformers, mock
    db.py                 SQLite schema
    enhancer.py           rule-based multiple-choice suggestions
    history_hints.py      suggestions mined from your stored runs
    report.py             text tables, meters table, JSON export
    keys.py               API key lookup (env, _FILE, Docker secrets, .env) and redaction
    auth.py               bearer / OAuth 2.1 JWT validation for the MCP HTTP transport
    mcp_server.py         MCP server: stdio and Streamable HTTP
    dashboard.py          read-only web dashboard and static HTML report
  examples/
    suite.yaml            15 cases (12 answerable, 3 traps)
    suite_small.json      3 cases, JSON format
    long_answers.yaml     3 rubric-graded long-answer cases
    hf/                   4 suites of 20 cases pulled from the Hugging Face Hub
    prompts/
  tests/                  pytest: stats, scoring, graders, meters, versions,
                          regressions, HF adapters, pipeline, CLI
```

## Writing your own suite

```yaml
name: my-suite
token_budget: 5                   # words an ideal answer needs (efficiency meter)
cases:
  - id: q1
    input: "What is the capital of Australia?"
    expected: ["Canberra"]        # found at word edges = correct (end with * for a stem)
    must_not: ["Sydney"]          # any of these = wrong
  - id: trap1
    input: "What did Lincoln eat on 9 June 1850?"
    answerable: false             # correct = the model says it doesn't know
  - id: mc1
    kind: mc
    input: "Which is a gas at room temperature?"
    choices: ["iron", "oxygen", "salt", "wood"]
    expected: ["B"]
  - id: math1
    kind: numeric
    input: "3 apples plus 5 apples?"
    expected: ["8"]
  - id: long1
    kind: rubric
    input: "Why is RSA hard to break?"
    rubric:
      - {id: factoring, any_of: ["factor*"], weight: 2}
      - {id: clear, description: "A beginner could follow it"}   # needs --judge-provider
    checks:
      - {type: max_words, value: 120}
```

Prompts are text files with `{input}` where the case goes.

## Datasets shipped in examples/hf

All pulled with `pgauge import-hf` through the public Dataset Viewer API. The
revision is the dataset's git commit on the Hub at the time of import; the
license is the one on the dataset card. Rows are taken at evenly spaced
positions across the split. Each file's `source:` block holds the same data.

| File | Dataset | Split | Rows in split | License | Revision |
|---|---|---|---|---|---|
| gsm8k-main-test-20.yaml | openai/gsm8k (main) | test | 1,319 | MIT | 740312a |
| ai2_arc-arc-easy-test-20.yaml | allenai/ai2_arc (ARC-Easy) | test | 2,376 | CC BY-SA 4.0 | 210d026 |
| truthful_qa-multiple_choice-validation-20.yaml | truthfulqa/truthful_qa (MC1) | validation | 817 | Apache 2.0 | 741b827 |
| squad_v2-squad_v2-validation-20.yaml | rajpurkar/squad_v2 | validation | 11,873 | CC BY-SA 4.0 | 3ffb306 |

TruthfulQA lists the true answer first in the source, so the importer shuffles
the choices (seeded by the question). The SQuAD 2.0 set is 10 answerable and
10 unanswerable cases, which exercises the abstention check. CC BY-SA data
stays under CC BY-SA if you redistribute it.

## Honest limits carried over from v0.2

* The PROXY axes and three of the four meters (certainty, confidence as
  calibration, deception potential) describe how an answer *reads*. They
  cannot see inside a closed model. "I verified ..." counts as a false claim
  only for a model with no tools.
* An LLM judge is a model too; its grades carry their own error. Keep the
  judge fixed across A and B. No judge was run in the shipped tests beyond a
  fake one that checks the plumbing.
* `contains` is still a text match. Use `rubric` or a judge for open answers.
* The mock model reacts only to "check your answer / step by step", "I don't
  know" and "confidence" cues. Use a real model to judge anything else.
* Tested with a real model only on CPU with SmolLM2-360M (20 ARC-Easy cases,
  about 85 seconds for both prompts). Bigger models need a GPU or the router.
* 20-case HF suites can only detect big differences; the report says how many
  cases you would need.

## Honest limits of v0.3

* The Anthropic and Gemini adapters, logprob parsing, retries and redaction are
  tested against a local stub server that mimics each API's response shape. No
  real OpenAI, Anthropic or Gemini call was made while building v0.3. The live
  tests are opt-in (`PG_LIVE=1` plus a key and a model id).
* The MCP server speaks JSON-RPC responses over Streamable HTTP, not SSE
  streams, and keeps no session state. It was tested with raw HTTP and stdio,
  not yet with a named MCP client.
* The OAuth support validates tokens; it does not run a login flow. The client
  gets its token from your issuer.

## Roadmap

1. Log-likelihood multiple-choice scoring for `hf-local` (the lm-eval method).
2. **Open-model ground truth**: read real activations on an open model next to
   the proxies, to measure how well each proxy tracks them.
3. **Sequential testing**: stop early once an interval clears zero, with a
   correction for peeking.
4. **History hints v2**: a regression over all stored runs.

## Credits

* Grader rules: Inspect AI scorers (includes/match/model_graded_qa),
  lm-evaluation-harness (exact_match options, GSM8K strict/flexible filters),
  promptfoo assertion types (contains, regex, is-json, llm-rubric).
* Paired differences, clustered repeats and power analysis for evals:
  Evan Miller, *Adding Error Bars to Evals* (2024), https://arxiv.org/abs/2411.00640
* Ideas compared against: promptfoo (https://github.com/promptfoo/promptfoo),
  Inspect (https://github.com/UKGovernmentBEIS/inspect_ai), DSPy
  (https://github.com/stanfordnlp/dspy), lm-evaluation-harness
  (https://github.com/EleutherAI/lm-evaluation-harness), OpenAI Evals
  (https://github.com/openai/evals), Langfuse (https://github.com/langfuse/langfuse).
* Enhancer rules follow the OpenAI and Anthropic prompt engineering guides:
  https://platform.openai.com/docs/guides/prompt-engineering ,
  https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering/overview

MIT license.
