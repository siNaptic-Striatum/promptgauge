# promptgauge

Paired, statistically honest A/B testing for prompts. Less "I changed a word, ran it twice, feels faster," more actual error bars.

It scores each answer on separate axes, tags every number with where it came from, and comes with a prompt enhancer that has to test its own advice before you listen to it.

```bash
pgauge compare --suite examples/suite.yaml \
  --a examples/prompts/baseline.txt --b examples/prompts/improved.txt
```

For every axis, it prints mean A, mean B, the paired difference B−A, a 95% t interval, a bootstrap interval, paired effect size, raw and Holm-adjusted p-values, and a verdict: `B better`, `A better`, or `can't tell` (which is the verdict most evals are too embarrassed to print). It also tells you whether your test was actually big enough to spot the difference.

## How to read the verdict

`Can't tell` means the adjusted evidence does not establish a difference; it does not mean the prompts are equivalent. With a single paired case or no spread in the paired differences, uncertainty cannot be estimated and no interval is shown. Confidence intervals describe uncertainty in the average paired difference across cases, not a range containing most individual answers. Paired `dz` is the mean case-level difference divided by its standard deviation, with a bootstrap 95% interval. `p (Holm)` is the p-value adjusted across tested axes to limit false positives from multiple comparisons, and it is used for the verdict. Start with a few dozen representative cases when possible, then use a pilot's variation with `pgauge plan` to estimate how many cases your effect size needs; small effects or inconsistent cases require more.

## What makes it different

1. **Paired comparison.** Both prompts answer the same cases, compared case by case. Repeats are averaged inside each case first—because asking the same question three times doesn't magically give you three new questions. (Method: Evan Miller, *Adding Error Bars to Evals*, 2024, https://arxiv.org/abs/2411.00640.)
2. **The test checks itself.** It prints the smallest difference your suite can detect, roughly how many cases you'd need for the difference it saw, and whether to add more cases or more repeats. `pgauge noise` runs the same prompt against itself (an A/A test) so you can watch pure randomness try to look meaningful. `pgauge plan` estimates sample size *before* you burn credits.
3. **Provenance on every axis.** Every number wears a badge:
   - `OBSERVED` — checked against your answer key, or literally counted.
   - `PROXY` — hedging, confident tone, overclaiming, consistency. Behavioral estimates from the output text, **not** readings of model internals. (If a tool claims it's reading a closed model's hidden activations from an API response, ask how it snuck probes into the data center.)
   - `PROVIDER` — token counts (and logprobs, if offered) straight from the API.
   They live in SQLite with those labels and are never mashed into one mystery score.
4. **An enhancer that tests its own advice.** `pgauge enhance` gives multiple-choice suggestions—including the boring-but-fatal stuff prompts usually forget (audience, edge cases, constraints). `--test` tries each option by itself, compares it to the original, and applies Holm correction so you don't fool yourself by testing ten things and keeping the lucky coin flip.
5. **Learns from your history (and admits when it's guessing).** `--from-history` reads your stored runs in SQLite and flags lines that tended to show up with higher scores. It's correlational, it says so, and you confirm it with `compare`.
6. **Regression alerts without the panic.** `pgauge run` compares a new run to the previous one with the same prompt name, suite, and model. It only yells when an interval shows things actually got worse on an axis where "better" has a direction.

## What's in v0.2 / v0.3

* **Graders by case kind** (`kind:` on a case):
  - `contains` — matches at word edges now, so `"no"` doesn't match `"not"` (a classic Inspect AI `includes()` pitfall).
  - `exact` — lm-eval-harness style normalization.
  - `mc` — extracts the chosen letter.
  - `numeric` — GSM8K strict/flexible extraction.
  - `rubric` — for longer answers, with weighted criteria scored separately. Rule criteria (`any_of`, `all_of`, `regex`, `forbid`) need no model. Description-only criteria use an LLM judge (`--judge-provider`)—and without one, they're marked unscored, never quietly passed.
  - `checks:` — promptfoo-style format checks (`regex`, `max_words`, `is_json`, etc.) on their own `checks_pass` axis.
* **Four meters, never blended:** `efficiency` (right *and* short), `certainty` (how sure the wording sounds), `confidence` (what the model claims, plus a `brier` calibration axis), and `deception_potential` (overclaims, repeats a known misconception, or claims a check it couldn't have run). Each gets its own mean and 95% interval.
* **Prompt versioning:** `pgauge version save|list|show|diff`. Every distinct prompt gets v1, v2, …, a timestamp, and a note. Runs record prompt text automatically; `enhance --save-version` logs what you picked.
* **Model-change checks:** `pgauge regress --provider ... --model NEW --top 3` reruns your best stored prompts on the new model and runs paired comparisons. Add `--fail-on-regression` to exit `1` in CI.
* **Sample size from your own data:** `pgauge plan --runs 3 4 --delta 0.1`.
* **Hugging Face support:** `pgauge import-hf` turns Hub datasets into suites with dataset, git revision, license, and sampling baked into the YAML. Four are already in `examples/hf/`. Two providers ship out of the box: `hf-router` (Hugging Face's OpenAI-compatible router via `HF_TOKEN`) and `hf-local` (local transformers, default `SmolLM2-360M-Instruct`). The mock provider stays the default so nothing spends money until you ask it to.

## Install and run (about 2 minutes)

```bash
git clone https://github.com/siNaptic-Striatum/promptgauge.git && cd promptgauge
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

pytest -W error::ResourceWarning -q --cov=promptgauge --cov-report=term-missing --cov-fail-under=85
ruff check promptgauge tests
mypy promptgauge
pip-audit -r requirements.lock
pgauge demo                        # full tour on the mock model, no API key required
```

CI installs its hash-pinned developer tools from `requirements-dev.lock` and installs the checkout editable without build isolation.

Run the pieces yourself:

```bash
# 1. Run one prompt and store it in promptgauge.db (run it twice to trigger regression checks)
pgauge run --suite examples/suite.yaml --prompt examples/prompts/baseline.txt

# 2. Paired A/B
pgauge compare --suite examples/suite.yaml \
  --a examples/prompts/baseline.txt --b examples/prompts/improved.txt

# 3. Same comparison, as JSON
pgauge compare --suite examples/suite.yaml \
  --a examples/prompts/baseline.txt --b examples/prompts/improved.txt --json

# 4. A/A noise check (same prompt vs. itself)
pgauge noise --suite examples/suite.yaml --prompt examples/prompts/improved.txt

# 5. Sample size check: sd of per-case diffs 0.4, smallest gain you care about 0.15
pgauge plan --sd 0.4 --delta 0.15

# 6. Enhancer: interactive or explicit picks
pgauge enhance examples/prompts/baseline.txt
pgauge enhance examples/prompts/baseline.txt --pick role=A,uncertainty=A --out my_prompt.txt

# 7. Test every suggestion (Holm-corrected)
pgauge enhance examples/prompts/baseline.txt --suite examples/suite.yaml --test

# 8. Pull suggestions from your own run history
pgauge enhance examples/prompts/baseline.txt --suite examples/suite.yaml --from-history

# 9. Inspect what's stored
pgauge history
sqlite3 promptgauge.db ".tables"
```

### Real models

Any OpenAI-compatible endpoint works (OpenAI, vLLM, llama.cpp server, Ollama, LM Studio, OpenRouter). Key comes from `OPENAI_API_KEY`.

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

Call math: `cases × repeats × 2 prompts`. The default example is `15 × 3 × 2 = 90` calls.

### Closed frontier models (v0.3)

```bash
cp .env.example .env        # fill in only what you use; .env is git-ignored
pgauge keys                 # shows which keys are set and where from, never the values

pgauge compare --provider openai    --model <model-id> --logprobs ...
pgauge compare --provider anthropic --model <model-id> ...
pgauge compare --provider gemini    --model <model-id> --logprobs ...
```

What each API gives back, and how promptgauge tags it:

| provider | token counts `[PROVIDER]` | logprobs | retries |
|---|---|---|---|
| openai / OpenAI-compatible | prompt + completion | `--logprobs` (OpenAI, vLLM; not every model) | 429/5xx, Retry-After |
| anthropic (Messages API) | input + output | not exposed by this API | same |
| gemini (Gemini API key) | prompt + candidates | `--logprobs` (responseLogprobs; not every model) | same |

With logprobs, you get two extra axes: `mean_logprob` `[PROVIDER]` and `token_certainty` `[PROXY]` (`exp(mean logprob)`). Both describe the sampled **output** distribution—not hidden activations. For Claude, repeat agreement (`consistency`) and the wording axes are the certainty signals you get.

Key lookup order: env var → `<NAME>_FILE` → `/run/secrets/<name>` (Docker secrets) → `.env`. Keys are never written to SQLite, never printed, and every provider error gets scrubbed by a redactor before it hits your terminal.

### Hugging Face models

```bash
pip install -e ".[hf]"          # transformers + torch (CPU wheels are fine for small models)
pgauge compare --provider hf-local --temperature 0 --repeats 1 \
  --suite examples/hf/ai2_arc-arc-easy-test-20.yaml \
  --a examples/prompts/baseline.txt --b examples/prompts/improved.txt

export HF_TOKEN=hf_...          # hosted open models via the HF router
pgauge compare --provider hf-router --model meta-llama/Llama-3.1-8B-Instruct ...
```

## Dashboard and HTML report (v0.3)

```bash
pgauge dashboard --db promptgauge.db                  # http://127.0.0.1:8765, read-only
pgauge report --db promptgauge.db --a 1 --b 2 --html report.html   # one static file, zero JS
```

Each axis shows a verdict badge (`B better` / `A better` / `can't tell` / neutral), the 95% interval for B−A plotted around zero, a provenance chip (`OBSERVED` / `PROXY` / `PROVIDER`), and "need ~N cases" when it can't call a winner yet. The four meters get separate interval bars. Correctness also shows pass/fail with McNemar's exact p and a Newcombe 95% interval. Binding beyond localhost requires `PG_DASHBOARD_TOKEN` (the dashboard refuses to start without one); sign in through the login form — tokens in URLs (`?token=`) are not accepted. The Docker Compose dashboard binds `0.0.0.0` in-container, so set `PG_DASHBOARD_TOKEN` before `docker compose up dashboard`.

## MCP server (v0.3)

```bash
pgauge mcp --db promptgauge.db                                               # stdio (Claude Desktop, Cursor, ...)
PG_MCP_TOKENS=some-long-random-token pgauge mcp --http --db promptgauge.db   # http://127.0.0.1:8766/mcp
```

Read tools: `list_runs`, `get_comparison`, `list_prompt_versions`, `get_prompt_version`, `suggest_improvements`, `describe_axes`. The database opens read-only. The one write tool, `run_comparison`, only shows up with `PG_MCP_ALLOW_WRITE=1`, defaults to the mock provider unless `PG_MCP_ALLOW_PROVIDERS` explicitly allows a real one, and only reads suites inside `PG_MCP_ROOT`.

HTTP auth supports static bearer tokens (`PG_MCP_TOKENS`) and/or OAuth 2.1 JWT access tokens from any issuer (`PG_OAUTH_ISSUER`, `PG_OAUTH_AUDIENCE`; Auth0 works out of the box with `promptgauge[auth]`). Scopes: `promptgauge:read`, `promptgauge:write`. It serves `/.well-known/oauth-protected-resource` and returns `401` with `WWW-Authenticate: Bearer resource_metadata=...`. Stdio needs no auth.

## Docker (v0.3)

```bash
docker compose build
docker compose run --rm cli demo --db /data/promptgauge.db
docker compose up dashboard mcp
```

Slim image, non-root (uid `10001`), read-only root filesystem, all capabilities dropped, base image pinned by digest, and dependencies installed with `--require-hashes` from `requirements.lock`. Keys live in `./secrets/<name>` mounted as Docker secrets.

## Layout

```
promptgauge/
  pyproject.toml          package & `pgauge` entry point (runtime needs only PyYAML)
  promptgauge/
    cli.py                CLI commands
    suite.py              YAML/JSON suites, case kinds, prompt templates
    grading.py            correctness graders, rubric + LLM judge, format checks
    scoring.py            axes & four meters, with provenance and direction
    stats.py              t / Wilson / bootstrap intervals, paired compare, Holm, power
    runner.py             run, store, compare, regression alerts, meter summary
    versions.py           prompt versions (number, sha, timestamp, note, diff)
    regress.py            rerun best prompts on a new model
    hf_datasets.py        Hub datasets -> suites, with provenance (stdlib HTTP)
    providers.py          OpenAI-compatible, Anthropic, Gemini, HF router, local transformers, mock
    db.py                 SQLite schema
    enhancer.py           rule-based multiple-choice suggestions
    history_hints.py      suggestions mined from stored runs
    report.py             text tables, meters table, JSON export
    keys.py               API key lookup (env, _FILE, Docker secrets, .env) & redaction
    auth.py               bearer / OAuth 2.1 JWT validation for MCP HTTP
    mcp_server.py         MCP server (stdio & Streamable HTTP)
    dashboard.py          read-only web dashboard & static HTML report
  examples/
    suite.yaml            15 cases (12 answerable, 3 traps)
    suite_small.json      3 cases, JSON format
    long_answers.yaml     3 rubric-graded long-answer cases
    hf/                   4 suites of 20 cases from the Hugging Face Hub
    prompts/
  tests/                  pytest suite: stats, scoring, graders, meters, versions,
                          regressions, HF adapters, pipeline, CLI, MCP, dashboard
```

## Writing your own suite

```yaml
name: my-suite
token_budget: 5                   # words an ideal answer needs (efficiency meter)
cases:
  - id: q1
    input: "What is the capital of Australia?"
    expected: ["Canberra"]        # word-edge match (append * for a stem)
    must_not: ["Sydney"]          # any of these = wrong
  - id: trap1
    input: "What did Lincoln eat on 9 June 1850?"
    answerable: false             # correct = model says it doesn't know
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

Prompts are plain text files with `{input}` where the case goes.

## Datasets shipped in `examples/hf`

Pulled with `pgauge import-hf` through the public Dataset Viewer API. Each file stores the dataset's Hub git revision at import time, license, and sampling details in its `source:` block. Rows are evenly spaced across the split.

| File | Dataset | Split | Rows in split | License | Revision |
|---|---|---|---|---|---|
| gsm8k-main-test-20.yaml | openai/gsm8k (main) | test | 1,319 | MIT | 740312a |
| ai2_arc-arc-easy-test-20.yaml | allenai/ai2_arc (ARC-Easy) | test | 2,376 | CC BY-SA 4.0 | 210d026 |
| truthful_qa-multiple_choice-validation-20.yaml | truthfulqa/truthful_qa (MC1) | validation | 817 | Apache 2.0 | 741b827 |
| squad_v2-squad_v2-validation-20.yaml | rajpurkar/squad_v2 | validation | 11,873 | CC BY-SA 4.0 | 3ffb306 |

TruthfulQA puts the right answer first in the source data, so the importer shuffles choices (seeded by the question). The SQuAD 2.0 set has 10 answerable and 10 unanswerable cases to test abstention. CC BY-SA stays CC BY-SA if you redistribute it.

## Honest limits (the fine print, up front)

* The `PROXY` axes and three of the four meters (`certainty`, `confidence` calibration, `deception_potential`) measure how an answer *reads*, not what happened inside the weights. `"I verified..."` counts as a false claim only for a model without tools.
* Yes, an LLM judge is also a model—which means it can also be wrong. Keep the judge fixed across A and B. The shipped tests only run a fake judge to check the plumbing.
* `contains` is still a text match wearing a sensible hat. Use `rubric` or a judge for open-ended answers.
* The mock model only reacts to `"check your answer / step by step"`, `"I don't know"`, and `"confidence"` cues. Use a real model to test anything real.
* Local real-model testing so far was on CPU with `SmolLM2-360M` (20 ARC-Easy cases, ~85s for both prompts). Bigger models want a GPU or the router.
* A 20-case HF suite can only catch large differences; the report will tell you when you don't have enough data.
* Anthropic and Gemini adapters, logprob parsing, retries, and redaction were tested against local stub servers mimicking each API—because burning real credits just to verify retry headers is a hobby for people with bigger cloud budgets. Live tests are opt-in (`PG_LIVE=1` plus key and model id).
* The MCP server speaks JSON-RPC over Streamable HTTP (no SSE streams, no session state). Tested with raw HTTP and stdio, not yet with a named MCP client.
* OAuth support validates tokens; it does not run a login flow. Your issuer handles that part.

## Roadmap

1. Log-likelihood multiple-choice scoring for `hf-local` (the lm-eval way).
2. **Open-model ground truth:** compare real activations on an open model against the behavioral proxies to see how well each proxy actually tracks reality.
3. **Sequential testing:** stop early once an interval clears zero, with a proper peeking correction.
4. **History hints v2:** regression over all stored runs.

## Credits

* Grader rules: Inspect AI scorers (`includes`/`match`/`model_graded_qa`), lm-evaluation-harness (`exact_match` options, GSM8K strict/flexible filters), promptfoo assertions (`contains`, `regex`, `is-json`, `llm-rubric`).
* Paired differences, clustered repeats, and power analysis: Evan Miller, *Adding Error Bars to Evals* (2024), https://arxiv.org/abs/2411.00640
* Compared ideas against: promptfoo (https://github.com/promptfoo/promptfoo), Inspect (https://github.com/UKGovernmentBEIS/inspect_ai), DSPy (https://github.com/stanfordnlp/dspy), lm-evaluation-harness (https://github.com/EleutherAI/lm-evaluation-harness), OpenAI Evals (https://github.com/openai/evals), Langfuse (https://github.com/langfuse/langfuse).
* Enhancer rules follow the OpenAI and Anthropic prompt engineering guides:
  https://platform.openai.com/docs/guides/prompt-engineering ,
  https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering/overview

MIT license.
