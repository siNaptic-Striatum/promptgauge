"""promptgauge: paired A/B testing for prompts.

Modules, in the order data flows through them:

    suite.py     load test cases (YAML or JSON) and prompt templates
    providers.py send a prompt to a model (OpenAI-compatible HTTP, or the mock)
    scoring.py   turn one response into several separate axis scores
    stats.py     confidence intervals, paired differences, sample-size planning
    runner.py    run prompt x case x repeat, store everything, compare runs
    db.py        the SQLite schema and small helpers
    enhancer.py  multiple-choice suggestions for improving a prompt
    report.py    print results as plain text tables (and JSON for a future dashboard)
    cli.py       the `pgauge` command
"""

__version__ = "0.3.0"
