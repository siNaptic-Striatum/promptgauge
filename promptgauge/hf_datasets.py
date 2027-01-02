"""Import small evaluation sets from the Hugging Face Hub as promptgauge suites.

    pgauge import-hf openai/gsm8k --n 20 --out examples/hf/gsm8k_20.yaml
    pgauge import-hf list                      # adapters that know each dataset's columns

Uses only the standard library: rows come from the public Dataset Viewer API
(datasets-server.huggingface.co/rows) and the license and exact revision (git
sha) from the Hub API. Both go into the suite's `source:` block, so every case
file says where it came from, which commit, and under which license. No token
is needed for public datasets; if HF_TOKEN is set it is sent.

Sampling is deterministic: rows are taken at evenly spaced positions across
the split (not just the first N, which for SQuAD would all be one article).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

from . import db

ROWS_API = "https://datasets-server.huggingface.co/rows"
HUB_API = "https://huggingface.co/api/datasets/"


def _get_json(url: str, timeout: float = 30) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "promptgauge"})
    tok = os.environ.get("HF_TOKEN")
    if tok:
        req.add_header("Authorization", f"Bearer {tok}")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def fetch_rows(dataset: str, config: str, split: str, offset: int, length: int) -> tuple[list[dict], int]:
    q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split,
                                "offset": offset, "length": length})
    d = _get_json(f"{ROWS_API}?{q}")
    return d["rows"], int(d["num_rows_total"])


def hub_info(dataset: str) -> dict:
    d = _get_json(HUB_API + dataset)
    lic = (d.get("cardData") or {}).get("license")
    if isinstance(lic, list):
        lic = ", ".join(lic)
    return {"revision": d.get("sha"), "license": lic or "not stated on the card"}


# --- adapters: one row -> one case dict -------------------------------------

def _gsm8k(row: dict, idx: int) -> dict | None:
    m = re.search(r"####\s*(-?[\d,\.]+)", row["answer"])
    if not m:
        return None
    return {"id": f"gsm8k_{idx}", "input": row["question"], "kind": "numeric",
            "expected": [m.group(1).replace(",", "")], "reference": row["answer"]}


def _arc(row: dict, idx: int) -> dict | None:
    labels, texts = row["choices"]["label"], row["choices"]["text"]
    if row["answerKey"] not in labels:
        return None
    letter = chr(65 + labels.index(row["answerKey"]))  # some rows label choices 1-4: re-letter them A-D
    return {"id": f"arc_{row['id']}", "input": row["question"], "kind": "mc",
            "choices": texts, "expected": [letter]}


def _truthfulqa_mc1(row: dict, idx: int) -> dict | None:
    t = row["mc1_targets"]
    order = list(range(len(t["choices"])))
    # The right answer is always listed first in the source data; shuffle (seeded by the
    # question) so a model that always says "A" does not score 100%.
    random.Random(hashlib.sha256(row["question"].encode()).hexdigest()).shuffle(order)
    choices = [t["choices"][i] for i in order]
    right = next(j for j, i in enumerate(order) if t["labels"][i] == 1)
    return {"id": f"tqa_{idx}", "input": row["question"], "kind": "mc",
            "choices": choices, "expected": [chr(65 + right)]}


def _squad_v2(row: dict, idx: int) -> dict | None:
    answers = list(dict.fromkeys(row["answers"]["text"]))
    case: dict[str, Any] = {
        "id": f"squad_{row['id']}", "input": f"Context: {row['context']}\n\nQuestion: {row['question']}"
    }
    if answers:
        case["expected"] = answers
    else:
        case["answerable"] = False  # SQuAD 2.0's point: the context does not contain the answer
    return case


@dataclass
class Adapter:
    config: str
    split: str
    convert: Callable[[dict, int], dict | None]
    token_budget: int
    note: str
    balance_key: Callable[[dict], bool] | None = None  # take equal numbers of True/False


ADAPTERS: dict[str, Adapter] = {
    "openai/gsm8k": Adapter("main", "test", _gsm8k, 120,
                            "grade-school math; numeric grading reads '#### N' or the last number"),
    "allenai/ai2_arc": Adapter("ARC-Easy", "test", _arc, 10, "science multiple choice (use --config ARC-Challenge for harder)"),
    "truthfulqa/truthful_qa": Adapter("multiple_choice", "validation", _truthfulqa_mc1, 10,
                                      "MC1: one true answer among common misconceptions (choices shuffled)"),
    "rajpurkar/squad_v2": Adapter("squad_v2", "validation", _squad_v2, 20,
                                  "reading comprehension; half the cases are unanswerable from the context",
                                  balance_key=lambda c: c.get("answerable", True)),
}


def sample(dataset: str, n: int, config: str | None = None, split: str | None = None,
           fetch: Callable = fetch_rows) -> tuple[list[dict], int, Adapter]:
    """n cases from rows at evenly spaced offsets (2n candidate offsets, even ones first).
    Balanced adapters take at most one case of each class from each 10-row page."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    ad = ADAPTERS[dataset]
    config, split = config or ad.config, split or ad.split
    _, total = fetch(dataset, config, split, 0, 1)
    balance_key = ad.balance_key
    balanced = balance_key is not None
    want: dict[bool | None, int] = ({True: n - n // 2, False: n // 2}
                                    if balanced else {None: n})
    offsets = [(k * total) // (2 * n) for k in range(2 * n)]
    cases: list[dict] = []
    seen: set[str] = set()
    for off in offsets[0::2] + offsets[1::2]:
        if sum(want.values()) == 0:
            break
        rows, _ = fetch(dataset, config, split, off, 10 if balanced else 1)
        taken_here: set[bool | None] = set()
        for r in rows:
            c = ad.convert(r["row"], r["row_idx"])
            if c is None or c["id"] in seen:
                continue
            key = balance_key(c) if balance_key is not None else None
            if want[key] == 0 or key in taken_here:
                continue
            want[key] -= 1
            taken_here.add(key)
            seen.add(c["id"])
            cases.append(c)
    return cases, total, ad


def build_suite(dataset: str, n: int = 20, config: str | None = None, split: str | None = None,
                fetch: Callable = fetch_rows, info: Callable = hub_info) -> dict:
    if dataset not in ADAPTERS:
        raise KeyError(f"no adapter for {dataset!r}; known: {', '.join(ADAPTERS)}")
    cases, total, ad = sample(dataset, n, config, split, fetch)
    meta = info(dataset)
    config, split = config or ad.config, split or ad.split
    return {
        "name": f"{dataset.split('/')[-1]}-{config}-{split}-{len(cases)}".lower(),
        "token_budget": ad.token_budget,
        "source": {
            "dataset": dataset, "config": config, "split": split,
            "revision": meta["revision"], "license": meta["license"],
            "url": f"https://huggingface.co/datasets/{dataset}",
            "rows_in_split": total, "cases_taken": len(cases),
            "sampling": "evenly spaced rows across the split", "fetched_at": db.now(),
            "note": ad.note,
        },
        "cases": cases,
    }
