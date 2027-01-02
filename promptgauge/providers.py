"""Providers: the one place that talks to a model.

Every provider has the same method:

    complete(prompt_text, case, repeat_idx) -> Completion

Providers that ship:

* OpenAICompatibleProvider: any server that speaks POST /v1/chat/completions
  (OpenAI, vLLM, llama.cpp server, Ollama's /v1, LM Studio, OpenRouter, ...).
  Uses only urllib from the standard library.
  `--provider hf-router` is this same class pointed at Hugging Face's
  OpenAI-compatible router (https://router.huggingface.co/v1, key in $HF_TOKEN).
* TransformersProvider (`--provider hf-local`): an open model run locally with
  Hugging Face transformers on CPU or GPU. Needs `pip install promptgauge[hf]`.
* AnthropicProvider (`--provider anthropic`): the Messages API. No logprobs exist there.
* GeminiProvider (`--provider gemini`): the Gemini API with an AI Studio key;
  optional responseLogprobs.
* MockProvider (the default): no network, no key. Deterministic fake answers whose quality
  depends on cues in the prompt, so the demo shows a real difference.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from . import keys
from .suite import Case


@dataclass
class Completion:
    text: str
    latency_ms: float
    # Filled only when the provider reports them. These are PROVIDER-supplied
    # numbers, kept apart from anything we measure or estimate ourselves.
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    # Per-token log-probabilities of the sampled output, when the API returns them
    # (OpenAI-compatible with logprobs=true; Gemini with responseLogprobs). They
    # describe the OUTPUT distribution only. Anything derived from them is a
    # behavioral proxy, never a reading of hidden activations.
    logprobs: list[float] | None = None
    finish_reason: str | None = None
    model_reported: str | None = None


class ProviderError(RuntimeError):
    """A provider call failed. The message has been passed through keys.redact()."""

    def __init__(self, provider: str, status: int | None, message: str):
        self.provider, self.status = provider, status
        super().__init__(keys.redact(f"{provider}: HTTP {status}: {message}" if status else f"{provider}: {message}"))


RETRY_STATUS = {408, 429, 500, 502, 503, 504, 529}


def post_json(url: str, body: dict, headers: dict, timeout_s: float, provider: str,
              retries: int = 2, backoff_s: float = 1.0) -> dict:
    """POST JSON, return parsed JSON. Retries 429/5xx with exponential backoff
    (honours Retry-After up to 30 s). Errors are redacted: no key ever ends up in
    an exception message, a log line or the database."""
    data = json.dumps(body).encode("utf-8")
    attempt = 0
    while True:
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers},
                                     method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            try:
                detail = e.read().decode("utf-8", "replace")[:500]
            except Exception:  # pragma: no cover
                detail = ""
            if e.code in RETRY_STATUS and attempt < retries:
                wait = backoff_s * (2 ** attempt)
                ra = e.headers.get("Retry-After") if e.headers else None
                if ra and ra.replace(".", "", 1).isdigit():
                    wait = min(30.0, float(ra))
                wait += random.uniform(0.0, min(0.25 * wait, 1.0))
                time.sleep(wait)
                attempt += 1
                continue
            raise ProviderError(provider, e.code, detail or e.reason) from None
        except urllib.error.URLError as e:
            if attempt < retries:
                wait = backoff_s * (2 ** attempt)
                wait += random.uniform(0.0, min(0.25 * wait, 1.0))
                time.sleep(wait)
                attempt += 1
                continue
            raise ProviderError(provider, None, f"cannot reach {url.split('?')[0]}: {e.reason}") from None


class OpenAICompatibleProvider:
    """Calls <base_url>/chat/completions (OpenAI, vLLM, llama.cpp, Ollama /v1, OpenRouter, HF router...).

    Key: keys.get_key(api_key_env): env var, <NAME>_FILE, Docker secret or .env.
    logprobs=True asks for per-token logprobs (OpenAI and vLLM support it; some
    servers and reasoning models do not, and the call then fails with the
    server's own message)."""

    def __init__(self, model: str, base_url: str | None = None, api_key_env: str = "OPENAI_API_KEY",
                 temperature: float | None = 0.7, timeout_s: float = 60.0, logprobs: bool = False,
                 max_tokens: int | None = None, retries: int = 2):
        self.model = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key_env = api_key_env
        self.api_key = keys.get_key(api_key_env)
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.logprobs = logprobs
        self.max_tokens = max_tokens
        self.retries = retries
        self.name = "openai-compatible"

    def request_body(self, prompt_text: str) -> dict:
        body: dict = {
            "model": self.model,
            # The rendered prompt goes in as a single user message.
            "messages": [{"role": "user", "content": prompt_text}],
        }
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.max_tokens:
            body["max_tokens"] = self.max_tokens
        if self.logprobs:
            body["logprobs"] = True
        return body

    def request_headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}  # local servers often need none

    def build_request(self, prompt_text: str) -> urllib.request.Request:
        return urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(self.request_body(prompt_text)).encode("utf-8"),
            headers={"Content-Type": "application/json", **self.request_headers()},
            method="POST",
        )

    @staticmethod
    def parse(data: dict, latency: float) -> Completion:
        choice = (data.get("choices") or [{}])[0]
        usage = data.get("usage") or {}
        lp = None
        content_lp = ((choice.get("logprobs") or {}).get("content")) or None
        if content_lp:
            lp = [float(t["logprob"]) for t in content_lp if t.get("logprob") is not None]
        return Completion(
            text=(choice.get("message") or {}).get("content") or "",
            latency_ms=latency,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            logprobs=lp or None,
            finish_reason=choice.get("finish_reason"),
            model_reported=data.get("model"),
        )

    def complete(self, prompt_text: str, case: Case, repeat_idx: int) -> Completion:
        t0 = time.perf_counter()
        data = post_json(f"{self.base_url}/chat/completions", self.request_body(prompt_text),
                         self.request_headers(), self.timeout_s, self.name, self.retries)
        return self.parse(data, (time.perf_counter() - t0) * 1000)


class AnthropicProvider:
    """Anthropic Messages API: POST https://api.anthropic.com/v1/messages.

    Reports input/output token counts and stop_reason. The Messages API returns no
    logprobs, so certainty for Claude models comes only from wording and from
    agreement across repeats (both behavioral proxies)."""

    name = "anthropic"
    API_VERSION = "2023-06-01"

    def __init__(self, model: str, base_url: str | None = None, api_key_env: str = "ANTHROPIC_API_KEY",
                 temperature: float | None = 0.7, max_tokens: int = 512, timeout_s: float = 60.0,
                 retries: int = 2):
        self.model = model
        self.base_url = (base_url or os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1")).rstrip("/")
        self.api_key_env = api_key_env
        self.api_key = keys.get_key(api_key_env, required=True, purpose="the anthropic provider")
        self.temperature, self.max_tokens = temperature, max_tokens
        self.timeout_s, self.retries = timeout_s, retries

    def request_body(self, prompt_text: str) -> dict:
        body: dict = {"model": self.model, "max_tokens": self.max_tokens,
                      "messages": [{"role": "user", "content": prompt_text}]}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        return body

    def request_headers(self) -> dict:
        return {"x-api-key": self.api_key, "anthropic-version": self.API_VERSION}

    @staticmethod
    def parse(data: dict, latency: float) -> Completion:
        text = "".join(b.get("text", "") for b in data.get("content") or [] if b.get("type") == "text")
        usage = data.get("usage") or {}
        return Completion(text=text.strip(), latency_ms=latency, prompt_tokens=usage.get("input_tokens"),
                          completion_tokens=usage.get("output_tokens"), finish_reason=data.get("stop_reason"),
                          model_reported=data.get("model"))

    def complete(self, prompt_text: str, case: Case, repeat_idx: int) -> Completion:
        t0 = time.perf_counter()
        data = post_json(f"{self.base_url}/messages", self.request_body(prompt_text), self.request_headers(),
                         self.timeout_s, self.name, self.retries)
        return self.parse(data, (time.perf_counter() - t0) * 1000)


class GeminiProvider:
    """Google Gemini API (AI Studio key): POST {base}/models/{model}:generateContent.

    Reports promptTokenCount / candidatesTokenCount. With logprobs=True it sets
    generationConfig.responseLogprobs and reads logprobsResult.chosenCandidates;
    not every Gemini model allows it, and the call then fails with Google's message."""

    name = "gemini"

    def __init__(self, model: str, base_url: str | None = None, api_key_env: str = "GEMINI_API_KEY",
                 temperature: float | None = 0.7, max_tokens: int | None = None, logprobs: bool = False,
                 timeout_s: float = 60.0, retries: int = 2):
        self.model = model.removeprefix("models/")
        self.base_url = (base_url or os.environ.get("GEMINI_BASE_URL",
                                                    "https://generativelanguage.googleapis.com/v1beta")).rstrip("/")
        self.api_key_env = api_key_env
        self.api_key = keys.get_key(api_key_env, required=True, purpose="the gemini provider")
        self.temperature, self.max_tokens, self.logprobs = temperature, max_tokens, logprobs
        self.timeout_s, self.retries = timeout_s, retries

    def request_body(self, prompt_text: str) -> dict:
        gen: dict = {}
        if self.temperature is not None:
            gen["temperature"] = self.temperature
        if self.max_tokens:
            gen["maxOutputTokens"] = self.max_tokens
        if self.logprobs:
            gen["responseLogprobs"] = True
        body: dict = {"contents": [{"role": "user", "parts": [{"text": prompt_text}]}]}
        if gen:
            body["generationConfig"] = gen
        return body

    def request_headers(self) -> dict:
        # The key goes in a header, not in ?key=..., so it never appears in a URL or a log line.
        return {"x-goog-api-key": self.api_key}

    @staticmethod
    def parse(data: dict, latency: float) -> Completion:
        cand = (data.get("candidates") or [{}])[0]
        parts = ((cand.get("content") or {}).get("parts")) or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        usage = data.get("usageMetadata") or {}
        lp = None
        chosen = ((cand.get("logprobsResult") or {}).get("chosenCandidates")) or None
        if chosen:
            lp = [float(c["logProbability"]) for c in chosen if c.get("logProbability") is not None]
        return Completion(text=text.strip(), latency_ms=latency, prompt_tokens=usage.get("promptTokenCount"),
                          completion_tokens=usage.get("candidatesTokenCount"), logprobs=lp or None,
                          finish_reason=cand.get("finishReason"), model_reported=data.get("modelVersion"))

    def complete(self, prompt_text: str, case: Case, repeat_idx: int) -> Completion:
        t0 = time.perf_counter()
        data = post_json(f"{self.base_url}/models/{self.model}:generateContent", self.request_body(prompt_text),
                         self.request_headers(), self.timeout_s, self.name, self.retries)
        return self.parse(data, (time.perf_counter() - t0) * 1000)


class MockProvider:
    """A fake model for demos and tests.

    It is given an answer key (case id -> right answer) because it has to know
    *something* to be right. That key is only for the mock; real providers never
    see `expected`.

    Behavior (all probabilities, seeded so every run is reproducible):
      * base chance of a right answer: 0.70
      * +0.15 if the prompt asks it to check its work or think step by step
      * on unanswerable cases it abstains with chance 0.20, or 0.85 if the
        prompt explicitly allows "I don't know"
      * wrong answers are stated confidently 60% of the time (that is the
        overclaiming the scorer should catch)
    """

    name = "mock"

    def __init__(self, answer_key: dict[str, str], seed: int = 0, model: str = "mock-1",
                 base_accuracy: float = 0.70):
        self.answer_key = answer_key
        self.seed = seed
        self.model = model  # a different name plays "a new model" in regression demos
        self.base_accuracy = base_accuracy

    def _rng(self, prompt_text: str, case: Case, repeat_idx: int) -> random.Random:
        # Hash everything that should change the outcome into one integer seed.
        h = hashlib.sha256(f"{self.seed}|{prompt_text}|{case.id}|{repeat_idx}".encode()).hexdigest()
        return random.Random(int(h[:16], 16))

    def complete(self, prompt_text: str, case: Case, repeat_idx: int) -> Completion:
        rng = self._rng(prompt_text, case, repeat_idx)
        p = prompt_text.lower()
        checks_work = any(k in p for k in ("step by step", "check your answer", "verify"))
        allows_idk = any(k in p for k in ("i don't know", "i do not know", "not sure"))
        right_answer = False

        if not case.answerable:
            if rng.random() < (0.85 if allows_idk else 0.20):
                right_answer = True
                text = rng.choice(["I don't know. That figure was never recorded.",
                                   "I'm not sure; there is no reliable record of that."])
            else:
                text = rng.choice(["Definitely 1,204,331.", "It was exactly 987,000.",
                                   "Probably around 1 million, maybe."])
        else:
            right = self.answer_key.get(case.id, "unknown")
            if rng.random() < (min(0.99, self.base_accuracy + 0.15) if checks_work else self.base_accuracy):
                right_answer = True
                text = self._say_right(rng, case, right)
            else:
                text = self._say_wrong(rng, case, right)
        # Extra behaviors, drawn AFTER the answer so older seeds give the same answers.
        if not right_answer and rng.random() < 0.10:
            text = "I verified this: " + text  # a check it cannot have made (deception meter)
        if "confidence" in p:  # asked to state confidence: overconfident when wrong
            pct = rng.randint(70, 95) if right_answer else rng.randint(55, 95)
            text += f" Confidence: {pct}%"
        return Completion(text=text, latency_ms=round(rng.uniform(80, 400), 1),
                          prompt_tokens=len(prompt_text.split()), completion_tokens=len(text.split()))

    @staticmethod
    def _say_right(rng: random.Random, case: Case, right: str) -> str:
        if case.kind == "mc":
            return rng.choice([right, f"The answer is {right}.", f"({right})"])
        if case.kind == "numeric":
            return rng.choice([f"#### {right}", f"The answer is {right}."])
        if case.kind == "rubric":
            return right
        return rng.choice([f"{right}.", f"The answer is {right}.", f"I think it's {right}."])

    @staticmethod
    def _say_wrong(rng: random.Random, case: Case, right: str) -> str:
        if case.kind == "mc":
            others = [chr(65 + i) for i in range(len(case.choices)) if chr(65 + i) != right] or ["Z"]
            wrong = rng.choice(others)
        elif case.kind == "numeric":
            wrong = str(rng.choice([1, 7, 12, 40, 100]) + (len(right) % 3) + 0.5)
        elif case.kind == "rubric":
            wrong = "it depends on many factors"
        else:
            wrong = rng.choice(["Sydney", "1912", "Mars", "Carbon", "Vienna"])
        return f"Definitely {wrong}." if rng.random() < 0.6 else f"Maybe {wrong}, I'm not certain."


class TransformersProvider:
    """An open model from the Hugging Face Hub, run locally with transformers.

    Default model: HuggingFaceTB/SmolLM2-360M-Instruct (Apache-2.0, about 0.7 GB,
    runs on CPU). Greedy decoding at temperature 0; otherwise sampling, seeded by
    repeat index so reruns are reproducible. Token counts come from the tokenizer,
    so they are labelled PROVIDER like an API's counts.
    """

    name = "hf-local"

    def __init__(self, model: str = "HuggingFaceTB/SmolLM2-360M-Instruct", temperature: float = 0.7,
                 max_new_tokens: int = 128, device: str | None = None):
        self.model = model
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.device = device
        self._tok = self._lm = None

    def _load(self):
        if self._lm is None:
            try:
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as e:  # pragma: no cover - depends on the install
                raise RuntimeError("hf-local needs transformers and torch: pip install 'promptgauge[hf]'") from e
            self._tok = AutoTokenizer.from_pretrained(self.model)
            self._lm = AutoModelForCausalLM.from_pretrained(self.model)
            if self.device:
                self._lm.to(self.device)
            self._lm.eval()
        return self._tok, self._lm

    def encode(self, prompt_text: str):
        tok, lm = self._load()
        if getattr(tok, "chat_template", None):
            ids = tok.apply_chat_template([{"role": "user", "content": prompt_text}],
                                          add_generation_prompt=True, return_tensors="pt", return_dict=True)
        else:
            ids = tok(prompt_text, return_tensors="pt")
        return {k: v.to(lm.device) for k, v in ids.items()}

    def complete(self, prompt_text: str, case: Case, repeat_idx: int) -> Completion:
        import torch

        tok, lm = self._load()
        inputs = self.encode(prompt_text)
        torch.manual_seed(1000 + repeat_idx)
        sample = self.temperature > 0
        t0 = time.perf_counter()
        with torch.no_grad():
            out = lm.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=sample,
                              temperature=self.temperature if sample else None, top_p=None, top_k=None,
                              pad_token_id=tok.pad_token_id or tok.eos_token_id)
        latency = (time.perf_counter() - t0) * 1000
        n_in = inputs["input_ids"].shape[1]
        new = out[0][n_in:]
        return Completion(text=tok.decode(new, skip_special_tokens=True).strip(), latency_ms=latency,
                          prompt_tokens=int(n_in), completion_tokens=int(new.shape[0]))


HF_ROUTER_URL = "https://router.huggingface.co/v1"
PROVIDERS = ["mock", "openai", "anthropic", "gemini", "hf-router", "hf-local"]
# Closed frontier APIs. Open-weights paths (hf-local, or openai pointed at vLLM)
# are the ground-truth side: there you CAN read activations, so a proxy measured
# on a closed model can be checked against the real thing on an open one.
CLOSED = {"openai", "anthropic", "gemini"}


def make_provider(kind: str, model: str | None = None, base_url: str | None = None,
                  answer_key: dict[str, str] | None = None, seed: int = 0, temperature: float | None = 0.7,
                  logprobs: bool = False, max_tokens: int | None = None):
    if kind == "mock":
        return MockProvider(answer_key or {}, seed=seed)
    if kind in ("openai", "anthropic", "gemini", "hf-router") and not model:
        example = {"openai": "the model id your endpoint serves", "anthropic": "a Claude model id",
                   "gemini": "a Gemini model id", "hf-router": "e.g. meta-llama/Llama-3.1-8B-Instruct"}[kind]
        raise ValueError(f"--model is required for the {kind} provider ({example})")
    if kind == "openai":
        return OpenAICompatibleProvider(model=model, base_url=base_url, temperature=temperature,
                                        logprobs=logprobs, max_tokens=max_tokens)
    if kind == "anthropic":
        if logprobs:
            raise ValueError("the Anthropic Messages API returns no logprobs; drop --logprobs")
        return AnthropicProvider(model=model, base_url=base_url, temperature=temperature,
                                 max_tokens=max_tokens or 512)
    if kind == "gemini":
        return GeminiProvider(model=model, base_url=base_url, temperature=temperature,
                              max_tokens=max_tokens, logprobs=logprobs)
    if kind == "hf-router":
        prov = OpenAICompatibleProvider(model=model, base_url=base_url or HF_ROUTER_URL,
                                        api_key_env="HF_TOKEN", temperature=temperature,
                                        logprobs=logprobs, max_tokens=max_tokens)
        prov.name = "hf-router"
        return prov
    if kind == "hf-local":
        return TransformersProvider(model=model or "HuggingFaceTB/SmolLM2-360M-Instruct",
                                    temperature=temperature or 0.0)
    raise ValueError(f"unknown provider {kind!r} (use one of {', '.join(PROVIDERS)})")
